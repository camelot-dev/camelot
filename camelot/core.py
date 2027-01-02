"""Contains the core functions to parse tables from PDFs."""

from __future__ import annotations

import copy
import math
import os
import re
import sqlite3
import tempfile
import zipfile
from collections.abc import Iterable
from collections.abc import Iterator
from contextlib import closing
from operator import itemgetter
from typing import Any
from typing import TypedDict
from typing import Unpack

import cv2
import numpy as np
import pandas as pd
from pandas.api.types import is_string_dtype

from .backends import ImageConversionBackend
from .image_processing import undo_rotation
from .utils import build_file_path_in_temp_dir
from .utils import get_index_closest_point
from .utils import get_textline_coords

# minimum number of vertical textline intersections for a textedge
# to be considered valid
TEXTEDGE_REQUIRED_ELEMENTS = 4
# padding added to table area on the left, right and bottom
TABLE_AREA_PADDING = 10


HORIZONTAL_ALIGNMENTS = ["left", "right", "middle"]
VERTICAL_ALIGNMENTS = ["top", "bottom", "center"]
ALL_ALIGNMENTS = HORIZONTAL_ALIGNMENTS + VERTICAL_ALIGNMENTS

# characters that XML 1.0, and so an Excel workbook, can't contain
_INVALID_XML_CHARS = re.compile(
    "[^\t\n\r\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]"
)


class TextAlignment:
    """Represents a list of textlines sharing an alignment on a coordinate.

    The alignment can be left/right/middle or top/bottom/center.
    (PDF coordinate space)

    Parameters
    ----------
    coord : float
        coordinate of the initial text edge. Depending on the alignment
        it could be a vertical or horizontal coordinate.
    textline : obj
        the original textline to start the alignment
    align : str
        Name of the alignment (e.g. "left", "top", etc)

    Attributes
    ----------
    coord : float
        The coordinate aligned averaged out across textlines.  It can be along
        the x or y axis.
    textlines : array
        Array of textlines that demonstrate this alignment.
    align : str
        Name of the alignment (e.g. "left", "top", etc)
    """

    def __init__(self, coord, textline, align):
        self.coord = coord
        self.textlines = [textline]
        self.align = align

    def __repr__(self):  # noqa D105
        text_inside = " | ".join(
            map(lambda x: x.get_text(), self.textlines[:2])
        ).replace("\n", "")
        return (
            f"<TextEdge coord={self.coord} tl={len(self.textlines)} "
            f"textlines text='{text_inside}...'>"
        )

    def register_aligned_textline(self, textline, coord):
        """Update new textline to this alignment, adapting its average."""
        # Increase the intersections for this segment, expand it up,
        # and adjust the x based on the new value
        self.coord = (self.coord * len(self.textlines) + coord) / float(
            len(self.textlines) + 1
        )
        self.textlines.append(textline)


class TextEdge(TextAlignment):
    """Defines a text edge coordinates relative to a left-bottom origin.

    (PDF coordinate space)
    An edge is an alignment bounded over a segment.

    Parameters
    ----------
    coord : float
        coordinate of the text edge.  Can be x or y.
    y0 : float
        y-coordinate of bottommost point.
    y1 : float
        y-coordinate of topmost point.
    align : string, optional (default: 'left')
        {'left', 'right', 'middle'}

    Attributes
    ----------
    is_valid: bool
        A text edge is valid if it intersects with at least
        TEXTEDGE_REQUIRED_ELEMENTS horizontal text rows.

    """

    def __init__(self, coord, textline, align):
        super().__init__(coord, textline, align)
        self.y0 = textline.y0
        self.y1 = textline.y1
        self.is_valid = False

    def __repr__(self):  # noqa D105
        x = round(self.coord, 2)
        y0 = round(self.y0, 2)
        y1 = round(self.y1, 2)
        return (
            f"<TextEdge x={x} y0={y0} y1={y1} align={self.align} valid={self.is_valid}>"
        )

    def update_coords(self, x, textline, edge_tol=50):
        """Update text edge coordinates.

        Update the text edge's x and bottom y coordinates and sets
        the is_valid attribute.
        """
        if math.isclose(self.y0, textline.y0, abs_tol=edge_tol):
            self.register_aligned_textline(textline, x)
            self.y0 = textline.y0
            # A textedge is valid once it extends uninterrupted over the
            # required number of textlines. The docstring (TextEdge.is_valid:
            # "intersects with at least TEXTEDGE_REQUIRED_ELEMENTS rows") and
            # the constant comment both say "minimum 4" — but the comparison
            # was strict-greater, so an edge with exactly 4 textlines was
            # still considered invalid and the surrounding table dropped.
            # Reported as #342, originally patched in #345.
            if len(self.textlines) >= TEXTEDGE_REQUIRED_ELEMENTS:
                self.is_valid = True


class TextAlignments:
    """Defines a dict of text edges across reference alignments."""

    def __init__(self, alignment_names):
        # For each possible alignment, list of tuples coordinate/textlines
        self._text_alignments = {}
        for alignment_name in alignment_names:
            self._text_alignments[alignment_name] = []

    @staticmethod
    def _create_new_text_alignment(coord, textline, align):
        return TextAlignment(coord, textline, align)

    def _update_alignment(self, alignment, coord, textline):
        return NotImplemented

    def _register_textline(self, textline):
        """Update an existing text edge in the current dict."""
        coords = get_textline_coords(textline)
        for alignment_id, alignment_array in self._text_alignments.items():
            coord = coords[alignment_id]

            # Find the index of the closest existing element (or 0 if none)
            idx_closest = get_index_closest_point(
                coord, alignment_array, fn=lambda x: x.coord
            )

            # Check if the edges before/after are close enough
            # that it can be considered aligned
            idx_insert = None
            if idx_closest is None:
                idx_insert = 0
            else:
                coord_closest = alignment_array[idx_closest].coord
                # Note: np.isclose is slow!
                if coord - 0.5 < coord_closest < coord + 0.5:
                    self._update_alignment(
                        alignment_array[idx_closest], coord, textline
                    )
                elif coord_closest < coord:
                    idx_insert = idx_closest + 1
                else:
                    idx_insert = idx_closest
            if idx_insert is not None:
                new_alignment = self._create_new_text_alignment(
                    coord, textline, alignment_id
                )
                alignment_array.insert(idx_insert, new_alignment)


class TextEdges(TextAlignments):
    """Defines a dict text edges on the PDF page.

    The dict contains the left, right and middle text edges found on
    the PDF page. The dict has three keys based on the alignments,
    and each key's value is a list of camelot.core.TextEdge objects.
    """

    def __init__(self, edge_tol=50):
        super().__init__(HORIZONTAL_ALIGNMENTS)
        self.edge_tol = edge_tol

    def _create_new_text_alignment(self, coord, textline, align):
        # In TextEdges, each alignment is a TextEdge
        return TextEdge(coord, textline, align)

    def add(self, coord, textline, align):
        """Add a new text edge to the current dict."""
        te = self._create_new_text_alignment(coord, textline, align)
        self._text_alignments[align].append(te)

    def _update_alignment(self, alignment, coord, textline):
        alignment.update_coords(coord, textline, self.edge_tol)

    def generate(self, textlines):
        """Generates the text edges dict based on horizontal text rows."""
        for tl in textlines:
            if len(tl.get_text().strip()) > 1:  # TODO: hacky
                self._register_textline(tl)

    def get_relevant(self):
        """Return the list of relevant text edges.

        (all share the same alignment)
        based on which list intersects horizontal text rows the most.
        """
        intersections_sum = {
            "left": sum(
                len(te.textlines) for te in self._text_alignments["left"] if te.is_valid
            ),
            "right": sum(
                len(te.textlines)
                for te in self._text_alignments["right"]
                if te.is_valid
            ),
            "middle": sum(
                len(te.textlines)
                for te in self._text_alignments["middle"]
                if te.is_valid
            ),
        }

        # TODO: naive
        # get vertical textedges that intersect maximum number of
        # times with horizontal textlines
        relevant_align = max(intersections_sum.items(), key=itemgetter(1))[0]
        return list(
            filter(lambda te: te.is_valid, self._text_alignments[relevant_align])
        )

    def get_table_areas(self, textlines, relevant_textedges):
        """
        Return a dict of interesting table areas on the PDF page.

        The table areas are calculated using relevant text edges.

        Parameters
        ----------
        textlines : list
            List of text line objects that are relevant for determining table areas.
        relevant_textedges : list
            List of relevant text edge objects used to identify table areas.

        Returns
        -------
        dict
            A dictionary with padded table areas as keys and None as values.
        """
        # Sort relevant text edges in reading order
        relevant_textedges.sort(key=lambda te: (-te.y0, te.coord))

        table_areas = self._initialize_table_areas(relevant_textedges)
        self._extend_table_areas_with_textlines(table_areas, textlines)

        # Add padding to table areas
        average_textline_height = self._calculate_average_textline_height(textlines)
        padded_table_areas = {
            self._pad(area, average_textline_height): None for area in table_areas
        }

        return padded_table_areas

    def _initialize_table_areas(self, relevant_textedges):
        """
        Initialize table areas based on relevant text edges.

        Parameters
        ----------
        relevant_textedges : list
            List of relevant text edge objects used to initialize table areas.

        Returns
        -------
        dict
            A dictionary of table areas initialized from relevant text edges.
        """
        table_areas = {}
        for te in relevant_textedges:
            if not table_areas:
                table_areas[(te.coord, te.y0, te.coord, te.y1)] = None
            else:
                self._update_table_areas(table_areas, te)

        return table_areas

    def _update_table_areas(self, table_areas, te):
        """
        Update table areas by checking for overlaps with new text edges.

        Parameters
        ----------
        table_areas : dict
            Current table areas to be updated.
        te : object
            The new text edge object to check for overlaps.

        Returns
        -------
        None
        """
        found = None
        for area in table_areas:
            # Check for overlap
            if te.y1 >= area[1] and te.y0 <= area[3]:
                found = area
                break

        if found is None:
            table_areas[(te.coord, te.y0, te.coord, te.y1)] = None
        else:
            table_areas.pop(found)
            updated_area = (
                found[0],
                min(te.y0, found[1]),
                max(found[2], te.coord),
                max(found[3], te.y1),
            )
            table_areas[updated_area] = None

    def _extend_table_areas_with_textlines(self, table_areas, textlines):
        """
        Extend table areas based on text lines that overlap vertically.

        Parameters
        ----------
        table_areas : dict
            Current table areas to be extended.
        textlines : list
            List of text line objects relevant for extending table areas.

        Returns
        -------
        None
        """
        for tl in textlines:
            found = None
            for area in table_areas:
                # Check for overlap
                if tl.y0 >= area[1] and tl.y1 <= area[3]:
                    found = area
                    break

            if found is not None:
                table_areas.pop(found)
                updated_area = (
                    min(tl.x0, found[0]),
                    min(tl.y0, found[1]),
                    max(found[2], tl.x1),
                    max(found[3], tl.y1),
                )
                table_areas[updated_area] = None

    def _calculate_average_textline_height(self, textlines):
        """
        Calculate the average height of text lines.

        Parameters
        ----------
        textlines : list
            List of text line objects.

        Returns
        -------
        float
            The average height of the text lines.
        """
        sum_textline_height = sum(tl.y1 - tl.y0 for tl in textlines)
        return sum_textline_height / float(len(textlines)) if textlines else 0

    def _pad(self, area, average_row_height):
        """
        Pad a given area by a constant value.

        Parameters
        ----------
        area : tuple
            The area to be padded defined as (x0, y0, x1, y1).
        average_row_height : float
            The average height of rows to use for padding.

        Returns
        -------
        tuple
            The padded area.
        """
        x0 = area[0] - TABLE_AREA_PADDING
        y0 = area[1] - TABLE_AREA_PADDING
        x1 = area[2] + TABLE_AREA_PADDING
        # Add a constant since table headers can be relatively up
        y1 = area[3] + average_row_height * 5
        return (x0, y0, x1, y1)


class Cell:
    """Defines a cell in a table.

    With coordinates relative to a
    left-bottom origin. (PDF coordinate space)

    Parameters
    ----------
    x1 : float
        x-coordinate of left-bottom point.
    y1 : float
        y-coordinate of left-bottom point.
    x2 : float
        x-coordinate of right-top point.
    y2 : float
        y-coordinate of right-top point.

    Attributes
    ----------
    lb : tuple
        Tuple representing left-bottom coordinates.
    lt : tuple
        Tuple representing left-top coordinates.
    rb : tuple
        Tuple representing right-bottom coordinates.
    rt : tuple
        Tuple representing right-top coordinates.
    left : bool
        Whether or not cell is bounded on the left.
    right : bool
        Whether or not cell is bounded on the right.
    top : bool
        Whether or not cell is bounded on the top.
    bottom : bool
        Whether or not cell is bounded on the bottom.
    text : string
        Text assigned to cell.

    """

    def __init__(self, x1, y1, x2, y2):
        self.x1 = x1
        self.y1 = y1
        self.x2 = x2
        self.y2 = y2
        self.lb = (x1, y1)
        self.lt = (x1, y2)
        self.rb = (x2, y1)
        self.rt = (x2, y2)
        self.left = False
        self.right = False
        self.top = False
        self.bottom = False
        self._text = ""

    def __repr__(self):  # noqa D105
        x1 = round(self.x1)
        y1 = round(self.y1)
        x2 = round(self.x2)
        y2 = round(self.y2)
        return f"<Cell x1={x1} y1={y1} x2={x2} y2={y2}>"

    @property
    def text(self):  # noqa D102
        return self._text

    @text.setter
    def text(self, t):  # noqa D105
        self._text = "".join([self._text, t])

    @property
    def hspan(self) -> bool:
        """Whether or not cell spans horizontally."""
        return not self.left or not self.right

    @property
    def vspan(self) -> bool:
        """Whether or not cell spans vertically."""
        return not self.top or not self.bottom

    @property
    def bound(self):
        """The number of sides on which the cell is bounded."""
        return self.top + self.bottom + self.left + self.right


class Table:
    """Defines a table with coordinates relative to a left-bottom origin.

    (PDF coordinate space)

    Parameters
    ----------
    cols : list
        List of tuples representing column x-coordinates in increasing
        order.
    rows : list
        List of tuples representing row y-coordinates in decreasing
        order.

    Attributes
    ----------
    cells : list
        List of lists of :class:`camelot.core.Cell` objects, one list per
        row from top to bottom, each with the cells of that row from left
        to right (``cells[row][column]``).
    df : :class:`pandas.DataFrame`
    background_colors : :class:`pandas.DataFrame` or None
        Estimated cell backgrounds as RGB hex strings, aligned with ``df``.
        Only populated when ``extract_background_colors=True``.
    shape : tuple
        Shape of the table.
    accuracy : float
        Accuracy with which text was assigned to the cell.
    whitespace : float
        Percentage of whitespace in the table.
    filename : str
        Path of the original PDF
    order : int
        Table number on PDF page.
    page : int
        PDF page number.

    """

    def __init__(self, cols, rows):
        self.cols = cols
        self.rows = rows
        self.cells = [[Cell(c[0], r[1], c[1], r[0]) for c in cols] for r in rows]
        self.df = pd.DataFrame()
        self.background_colors: pd.DataFrame | None = None
        self.shape = (0, 0)
        self.accuracy = 0
        self.whitespace = 0
        self.filename = None
        self.order = None
        self.page = None
        self.rotation = ""
        self.flavor = None  # Flavor of the parser that generated the table
        self.pdf_size = None  # Dimensions of the original PDF page
        self._bbox = None  # Bounding box in original document
        self.parse = None  # Parse information
        self.parse_details = None  # Field holding debug data

        self._image = None
        self._image_path = None  # Temporary file to hold an image of the pdf

        # NumPy / Python-list mirrors of ``rows`` and ``cols`` used by the
        # hot inner loop in :func:`camelot.utils.get_table_index`. Built
        # lazily by :meth:`_build_search_caches` on first call so that
        # constructing a ``Table`` that is never searched (e.g. in
        # unit-test fixtures) pays nothing for these. All are private and
        # the public list-of-tuples API (``table.rows[r][0]``) keeps
        # working unchanged. See PERF in the perf report.
        self._rows_np_cache = None
        self._cols_np_cache = None
        # Ascending ``-y_top`` Python list. ``bisect.bisect_left`` on a
        # plain Python list is markedly faster than ``np.searchsorted``
        # for the per-call (scalar) lookup at the table sizes Camelot
        # typically deals with (tens of rows).
        self._neg_y_tops_list = None
        # Pre-computed column widths (``|x_left - x_right|``) as a Python
        # list, used by the column-overlap loop in ``get_table_index``.
        self._col_widths_list = None
        # ``True`` once the row partition has been verified to be
        # non-overlapping (``rows[i].y_bot >= rows[i+1].y_top``) — the
        # invariant Camelot's parsers maintain. ``False`` until the cache
        # has been built or when the rows really do overlap.
        self._rows_disjoint = False

    def _build_search_caches(self):
        """Populate the search caches used by ``get_table_index``.

        Idempotent: callers may invoke this every call (it short-circuits
        on the first attribute that is already populated). The NumPy
        arrays are part of the private interface and kept available so
        future call sites can do their own bulk processing.
        """
        if self._rows_np_cache is None:
            rows = self.rows
            self._rows_np_cache = np.asarray(rows, dtype=np.float64).reshape(-1, 2)
            # ``-y_top`` is ascending because ``rows`` is descending by
            # ``y_top``; that's what ``bisect.bisect_left`` needs.
            self._neg_y_tops_list = [-r[0] for r in rows]
            # Are the rows non-overlapping? When they are (the only case
            # produced by Camelot's parsers), ``get_table_index`` can use
            # a constant-time row lookup; otherwise it falls back to the
            # full linear scan to preserve bit-identical semantics with
            # the previous Python-loop implementation.
            self._rows_disjoint = all(
                rows[i][1] >= rows[i + 1][0] for i in range(len(rows) - 1)
            )
        if self._cols_np_cache is None:
            cols = self.cols
            self._cols_np_cache = np.asarray(cols, dtype=np.float64).reshape(-1, 2)
            self._col_widths_list = [abs(c[0] - c[1]) for c in cols]

    @property
    def _rows_np(self):
        """Return rows as an ``(n_rows, 2)`` float64 NumPy array.

        Lazily constructed on first access and cached. Each row is
        ``(y_top, y_bot)`` and rows preserve their original descending
        ``y_top`` order.
        """
        if self._rows_np_cache is None:
            self._build_search_caches()
        return self._rows_np_cache

    @property
    def _cols_np(self):
        """Return cols as an ``(n_cols, 2)`` float64 NumPy array.

        Lazily constructed on first access and cached. Each column is
        ``(x_left, x_right)``.
        """
        if self._cols_np_cache is None:
            self._build_search_caches()
        return self._cols_np_cache

    def __repr__(self):
        """Return a string representation of the class .

        Returns
        -------
        [type]
            [description]
        """
        return f"<{self.__class__.__name__} shape={self.shape}>"

    def __lt__(self, other):
        """Return True if the two pages are less than the current page .

        Parameters
        ----------
        other : [type]
            [description]

        Returns
        -------
        [type]
            [description]
        """
        if self.page == other.page:
            return self.order < other.order
        return self.page < other.page

    @property
    def data(self):
        """Returns two-dimensional list of strings in table."""
        d = []
        for row in self.cells:
            d.append([cell.text.strip() for cell in row])
        return d

    @property
    def confidence(self) -> float:
        """A unified per-table quality score in ``[0.0, 1.0]``.

        Computed from the existing per-flavor signals as
        ``(accuracy / 100) * (1 - whitespace / 100)``. The intent is a
        single number suitable for production filtering and automated
        validation — ``confidence >= 0.8`` works as a reasonable
        first-cut threshold; tune for the source PDFs.

        Components and their meaning are identical across flavors:

        - ``accuracy`` (0-100): how well the detected cells line up
          with the parser's structural hints (line joints for lattice,
          text alignments for stream/network/hybrid). Higher is better.
        - ``whitespace`` (0-100): percentage of cells that are empty
          after stripping. Lower is better (a perfectly populated
          table is 0; a mostly-empty one trends toward 100).
        - ``confidence`` (0-1): the composite. ``accuracy=90``,
          ``whitespace=10`` → ``confidence≈0.81``; either signal
          going to its worst value pulls ``confidence`` to 0.

        See #659.
        """
        return max(0.0, (self.accuracy / 100.0) * (1.0 - self.whitespace / 100.0))

    @property
    def parsing_report(self):
        """Per-table parsing report.

        Standard keys across all flavors:

        =================  ==============================================
        ``page``           1-based page number the table was found on.
        ``order``          1-based rank within that page (left-to-right /
                           top-to-bottom).
        ``accuracy``       Float in ``[0, 100]``. See ``confidence`` for
                           component-by-component definitions.
        ``whitespace``     Float in ``[0, 100]``.
        ``confidence``     Float in ``[0, 1]``. Unified quality score —
                           combines accuracy and whitespace.
        =================  ==============================================

        See #659.
        """
        return {
            "accuracy": round(self.accuracy, 2),
            "whitespace": round(self.whitespace, 2),
            "order": self.order,
            "page": self.page,
            "confidence": round(self.confidence, 4),
        }

    def _set_background_colors(self, image, bounds):
        """Sample the rendered page inside each cell retained in the text frame."""
        left, bottom, right, top = bounds
        h, w = image.shape[:2]
        sx = w / (right - left)
        sy = h / (top - bottom)

        def sample(cell):
            # PDF coordinates start at the bottom left. Clip both axes before
            # slicing so a negative index never wraps to the opposite edge.
            x0 = max(0, round((cell.x1 - left) * sx))
            x1 = min(w, round((cell.x2 - left) * sx))
            y0 = max(0, round((top - cell.y2) * sy))
            y1 = min(h, round((top - cell.y1) * sy))
            if x1 <= x0 or y1 <= y0:
                return None
            # Inset to skip borders. The most frequent pixel usually belongs
            # to the background even when a glyph covers the cell centre.
            dx, dy = (x1 - x0) // 12, (y1 - y0) // 12
            area = image[y0 + dy : y1 - dy, x0 + dx : x1 - dx]
            # Nearest-neighbour sampling bounds the work for large cells
            # without blending foreground and background colours.
            pixels = cv2.resize(area, (32, 32), interpolation=cv2.INTER_NEAREST_EXACT)
            b, g, r = pixels.reshape(-1, 3).astype(np.uint32).T
            colors, counts = np.unique((r << 16) | (g << 8) | b, return_counts=True)
            return f"#{colors[counts.argmax()]:06x}"

        # Hybrid filters empty rows and columns but keeps their original labels.
        self.background_colors = pd.DataFrame(
            [
                [sample(self.cells[i][j]) for j in self.df.columns]
                for i in self.df.index
            ],
            index=self.df.index,
            columns=self.df.columns,
            dtype=object,
        )

    def get_pdf_image(self):
        """Compute pdf image and cache it."""
        if self._image is None:
            if self._image_path is None:
                self._image_path = build_file_path_in_temp_dir(
                    os.path.basename(self.filename), ".png"
                )
                backend = ImageConversionBackend(use_fallback=True)
                backend.convert(self.filename, self._image_path, page=self.page)
            self._image = undo_rotation(cv2.imread(self._image_path), self.rotation)
        return self._image

    def set_all_edges(self):
        """Set all table edges to True."""
        for row in self.cells:
            for cell in row:
                cell.left = cell.right = cell.top = cell.bottom = True
        return self

    def set_edges(self, vertical, horizontal, joint_tol=2):
        """Set the edges of the joint.

        Set a cell's edges to True depending on whether the cell's
        coordinates overlap with the line's coordinates within a
        tolerance.

        Parameters
        ----------
        vertical : list
            List of detected vertical lines.
        horizontal : list
            List of detected horizontal lines.
        joint_tol : int, optional
            Tolerance for determining proximity, by default 2
        """
        self._set_vertical_edges(vertical, joint_tol)
        self._set_horizontal_edges(horizontal, joint_tol)
        return self

    def _find_close_point(self, coords, coord, joint_tol):
        for i, t in enumerate(coords):
            if math.isclose(coord, t[0], abs_tol=joint_tol):
                return i
        return None

    def _set_vertical_edges(self, vertical, joint_tol):
        for v in vertical:
            # find closest x coord
            # iterate over y coords and find closest start and end points
            start = self._find_close_point(self.rows, v[3], joint_tol)
            if start is None:
                continue
            end = self._find_close_point(self.rows, v[1], joint_tol)
            if end is None:
                end = len(self.rows)
            i = self._find_close_point(self.cols, v[0], joint_tol)
            self._update_vertical_edges(start, end, i)

    def _update_vertical_edges(self, start, end, index):
        if index is None:  # only right edge
            index = len(self.cols) - 1
            if index >= 0:
                for j in range(start, end):
                    self.cells[j][index].right = True
        elif index == 0:  # only left edge
            for j in range(start, end):
                self.cells[j][0].left = True
        else:  # both left and right edges
            for j in range(start, end):
                self.cells[j][index].left = True
                self.cells[j][index - 1].right = True

    def _set_horizontal_edges(self, horizontal, joint_tol):
        for h in horizontal:
            # find closest y coord
            # iterate over x coords and find closest start and end points
            start = self._find_close_point(self.cols, h[0], joint_tol)
            if start is None:
                continue
            end = self._find_close_point(self.cols, h[2], joint_tol)
            if end is None:
                end = len(self.cols)
            i = self._find_close_point(self.rows, h[1], joint_tol)
            self._update_horizontal_edges(start, end, i)

    def _update_horizontal_edges(self, start, end, index):
        if index is None:  # only bottom edge
            index = len(self.rows) - 1
            if index >= 0:
                for j in range(start, end):
                    self.cells[index][j].bottom = True
        elif index == 0:  # only top edge
            for j in range(start, end):
                self.cells[0][j].top = True
        else:  # both top and bottom edges
            for j in range(start, end):
                self.cells[index][j].top = True
                self.cells[index - 1][j].bottom = True

    def set_border(self):
        """Sets table border edges to True."""
        num_rows = len(self.rows)
        num_cols = len(self.cols)

        # Ensure cells structure is valid
        if num_rows == 0 or num_cols == 0:
            return self  # No rows or columns, nothing to do

        # Check if cells have the expected structure
        if len(self.cells) != num_rows or any(
            len(row) != num_cols for row in self.cells
        ):
            raise ValueError(
                "Inconsistent cells structure: cells should match the dimensions of rows and cols."
            )

        # Set left and right borders for each row
        for row_index in range(num_rows):
            self.cells[row_index][0].left = True  # Set the left border
            self.cells[row_index][num_cols - 1].right = True  # Set the right border

        # Set top and bottom borders for each column
        for col_index in range(num_cols):
            self.cells[0][col_index].top = True  # Set the top border
            self.cells[num_rows - 1][col_index].bottom = True  # Set the bottom border

        return self

    def copy_spanning_text(self, copy_text=None):
        """
        Copies over text in empty spanning cells.

        Parameters
        ----------
        copy_text : list of str, optional (default: None)
            Select one or more of the following strings: {'h', 'v'} to specify
            the direction in which text should be copied over when a cell spans
            multiple rows or columns.

        Returns
        -------
        camelot.core.Table
            The updated table with copied text in spanning cells.

        Notes
        -----
        Iterates the directional copy passes until the table is stable.
        A single pass-per-direction misses cells spanned in *both*
        directions (a 2D span): the source cell from which the
        2D-spanned cell would copy hasn't itself been filled yet, so
        the empty string propagates through. Repeating the chosen
        passes until no cell changes converges in O(spans) iterations
        and fixes the symptom reported in #349.
        """
        if copy_text is None:
            return self

        passes = {"h": self._copy_horizontal_text, "v": self._copy_vertical_text}
        # Cap to a sane upper bound — converges in O(spans) but the
        # loop guards against a hypothetical pathological table.
        for _ in range(max(len(self.cells), 1) * 2):
            changed = False
            for direction in copy_text:
                pass_fn = passes.get(direction)
                if pass_fn is not None and pass_fn():
                    changed = True
            if not changed:
                break

        return self

    def _copy_horizontal_text(self):
        """Copy text rightwards into empty horizontally-spanned cells.

        Fills empty cells that span horizontally with the text from the
        left adjacent cell. Returns ``True`` when at least one cell's
        text was changed — used by :meth:`copy_spanning_text` to decide
        whether another pass is needed.
        """
        changed = False
        for i in range(len(self.cells)):
            # Column 0 has nothing to its left; ``cells[i][-1]`` would read
            # the row's last cell instead.
            for j in range(1, len(self.cells[i])):
                cell = self.cells[i][j]
                if cell.text.strip() == "" and cell.hspan and not cell.left:
                    source = self.cells[i][j - 1].text
                    if source != cell.text:
                        cell.text = source
                        changed = True
        return changed

    def _copy_vertical_text(self):
        """Copy text downwards into empty vertically-spanned cells.

        Fills empty cells that span vertically with the text from the
        top adjacent cell. Returns ``True`` when at least one cell's
        text was changed — used by :meth:`copy_spanning_text` to decide
        whether another pass is needed.
        """
        changed = False
        # Row 0 has nothing above it; ``cells[-1][j]`` would read the
        # table's bottom row instead.
        for i in range(1, len(self.cells)):
            for j in range(len(self.cells[i])):
                cell = self.cells[i][j]
                if cell.text.strip() == "" and cell.vspan and not cell.top:
                    source = self.cells[i - 1][j].text
                    if source != cell.text:
                        cell.text = source
                        changed = True
        return changed

    def to_csv(self, path, **kwargs):
        """Write Table(s) to a comma-separated values (csv) file.

        For kwargs, check :meth:`pandas.DataFrame.to_csv`.

        Parameters
        ----------
        path : str
            Output filepath.

        """
        kw = {"encoding": "utf-8", "index": False, "header": False, "quoting": 1}
        kw.update(kwargs)
        self.df.to_csv(path, **kw)

    def to_json(self, path, **kwargs):
        """Write Table(s) to a JSON file.

        For kwargs, check :meth:`pandas.DataFrame.to_json`. The
        optional ``mode`` kwarg (``"w"`` to overwrite, ``"a"`` to
        append) is consumed by the file-open call; the rest are
        forwarded to ``DataFrame.to_json`` (#317).

        Parameters
        ----------
        path : str
            Output filepath.
        mode : str, optional (default: 'w')
            File open mode. Pass ``"a"`` to append to an existing file
            rather than overwrite it.

        """
        mode = kwargs.pop("mode", "w")
        kw = {"orient": "records"}
        kw.update(kwargs)
        json_string = self.df.to_json(**kw)
        with open(path, mode, encoding="utf-8") as f:
            f.write(json_string)

    def to_excel(self, path, **kwargs):
        """Write Table(s) to an Excel file.

        For kwargs, check :meth:`pandas.DataFrame.to_excel`. The
        optional ``mode`` kwarg is forwarded to
        :class:`pandas.ExcelWriter` (``"w"`` to overwrite, ``"a"`` to
        append a new sheet to an existing workbook) — see #317.

        Parameters
        ----------
        path : str
            Output filepath.
        mode : str, optional (default: 'w')
            ExcelWriter open mode. Use ``"a"`` to add a new sheet to
            an existing workbook (requires openpyxl).

        """
        mode = kwargs.pop("mode", "w")
        # Mirror to_csv defaults: suppress pandas' auto-generated integer
        # row index and column header. Camelot's DataFrame uses positional
        # indices (0, 1, 2, …) for rows and columns, which leak into the
        # Excel output as a meaningless extra row and column. See #634.
        # Users can override by passing index=True / header=True.
        # NB: no "encoding" key — pandas >= 2 removed it from to_excel and
        # passing it raises TypeError.
        kw = {"index": False, "header": False}
        sheet_name = kwargs.pop("sheet_name", f"page-{self.page}-table-{self.order}")
        kw.update(kwargs)
        # Context-manage the writer: a bare ExcelWriter that is never closed
        # leaves the workbook unflushed (empty file) on pandas >= 2.
        # Pandas prefers XlsxWriter when installed, but it cannot append sheets.
        engine = "openpyxl" if mode == "a" else None
        with pd.ExcelWriter(path, mode=mode, engine=engine) as writer:
            _write_excel_sheet(writer, self.df, sheet_name, **kw)

    def to_html(self, path, **kwargs):
        """Write Table(s) to an HTML file.

        For kwargs, check :meth:`pandas.DataFrame.to_html`. The
        optional ``mode`` kwarg is consumed by the file-open call
        (#317).

        Parameters
        ----------
        path : str
            Output filepath.
        mode : str, optional (default: 'w')
            File open mode. Pass ``"a"`` to append to an existing file
            rather than overwrite it.

        """
        mode = kwargs.pop("mode", "w")
        df = self.df
        columns = kwargs.pop("columns", None)
        if columns is not None:
            df = df[list(columns)]
        # By default, pandas writes a line break as the two characters "\n".
        kwargs.setdefault(
            "formatters", [str if is_string_dtype(t) else None for t in df.dtypes]
        )
        html_string = df.to_html(**kwargs)
        with open(path, mode, encoding="utf-8") as f:
            f.write(html_string)

    def to_markdown(self, path, **kwargs):
        """Write Table(s) to a Markdown file.

        For kwargs, check :meth:`pandas.DataFrame.to_markdown`. The
        optional ``mode`` kwarg is consumed by the file-open call —
        passing ``mode="a"`` appends every successive call to the
        same file, leaving a blank line between tables (#317).

        Parameters
        ----------
        path : str
            Output filepath.
        mode : str, optional (default: 'w')
            File open mode. Pass ``"a"`` to append to an existing file
            rather than overwrite it.

        """
        mode = kwargs.pop("mode", "w")
        df = self.df
        if kwargs.get("tablefmt", "pipe") in ("pipe", "github"):
            # In a cell, a line break would start a new row and a pipe a new column.
            df = df.replace(regex={"\n": "<br>", r"\|": r"\\|"})
        if len(df) and not kwargs.keys() & {"disable_numparse", "floatfmt", "intfmt"}:
            # By default, tabulate reads text as numbers and rewrites it: "3.30"
            # becomes 3.3 and "1234567.89" becomes 1.23457e+06.
            first = 1 if kwargs.get("index", True) else 0
            kwargs["disable_numparse"] = [
                i for i, t in enumerate(df.dtypes, first) if is_string_dtype(t)
            ]
        md_string = df.to_markdown(**kwargs)
        with open(path, mode, encoding="utf-8") as f:
            if "a" in mode and md_string and (size := os.fstat(f.fileno()).st_size):
                # GFM needs a blank line between tables. Check just the last
                # two line endings, which can each be a CRLF pair.
                try:
                    with open(path, "rb") as existing:
                        existing.seek(max(0, size - 4))
                        tail = existing.read(4).replace(b"\r\n", b"\n")
                except PermissionError:
                    # A write-only destination still supports append.
                    tail = b""
                if not tail.endswith(b"\n\n"):
                    f.write("\n" if tail.endswith(b"\n") else "\n\n")
            f.write(md_string)

    def to_sqlite(self, path, **kwargs):
        """Write Table(s) to sqlite database.

        For kwargs, check :meth:`pandas.DataFrame.to_sql`.

        Parameters
        ----------
        path : str
            Output filepath.

        """
        kw = {"if_exists": "replace", "index": False}
        kw.update(kwargs)
        table_name = f"page-{self.page}-table-{self.order}"
        with closing(sqlite3.connect(path)) as conn:
            self.df.to_sql(table_name, conn, **kw)
            conn.commit()


def _write_excel_sheet(
    writer: pd.ExcelWriter, df: pd.DataFrame, sheet_name: str, **kwargs: Any
) -> None:
    """Write a frame to an Excel sheet, keeping its text as text.

    Text that starts with ``=`` would become a formula. XlsxWriter also
    turns URLs into hyperlinks and drops those over the link length limit.
    Characters that XML doesn't allow, such as control characters from
    fonts without a Unicode mapping, can't be stored and are left out.
    """
    if writer.engine == "xlsxwriter":
        writer.book.strings_to_formulas = False
        writer.book.strings_to_urls = False
    df = df.replace(_INVALID_XML_CHARS, "", regex=True)
    df.to_excel(writer, sheet_name=sheet_name, **kwargs)
    if writer.engine == "openpyxl":
        for row in writer.sheets[sheet_name].iter_rows():
            for cell in row:
                if cell.data_type in {"f", "e"}:
                    cell.data_type = "s"


def _align_stack_columns(table: Table) -> None:
    """Keep the columns that survived hybrid's empty-column filter."""
    if len(table.cols) <= table.df.shape[1]:
        return
    # The frame still carries the original column positions. Use them to
    # select cells before giving the frame positional labels for concat.
    positions = pd.RangeIndex(len(table.cols)).get_indexer(table.df.columns)
    if -1 in positions:
        return
    table.cols = [table.cols[i] for i in positions]
    table.cells = [[row[i] for i in positions] for row in table.cells]
    table._cols_np_cache = None
    table._col_widths_list = None
    table.df = table.df.set_axis(range(len(positions)), axis=1)


def _stack_background_colors(
    run: list[Table], out_dfs: list[pd.DataFrame]
) -> pd.DataFrame | None:
    """Stack the background colors of a run like its text frames.

    Apply the same repeated-header decision to colors as to the text: each
    table keeps as many trailing color rows as its frame kept text rows.
    """
    if all(t.background_colors is None for t in run):
        return None
    return pd.concat(
        [
            t.background_colors.tail(len(df)).set_axis(df.columns, axis=1)
            if t.background_colors is not None
            else pd.DataFrame(index=df.index, columns=df.columns, dtype=object)
            for t, df in zip(run, out_dfs, strict=True)
        ],
        ignore_index=True,
    )


def _vstack_run(run: list[Table], drop_repeated_header: bool = False) -> Table:
    """Vertically concatenate a run of contiguous Tables (#628 POC).

    All tables in ``run`` must share the same column count — the caller
    (:meth:`TableList.stack_contiguous`) is responsible for that
    invariant. A single-element run is returned via a deep copy so the
    output never aliases the input.

    Geometry:
        * The first table's ``rows`` / ``cells`` / ``_bbox`` stay in
          place. Each subsequent table's y-coordinates are shifted so
          its top sits at the previous table's bottom — the stacked
          result reads as one tall page even though source pages
          differ.

    ``parsing_report`` is mean-aggregated across the run (accuracy,
    whitespace, confidence are averaged); ``page`` and ``order`` are
    taken from the first table.
    """
    if len(run) == 1:
        return copy.deepcopy(run[0])

    out = copy.deepcopy(run[0])
    _align_stack_columns(out)
    out_dfs = [out.df]

    for nxt in run[1:]:
        # Only the first table contributes page metadata. Don't duplicate a
        # continuation's cached page image or parse details just to discard them.
        nxt_copy = copy.copy(nxt)
        _align_stack_columns(nxt_copy)
        drop_header = drop_repeated_header and not nxt_copy.df.empty
        out_dfs.append(nxt_copy.df.iloc[1:] if drop_header else nxt_copy.df)

        # Shift the upcoming table's geometry so its top sits at the
        # current bottom of `out`. PDF coords: y0 = bottom, y1 = top
        # within each table (rows are stored as (top_y, bottom_y) tuples
        # within Table.rows; bbox is (x0, y0, x1, y1)).
        #
        # Geometry shifting needs both tables to carry a _bbox. Parser-
        # built Tables always do; if either is missing one (a Table
        # constructed without going through a parser), skip the geometry
        # merge and just concatenate the DataFrames — the df is what
        # callers of stack_contiguous overwhelmingly want, and a missing
        # bbox means there's no meaningful page geometry to stitch.
        if out._bbox is not None and nxt_copy._bbox is not None:
            out_bottom = out._bbox[1]
            if drop_header:
                nxt_copy.rows = nxt_copy.rows[1:]
                nxt_copy.cells = nxt_copy.cells[1:]
                if not nxt_copy.rows:
                    continue
                # Join at the first retained row, leaving no header-sized gap.
                nxt_top = nxt_copy.rows[0][0]
            else:
                nxt_top = nxt_copy._bbox[3]
            dy = out_bottom - nxt_top
            nxt_copy.rows = [(r0 + dy, r1 + dy) for (r0, r1) in nxt_copy.rows]
            # Rows and bbox are replaced, but the retained cells shift in place.
            nxt_copy.cells = copy.deepcopy(nxt_copy.cells)
            for row in nxt_copy.cells:
                for cell in row:
                    cell.y1 += dy
                    cell.y2 += dy
                    # lb/lt/rb/rt are snapshot tuples set in Cell.__init__;
                    # rebuild them so plotting and any other downstream
                    # geometry consumer sees the shifted coords.
                    cell.lb = (cell.x1, cell.y1)
                    cell.lt = (cell.x1, cell.y2)
                    cell.rb = (cell.x2, cell.y1)
                    cell.rt = (cell.x2, cell.y2)
            nxt_copy._bbox = (
                nxt_copy._bbox[0],
                nxt_copy._bbox[1] + dy,
                nxt_copy._bbox[2],
                nxt_copy._bbox[3] + dy,
            )
            out.rows = out.rows + nxt_copy.rows
            out.cells = out.cells + nxt_copy.cells
            out._bbox = (
                min(out._bbox[0], nxt_copy._bbox[0]),
                nxt_copy._bbox[1],  # new bottom
                max(out._bbox[2], nxt_copy._bbox[2]),
                out._bbox[3],  # original top
            )

    # The first table may already have built its row lookup during parsing.
    # Rebuild lazily against the stitched rows on the next lookup.
    out._rows_np_cache = None
    out._neg_y_tops_list = None
    out._rows_disjoint = False
    out.df = pd.concat(out_dfs, ignore_index=True)
    # `shape` is a plain attribute the parsers set from df; keep it in step
    # so repr() and TableList.filter(min_rows=...) see the stacked size.
    out.shape = out.df.shape

    out.background_colors = _stack_background_colors(run, out_dfs)

    # Average per-table quality metrics across the run. `confidence` is a
    # read-only @property derived from accuracy + whitespace (#659/#739),
    # so it doesn't need explicit assignment — recomputes on next access.
    accs = [t.accuracy for t in run if getattr(t, "accuracy", None) is not None]
    wss = [t.whitespace for t in run if getattr(t, "whitespace", None) is not None]
    if accs:
        out.accuracy = sum(accs) / len(accs)
    if wss:
        out.whitespace = sum(wss) / len(wss)

    return out


class _Kw(TypedDict):
    """Helper class to define file related arguments."""

    path: os.PathLike[Any] | str
    dirname: str
    root: str
    ext: str


class TableList:
    """Defines a list of camelot.core.Table objects.

    Each table can be accessed using its index.

    Attributes
    ----------
    n : int
        Number of tables in the list.

    Examples
    --------
    >>> from camelot.core import TableList
    >>> tables = TableList([])
    >>> tables.n
    0
    >>> tables
    <TableList n=0>

    """

    def __init__(self, tables: Iterable[Table]) -> None:  # noqa D105
        # Materialise the iterable so __len__, __bool__, and __getitem__ work
        # for any Iterable[Table] input (e.g. a generator), not just Sized
        # containers. See #655.
        self._tables: list[Table] = list(tables)

    def __repr__(self):  # noqa D105
        return f"<{self.__class__.__name__} n={self.n}>"

    def __len__(self):  # noqa D105
        return len(self._tables)

    def __getitem__(self, idx: int) -> Table:  # noqa D105
        # _tables is currently typed as Iterable[Table]; #710 materialises it
        # to list[Table] which will let this index without the ignore. Until
        # that lands, silence mypy's (correct) complaint here.
        return self._tables[idx]  # type: ignore[index]

    def __iter__(self) -> Iterator[Table]:  # noqa D105
        return iter(self._tables)

    @staticmethod
    def _format_func(table, f):
        return getattr(table, f"to_{f}")

    @property
    def n(self) -> int:
        """The number of tables in the list."""
        return len(self)

    def filter(
        self,
        min_rows: int = 1,
        min_columns: int = 1,
        min_accuracy: float = 0.0,
        max_whitespace: float = 100.0,
    ) -> TableList:
        """Return a new TableList keeping only tables that pass all thresholds.

        A post-extraction convenience for dropping noise / low-quality
        tables (single stray cells, mostly-empty regions, …). Parsing is
        unchanged — everything is still detected; this just selects from
        the result. Every threshold defaults to a no-op, so calling
        ``filter()`` with no arguments returns an equivalent list and a
        legitimate single-row or single-column table is never dropped
        unless you ask for it.

        Parameters
        ----------
        min_rows : int, optional (default: 1)
            Drop tables with fewer than this many rows.
        min_columns : int, optional (default: 1)
            Drop tables with fewer than this many columns.
        min_accuracy : float, optional (default: 0.0)
            Drop tables whose ``parsing_report`` accuracy (0-100) is below
            this value.
        max_whitespace : float, optional (default: 100.0)
            Drop tables whose ``parsing_report`` whitespace (0-100) is
            above this value.

        Returns
        -------
        camelot.core.TableList
            A new list (the original is left untouched), so calls compose:
            ``tables.filter(min_rows=2).filter(min_accuracy=90)``.

        """
        kept = [
            table
            for table in self._tables
            if table.shape[0] >= min_rows
            and table.shape[1] >= min_columns
            and table.accuracy >= min_accuracy
            and table.whitespace <= max_whitespace
        ]
        return TableList(kept)

    def stack_contiguous(
        self,
        match: str = "column_count",
        keep_first_header: bool = False,
    ) -> TableList:
        """Vertically stack tables that look like continuations across pages.

        Many PDF reports break a single logical table over several pages
        — a header on every page, a footer on every page, body rows in
        between. ``read_pdf`` returns one :class:`Table` per page; this
        helper stitches contiguous ones back together so the resulting
        :class:`TableList` has one entry per *logical* table instead of
        one per *physical* page.

        Parameters
        ----------
        match : str, optional (default: 'column_count')
            How to decide whether two adjacent tables are continuations
            of each other.

            * ``'column_count'`` — same number of columns (the rule from
              #628's POC; the common case).
            * ``'first_row'`` — same column count *and* identical text
              in the first row (catches PDFs that repeat the header on
              every page).
        keep_first_header : bool, optional (default: False)
            When ``match='first_row'``, the matching first row of every
            continuation table is dropped (so the stacked table has
            exactly one header row). Set to ``True`` to keep every
            page's header row in the stacked output.

        Returns
        -------
        camelot.core.TableList
            A new TableList with continuation runs collapsed. Tables
            that don't continue from the previous one (different
            column count or different first row, depending on ``match``)
            are passed through unchanged. The originals in ``self`` are
            not mutated.

        Notes
        -----
        Originally proposed by @TimothyOfDelphi in #628. Consolidates
        #8 / #133 / #357 / #531.

        Limitations:

        * The stacked :class:`Table`'s ``page`` keeps the *first*
          stitched table's page number; ``order`` keeps the first
          table's order. Callers iterating with both shouldn't be
          surprised by a missing row-of-pages.
        * ``parsing_report`` is averaged: ``accuracy`` and
          ``whitespace`` are mean-aggregated across the stitched
          tables; ``confidence`` is recomputed from the averaged
          accuracy + whitespace.
        * Cell geometry (``_bbox``, ``cells``, ``rows``) is preserved
          via the y-shift trick from #628's POC, so downstream
          plotting on a single stitched table still works
          page-locally. Cells from the second-and-later tables are
          shifted to sit below the first table's bottom.
        """
        if match not in ("column_count", "first_row"):
            raise ValueError(
                f"match must be 'column_count' or 'first_row', got {match!r}"
            )
        if not self._tables:
            return TableList([])

        stitched: list[Table] = []
        run: list[Table] = []

        for table in self._tables:
            if not run:
                run.append(table)
                continue
            head = run[-1]
            same_cols = head.df.shape[1] == table.df.shape[1]
            same_header = same_cols and (
                match != "first_row"
                or (
                    list(head.df.iloc[0]) == list(table.df.iloc[0])
                    if not head.df.empty and not table.df.empty
                    else False
                )
            )
            if same_cols and (match == "column_count" or same_header):
                run.append(table)
            else:
                stitched.append(
                    _vstack_run(
                        run,
                        drop_repeated_header=(match == "first_row")
                        and not keep_first_header,
                    )
                )
                run = [table]
        if run:
            stitched.append(
                _vstack_run(
                    run,
                    drop_repeated_header=(match == "first_row")
                    and not keep_first_header,
                )
            )

        return TableList(stitched)

    def _write_file(self, f=None, **kwargs: Unpack[_Kw]) -> list[str]:
        dirname = kwargs["dirname"]
        root = kwargs["root"]
        ext = kwargs["ext"]
        filenames = []
        for table in self._tables:
            filename = f"{root}-page-{table.page}-table-{table.order}{ext}"
            filepath = os.path.join(dirname, filename)
            to_format = self._format_func(table, f)
            to_format(filepath)
            filenames.append(filename)
        return filenames

    def _compress_dir(self, filenames: list[str], **kwargs: Unpack[_Kw]) -> None:
        dirname = kwargs["dirname"]
        zipname = os.path.join(os.path.dirname(kwargs["path"]), kwargs["root"]) + ".zip"
        with zipfile.ZipFile(
            zipname, "w", zipfile.ZIP_DEFLATED, allowZip64=True, compresslevel=9
        ) as z:
            for filename in filenames:
                z.write(os.path.join(dirname, filename), filename)

    def export(self, path: str, f="csv", compress=False):
        """Export the list of tables to specified file format.

        Parameters
        ----------
        path : str
            Output filepath.
        f : str
            File format. Can be csv, excel, html, json, markdown or sqlite.
        compress : bool
            Whether or not to add files to a ZIP archive.

        The directory of ``path`` is created if it does not exist.

        """
        outdir = os.path.dirname(path)
        if outdir:
            os.makedirs(outdir, exist_ok=True)
        if compress:
            with tempfile.TemporaryDirectory() as dirname:
                self._export_to_dir(path, f, dirname, compress=True)
        else:
            self._export_to_dir(path, f, outdir, compress=False)

    def _export_to_dir(
        self, path: str, f: object, dirname: str, *, compress: bool
    ) -> None:
        """Write tables into the output directory or a ZIP staging directory."""
        basename = os.path.basename(path)
        root, ext = os.path.splitext(basename)

        kwargs: _Kw = {"path": path, "dirname": dirname, "root": root, "ext": ext}

        if f in ["csv", "html", "json", "markdown"]:
            filenames = self._write_file(f=f, **kwargs)
            if compress:
                self._compress_dir(filenames, **kwargs)
        elif f == "excel":
            # A workbook needs a sheet, so with no tables there is no file,
            # as with the other formats.
            filenames = [basename] if self._tables else []
            if self._tables:
                filepath = os.path.join(dirname, basename)
                writer = pd.ExcelWriter(filepath)
                for table in self._tables:
                    sheet_name = f"page-{table.page}-table-{table.order}"
                    # Same defaults as Table.to_excel (#634): don't write
                    # pandas' positional row index and column header.
                    _write_excel_sheet(
                        writer, table.df, sheet_name, index=False, header=False
                    )
                writer.close()
            if compress:
                self._compress_dir(filenames, **kwargs)
        elif f == "sqlite":
            filepath = os.path.join(dirname, basename)
            for table in self._tables:
                table.to_sqlite(filepath)
            if compress:
                self._compress_dir([basename] if self._tables else [], **kwargs)
        else:
            raise ValueError(
                f"Unknown export format {f!r}: use csv, excel, html, json, "
                "markdown or sqlite"
            )

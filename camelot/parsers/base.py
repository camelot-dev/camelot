"""Defines a base parser. As well as generic methods for other parsers."""

import logging
import math
import os
import warnings
from collections import defaultdict

import pandas as pd

from ..core import Table
from ..utils import bbox_from_str
from ..utils import compute_accuracy
from ..utils import compute_whitespace
from ..utils import get_table_index
from ..utils import in_reading_order
from ..utils import text_in_bbox
from ..utils import text_replace

logger = logging.getLogger("camelot")


class BaseParser:
    """Defines a base parser."""

    def __init__(
        self,
        parser_id,
        table_regions=None,
        table_areas=None,
        header_text=None,
        footer_text=None,
        copy_text=None,
        split_text=False,
        strip_text="",
        replace_text=None,
        shift_text=None,
        flag_size=False,
        debug=False,
    ):
        self.id = parser_id
        self.table_regions = table_regions
        self.table_areas = table_areas
        self.header_text = header_text
        self.footer_text = footer_text
        self.table_bbox_parses = {}

        self.columns = None
        self.copy_text = copy_text
        self.split_text = split_text
        self.strip_text = strip_text
        # See `read_pdf` docstring + #482. None / empty dict = no-op.
        self.replace_text = replace_text or None
        self.shift_text = shift_text

        self.flag_size = flag_size

        self.rootname = None
        self.t_bbox = None

        # For plotting details of parsing algorithms
        self.resolution = 300  # default plotting resolution of the PDF.
        self.parse_details = {}
        if not debug:
            self.parse_details = None

    def table_bboxes(self):
        """Return a list of table bounding boxes sorted by position .

        Returns
        -------
        [type]
            [description]
        """
        return sorted(self.table_bbox_parses.keys(), key=lambda x: x[1], reverse=True)

    def prepare_page_parse(
        self,
        filename,
        layout,
        dimensions,
        page_idx,
        images,
        horizontal_text,
        vertical_text,
        rotation,
        layout_kwargs,
        password=None,
    ):
        """Prepare the page for parsing."""
        self.filename = filename
        #: Password of an encrypted document, needed to rasterise its pages.
        self.password = password
        self.layout_kwargs = layout_kwargs
        self.layout = layout
        self.dimensions = dimensions
        self.page = page_idx
        self.images = images
        self.horizontal_text = horizontal_text
        self.vertical_text = vertical_text
        self.rotation = rotation
        self.pdf_width, self.pdf_height = self.dimensions
        self.rootname, __ = os.path.splitext(self.filename)

        if self.parse_details is not None:
            self.parse_details["table_regions"] = self.table_regions
            self.parse_details["table_areas"] = self.table_areas

    def _apply_regions_filter(self, textlines):
        """If regions have been specified, filter textlines to these regions.

        Parameters
        ----------
        textlines : list
            list of textlines to be filtered

        Returns
        -------
        filtered_textlines : list of textlines within the regions specified

        """
        filtered_textlines = []
        if self.table_regions is None:
            filtered_textlines.extend(textlines)
        else:
            for region_str in self.table_regions:
                region_text = text_in_bbox(bbox_from_str(region_str), textlines)
                filtered_textlines.extend(region_text)
        return filtered_textlines

    def _document_has_no_text(self):
        """Detect image only documents and warns.

        Returns
        -------
        has_no_text : bool
            Whether the document doesn't have any text at all.
        """
        if not self.horizontal_text:
            if self.images:
                warnings.warn(
                    f"page-{self.page} is image-based, "
                    "camelot only works on text-based pages.",
                    stacklevel=1,
                )
            else:
                warnings.warn(f"No tables found on page-{self.page}", stacklevel=2)
            return True
        return False

    def _initialize_new_table(self, table_idx, bbox, cols, rows):
        """Initialize new table object, ready to be populated.

        Parameters
        ----------
        table_idx : int
            Index of this table within the pdf page analyzed
        bbox : set
            bounding box of this table within the pdf page analyzed
        cols : list
            list of coordinate boundaries tuples (left, right)
        rows : list
            list of coordinate boundaries tuples (bottom, top)

        Returns
        -------
        table : camelot.core.Table

        """
        table = Table(cols, rows)
        table.page = self.page
        table.order = table_idx + 1
        table.rotation = self.rotation
        table._bbox = bbox
        return table

    @staticmethod
    def _reduce_index(t, idx, shift_text):
        """
        Reduces index of a text object if it lies within a spanning cell.

        Only useful for some parsers (e.g. Lattice), base method is a
        noop.
        """
        return idx

    def _crosses_ruling(self, table, t, direction) -> bool:
        """Tell whether a textline crosses a ruled cell edge.

        Only useful for some parsers (e.g. Lattice), base method is a
        noop.
        """
        return False

    def compute_parse_errors(self, table):
        """Compute parse errors for the table .

        Parameters
        ----------
        table : camelot.core.Table

        Returns
        -------
        Tuple
            Parse errors
        """
        pos_errors = []
        # Process textlines from both orientations in a single global
        # reading-order stream (-y0 top-first, then x0 left-first) rather
        # than the previous vertical-pass-then-horizontal-pass loop.
        #
        # Cell.text is an *appending* setter, so the order textlines are
        # visited determines the order their fragments concatenate in a
        # cell. The old "all vertical, then all horizontal" order meant a
        # glyph that playa happened to classify as a vertical textline
        # (e.g. a lone single character split off from a word) was
        # appended *before* the horizontal textlines of the same cell —
        # floating it to the front of the cell text. Reported as #385
        # ('d' of 'dihydroclorid' jumping to the start of the cell).
        #
        # Sorting both orientations together by reading order places each
        # textline by its own position, so the cell accumulates
        # top-to-bottom, left-to-right regardless of orientation tag.
        #
        # The bottom of a textline depends on its font and size, so the texts
        # of a cell are collected first and then put in order line by line.
        cell_texts = defaultdict(list)
        textlines = [
            (t, direction)
            for direction in ("vertical", "horizontal")
            for t in self.t_bbox[direction]
        ]
        textlines.sort(key=lambda td: (-td[0].y0, td[0].x0))
        for t, direction in textlines:
            indices, error = get_table_index(
                table,
                t,
                direction,
                split_text=self.split_text or self._crosses_ruling(table, t, direction),
                flag_size=self.flag_size,
                strip_text=self.strip_text,
            )
            if len(indices) > 0:
                if indices[0][:2] != (-1, -1):
                    pos_errors.append(error)
                    indices = type(self)._reduce_index(
                        table, indices, shift_text=self.shift_text
                    )
                    for r_idx, c_idx, text in indices:
                        # replace_text (#482) is applied after the
                        # split/strip/flag-size pipeline, at the
                        # last point before the text reaches the
                        # output cell. Order: strip first (already
                        # done upstream in get_table_index), then
                        # replace, then assign.
                        if self.replace_text:
                            text = text_replace(text, self.replace_text)
                        cell_texts[r_idx, c_idx].append((t, text))
        for (r_idx, c_idx), texts in cell_texts.items():
            for text in in_reading_order(texts):
                table.cells[r_idx][c_idx].text = text
        return pos_errors

    def _generate_columns_and_rows(self, bbox, user_cols):
        # Pure virtual, must be defined by the derived parser
        raise NotImplementedError()

    def _generate_table(self, table_idx, bbox, cols, rows, **kwargs):
        # Pure virtual, must be defined by the derived parser
        raise NotImplementedError()

    def _generate_table_bbox(self):
        # Pure virtual, must be defined by the derived parser
        raise NotImplementedError()

    def _reject_table(self, table) -> bool:
        """Hook: return True to drop a freshly built table before it's kept.

        Default keeps everything. Parsers override this to apply a
        precision gate (e.g. Lattice drops mostly-empty ruled grids that
        are detection noise rather than real tables).
        """
        return False

    def _postprocess_tables(self, tables):
        """Hook: transform the per-page table list before it's returned.

        Default returns it unchanged. Parsers override this to apply
        cross-table cleanups (e.g. Network suppresses nested/overlapping
        duplicate detections of the same table).
        """
        return tables

    def _column_area(self, bbox):
        """Return the original table area for column lookup."""
        return bbox

    def extract_tables(self):
        """Extract tables from the document."""
        if self._document_has_no_text():
            return []

        # Identify plausible areas within the doc where tables lie,
        # populate table_bbox keys with these areas.
        self._generate_table_bbox()

        # Pair columns with the supplied areas before reading the surviving
        # tables in page order. An empty area must not shift later specs.
        area_indices = {}
        if self.table_areas is not None and self.columns:
            for index, area in enumerate(self.table_areas):
                area_indices.setdefault(bbox_from_str(area), index)

        _tables = []
        # sort tables based on y-coord
        for table_idx, bbox in enumerate(self.table_bboxes()):
            # Re-use the last user-supplied column spec when more tables are
            # discovered than column specs were supplied (#112). The previous
            # behaviour raised IndexError on the second extra table, which
            # is the wrong failure mode when the columns are meant to apply
            # to "however many tables match this layout".
            if self.columns is not None and self.columns:
                col_idx = area_indices.get(self._column_area(bbox), table_idx)
                if col_idx >= len(self.columns):
                    col_idx = -1
                col_spec = self.columns[col_idx]
            else:
                col_spec = ""
            if col_spec != "":
                # user has to input boundary columns too
                # take (0, pdf_width) by default
                # similar to else condition
                # len can't be 1
                user_cols = col_spec.split(",")
                user_cols = [float(c) for c in user_cols]
            else:
                user_cols = None

            cols, rows, v_s, h_s = self._generate_columns_and_rows(bbox, user_cols)
            table = self._generate_table(table_idx, bbox, cols, rows, v_s=v_s, h_s=h_s)
            if not self._reject_table(table):
                _tables.append(table)
        _tables = self._postprocess_tables(_tables)

        # Number only the tables that are kept, so that a dropped one does not
        # leave a gap in the reports and in the names of exported files.
        for order, table in enumerate(_tables, start=1):
            table.order = order
        return _tables

    def record_parse_metadata(self, table):
        """Record data about the origin of the table."""
        table.flavor = self.id
        table.filename = self.filename
        if table._bbox in self.table_bbox_parses:
            table.parse = self.table_bbox_parses[table._bbox]
        else:
            # Handle the KeyError gracefully by returning empty lists
            # or by performing alternative logic, such as using a default
            # bounding box or skipping the table.
            logger.warning(
                f"Bounding box {table._bbox} not found in table_bbox_parses."
            )
            return
        table.parse_details = self.parse_details
        pos_errors = self.compute_parse_errors(table)
        table.accuracy = compute_accuracy([[100, pos_errors]])

        if self.copy_text is not None:
            table.copy_spanning_text(self.copy_text)

        data = table.data
        table.df = pd.DataFrame(data)
        table.shape = table.df.shape

        table.whitespace = compute_whitespace(data)
        table.pdf_size = (self.pdf_width, self.pdf_height)

        _text = []
        _text.extend([(t.x0, t.y0, t.x1, t.y1) for t in self.horizontal_text])
        _text.extend([(t.x0, t.y0, t.x1, t.y1) for t in self.vertical_text])
        table._text = _text
        table.textlines = self.horizontal_text + self.vertical_text


class TextBaseParser(BaseParser):
    """Base class for all text parsers."""

    def __init__(
        self,
        parser_id,
        table_regions=None,
        table_areas=None,
        columns=None,
        header_text=None,
        footer_text=None,
        flag_size=False,
        split_text=False,
        strip_text="",
        replace_text=None,
        edge_tol=50,
        row_tol=2,
        column_tol=0,
        debug=False,
        **kwargs,
    ):
        """Initialize the text base parser class with default values."""
        super().__init__(
            parser_id,
            table_regions=table_regions,
            table_areas=table_areas,
            header_text=header_text,
            footer_text=footer_text,
            split_text=split_text,
            strip_text=strip_text,
            replace_text=replace_text,
            flag_size=flag_size,
            debug=debug,
        )
        self.columns = columns
        self._validate_columns()
        self.edge_tol = edge_tol
        self.row_tol = row_tol
        self.column_tol = column_tol

    @staticmethod
    def _group_rows(text, row_tol=2):
        """
        Group PDFMiner text objects into rows vertically within a tolerance.

        Parameters
        ----------
        text : list
            List of PDFMiner text objects.
        row_tol : int, optional (default: 2)

        Returns
        -------
        rows : list
            Two-dimensional list of text objects grouped into rows.

        """
        row_y = None
        rows = []
        temp = []
        text.sort(key=lambda x: (-x.y0, x.x0))
        non_empty_text = [t for t in text if t.get_text().strip()]
        for t in non_empty_text:
            # is checking for upright necessary?
            # if t.get_text().strip() and all([obj.upright \
            #   for obj in t._objs
            # if type(obj) is LTChar]):
            if row_y is None:
                row_y = t.y0
            elif not math.isclose(row_y, t.y0, abs_tol=row_tol):
                rows.append(sorted(temp, key=lambda t: t.x0))
                temp = []
                # We update the row's bottom as we go, to be forgiving if there
                # is a gradual change across multiple columns.
                row_y = t.y0
            temp.append(t)
        rows.append(sorted(temp, key=lambda t: t.x0))
        return rows

    @staticmethod
    def _merge_columns(cl, column_tol=0):
        """Merge column boundaries if they overlap or lie within a tolerance.

        Parameters
        ----------
        cl : list
            List of column x-coordinate tuples.
        column_tol : int, optional (default: 0)

        Returns
        -------
        merged : list
            List of merged column x-coordinate tuples.

        """
        merged = []
        for higher in cl:
            if not merged:
                merged.append(higher)
            else:
                lower = merged[-1]
                if column_tol >= 0:
                    if higher[0] <= lower[1] or math.isclose(
                        higher[0], lower[1], abs_tol=column_tol
                    ):
                        upper_bound = max(lower[1], higher[1])
                        lower_bound = min(lower[0], higher[0])
                        merged[-1] = (lower_bound, upper_bound)
                    else:
                        merged.append(higher)
                elif column_tol < 0:
                    if higher[0] <= lower[1]:
                        if math.isclose(higher[0], lower[1], abs_tol=abs(column_tol)):
                            merged.append(higher)
                        else:
                            upper_bound = max(lower[1], higher[1])
                            lower_bound = min(lower[0], higher[0])
                            merged[-1] = (lower_bound, upper_bound)
                    else:
                        merged.append(higher)
        return merged

    @staticmethod
    def _join_rows(rows_grouped, text_y_max, text_y_min):
        """
        Make row coordinates continuous.

        For the row to "touch"
        we split the existing gap between them in half.

        Parameters
        ----------
        rows_grouped : list
            Two-dimensional list of text objects grouped into rows.
        text_y_max : int
        text_y_min : int

        Returns
        -------
        rows : list
            List of continuous row y-coordinate tuples.

        """
        row_boundaries = [
            [max(t.y1 for t in r), min(t.y0 for t in r)] for r in rows_grouped
        ]
        for i in range(0, len(row_boundaries) - 1):
            top_row = row_boundaries[i]
            bottom_row = row_boundaries[i + 1]
            top_row[1] = bottom_row[0] = (top_row[1] + bottom_row[0]) / 2
        row_boundaries[0][0] = text_y_max
        row_boundaries[-1][1] = text_y_min
        return row_boundaries

    @staticmethod
    def _add_columns(cols, text, row_tol):
        """Adds columns to existing list.

        By taking into account
        the text that lies outside the current column x-coordinates.

        Parameters
        ----------
        cols : list
            List of column x-coordinate tuples.
        text : list
            List of PDFMiner text objects.
        ytol : int

        Returns
        -------
        cols : list
            Updated list of column x-coordinate tuples.

        """
        if text:
            text = TextBaseParser._group_rows(text, row_tol=row_tol)
            elements = [len(r) for r in text]
            new_cols = [
                (t.x0, t.x1) for r in text if len(r) == max(elements) for t in r
            ]
            cols.extend(TextBaseParser._merge_columns(sorted(new_cols)))
        return cols

    @staticmethod
    def _join_columns(cols, text_x_min, text_x_max):
        """Makes column coordinates continuous.

        Parameters
        ----------
        cols : list
            List of column x-coordinate tuples.
        text_x_min : int
        text_y_max : int

        Returns
        -------
        cols : list
            Updated list of column x-coordinate tuples.

        """
        cols = sorted(cols)
        cols = [(cols[i][0] + cols[i - 1][1]) / 2 for i in range(1, len(cols))]
        cols.insert(0, text_x_min)
        cols.append(text_x_max)
        cols = [(cols[i], cols[i + 1]) for i in range(0, len(cols) - 1)]
        return cols

    def _validate_columns(self):
        if self.table_areas is not None and self.columns is not None:
            if len(self.table_areas) != len(self.columns):
                raise ValueError("Length of table_areas and columns should be equal")

    def _generate_table(self, table_idx, bbox, cols, rows, **kwargs):
        table = self._initialize_new_table(table_idx, bbox, cols, rows)
        table = table.set_all_edges()
        self.record_parse_metadata(table)

        return table

    def record_parse_metadata(self, table):
        """Record data about the origin of the table."""
        super().record_parse_metadata(table)
        # for plotting
        table._segments = None

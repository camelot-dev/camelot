"""Implementation of the Stream table parser."""

import warnings

from ..core import TextEdges
from ..utils import bbox_from_str
from ..utils import bbox_from_textlines
from ..utils import text_in_bbox
from ..utils import text_in_bbox_per_axis
from .base import TextBaseParser


class Stream(TextBaseParser):
    """Stream method of parsing looks for spaces between text to parse the table.

    If you want to specify columns when specifying multiple table
    areas, make sure that the length of both lists are equal.

    Parameters
    ----------
    table_regions : list, optional (default: None)
        List of page regions that may contain tables of the form x1,y1,x2,y2
        where (x1, y1) -> left-top and (x2, y2) -> right-bottom
        in PDF coordinate space.
    table_areas : list, optional (default: None)
        List of table area strings of the form x1,y1,x2,y2
        where (x1, y1) -> left-top and (x2, y2) -> right-bottom
        in PDF coordinate space.
    header_text : list, optional (default: None)
        List of substrings identifying a text line above the table.
        When table_areas is not set, the matched line's bottom
        coordinate is used as the table area's top edge.
    footer_text : list, optional (default: None)
        List of substrings identifying a text line below the table.
        When table_areas is not set, the matched line's top coordinate
        is used as the table area's bottom edge.
    columns : list, optional (default: None)
        List of column x-coordinates strings where the coordinates
        are comma-separated.
    split_text : bool, optional (default: False)
        Split text that spans across multiple cells.
    flag_size : bool, optional (default: False)
        Flag text based on font size. Useful to detect
        super/subscripts. Adds <s></s> around flagged text.
    strip_text : str, optional (default: '')
        Characters that should be stripped from a string before
        assigning it to a cell.
    edge_tol : int, optional (default: 50)
        Tolerance parameter for extending textedges vertically.
    row_tol : int, optional (default: 2)
        Tolerance parameter used to combine text vertically,
        to generate rows.
    column_tol : int, optional (default: 0)
        Tolerance parameter used to combine text horizontally,
        to generate columns.

    """

    def __init__(
        self,
        table_regions=None,
        table_areas=None,
        header_text=None,
        footer_text=None,
        columns=None,
        split_text=False,
        flag_size=False,
        strip_text="",
        replace_text=None,
        edge_tol=50,
        row_tol=2,
        column_tol=0,
        **kwargs,
    ):
        super().__init__(
            "stream",
            table_regions=table_regions,
            table_areas=table_areas,
            header_text=header_text,
            footer_text=footer_text,
            columns=columns,
            # _validate_columns()
            split_text=split_text,
            flag_size=flag_size,
            strip_text=strip_text,
            replace_text=replace_text,
            edge_tol=edge_tol,
            row_tol=row_tol,
            column_tol=column_tol,
        )
        self.textedges = []

    def _nurminen_table_detection(self, textlines):
        """Anssi Nurminen's Table detection algorithm.

        A general implementation of the table detection algorithm
        described by Anssi Nurminen's master's thesis.
        Link: https://dspace.cc.tut.fi/dpub/bitstream/handle/123456789/21520/Nurminen.pdf?sequence=3

        Assumes that tables are situated relatively far apart
        vertically.
        """
        # sort textlines in reading order
        textlines.sort(key=lambda x: (-x.y0, x.x0))
        textedges = TextEdges(edge_tol=self.edge_tol)
        # generate left, middle and right textedges
        textedges.generate(textlines)
        # select relevant edges
        relevant_textedges = textedges.get_relevant()
        self.textedges.extend(relevant_textedges)
        # guess table areas using textlines and relevant edges
        table_bbox = textedges.get_table_areas(textlines, relevant_textedges)
        # treat whole page as table area if no table areas found, or each
        # table region if the search was restricted to regions
        if not table_bbox:
            if self.table_regions:
                table_bbox = {bbox_from_str(r): None for r in self.table_regions}
            else:
                table_bbox = {(0, 0, self.pdf_width, self.pdf_height): None}

        return table_bbox

    @staticmethod
    def _normalize_text_anchors(anchors):
        if anchors is None:
            return []
        if isinstance(anchors, str):
            anchors = [anchors]
        return [anchor for anchor in anchors if anchor]

    @staticmethod
    def _find_text_anchor(textlines, anchors, reverse=False):
        if not anchors:
            return None
        ordered_textlines = sorted(
            textlines,
            key=lambda textline: (
                textline.y0 if reverse else -textline.y0,
                textline.x0,
            ),
        )
        for textline in ordered_textlines:
            text = textline.get_text().strip()
            if any(anchor in text for anchor in anchors):
                return textline
        return None

    def _intersect_bbox_with_table_regions(self, bbox):
        if self.table_regions is None:
            return [bbox]

        bboxes = []
        for region_str in self.table_regions:
            region_bbox = bbox_from_str(region_str)
            region_intersection = (
                max(bbox[0], region_bbox[0]),
                max(bbox[1], region_bbox[1]),
                min(bbox[2], region_bbox[2]),
                min(bbox[3], region_bbox[3]),
            )
            if (
                region_intersection[0] < region_intersection[2]
                and region_intersection[1] < region_intersection[3]
            ):
                bboxes.append(region_intersection)
        return bboxes

    def _generate_table_bbox_from_text_anchors(self):
        header_anchors = self._normalize_text_anchors(self.header_text)
        footer_anchors = self._normalize_text_anchors(self.footer_text)
        if not header_anchors and not footer_anchors:
            return None

        header_line = self._find_text_anchor(self.horizontal_text, header_anchors)
        footer_line = self._find_text_anchor(
            self.horizontal_text, footer_anchors, reverse=True
        )
        if (header_anchors and header_line is None) or (
            footer_anchors and footer_line is None
        ):
            return None

        top = header_line.y0 if header_line is not None else self.pdf_height
        bottom = footer_line.y1 if footer_line is not None else 0
        if bottom >= top:
            return None

        bbox = (0, bottom, self.pdf_width, top)
        bboxes = self._intersect_bbox_with_table_regions(bbox)
        if not bboxes:
            return None
        return {bbox: None for bbox in bboxes}

    def record_parse_metadata(self, table):
        """Record data about the origin of the table."""
        super().record_parse_metadata(table)
        table._textedges = self.textedges

    def _generate_table_bbox(self):
        if self.table_areas is None:
            table_bbox_parses = self._generate_table_bbox_from_text_anchors()
            if table_bbox_parses is None:
                hor_text = self.horizontal_text
                if self.table_regions is not None:
                    # filter horizontal text
                    hor_text = []
                    for region_str in self.table_regions:
                        region_text = text_in_bbox(
                            bbox_from_str(region_str), self.horizontal_text
                        )
                        hor_text.extend(region_text)
                # find tables based on nurminen's detection algorithm
                table_bbox_parses = self._nurminen_table_detection(hor_text)
        else:
            table_bbox_parses = {}
            for area_str in self.table_areas:
                table_bbox_parses[bbox_from_str(area_str)] = None
        self.table_bbox_parses = {}
        for bbox, parse in table_bbox_parses.items():
            if any(
                t.get_text().strip() for t in text_in_bbox(bbox, self.horizontal_text)
            ):
                self.table_bbox_parses[bbox] = parse
            else:
                # nothing but whitespace, or no text at all, to build a table from
                bbox = tuple(float(x) if x else x for x in bbox)
                warnings.warn(f"No tables found in table area {bbox}", stacklevel=2)

    def _generate_columns_and_rows(self, bbox, user_cols):
        # select elements which lie within table_bbox
        self.t_bbox = text_in_bbox_per_axis(
            bbox, self.horizontal_text, self.vertical_text
        )

        text_x_min, text_y_min, text_x_max, text_y_max = bbox_from_textlines(
            self.t_bbox["horizontal"] + self.t_bbox["vertical"]
        )

        rows_grouped = self._group_rows(self.t_bbox["horizontal"], row_tol=self.row_tol)
        rows = self._join_rows(rows_grouped, text_y_max, text_y_min)
        elements = [len(r) for r in rows_grouped]

        if user_cols is not None:
            cols = [text_x_min] + user_cols + [text_x_max]
            cols = [(cols[i], cols[i + 1]) for i in range(0, len(cols) - 1)]
        else:
            # calculate mode of the list of number of elements in
            # each row to guess the number of columns
            if not len(elements):
                cols = [(text_x_min, text_x_max)]
            else:
                ncols = max(set(elements), key=elements.count)
                if ncols == 1:
                    # if mode is 1, the page usually contains not tables
                    # but there can be cases where the list can be skewed,
                    # try to remove all 1s from list in this case and
                    # see if the list contains elements, if yes, then use
                    # the mode after removing 1s
                    elements = list(filter(lambda x: x != 1, elements))
                    if elements:
                        ncols = max(set(elements), key=elements.count)
                    else:
                        # ensure ultimate error message compatibility
                        bbox = tuple(float(x) if x else x for x in bbox)
                        warnings.warn(
                            f"No tables found in table area {bbox}", stacklevel=2
                        )
                cols = [
                    (t.x0, t.x1) for r in rows_grouped if len(r) == ncols for t in r
                ]
                cols = self._merge_columns(sorted(cols), column_tol=self.column_tol)
                inner_text = []
                for i in range(1, len(cols)):
                    left = cols[i - 1][1]
                    right = cols[i][0]
                    inner_text.extend(
                        [
                            t
                            for direction in self.t_bbox
                            for t in self.t_bbox[direction]
                            if t.x0 > left and t.x1 < right
                        ]
                    )

                # Guard against `cols` being empty: when no row in
                # rows_grouped has exactly `ncols` columns, _merge_columns
                # returns []. The outer_text comprehension below indexes
                # cols[-1] and cols[0], which would IndexError. Reported
                # as #390 (Lafayette/Concord/Orinda housing-element PDFs).
                if cols:
                    outer_text = [
                        t
                        for direction in self.t_bbox
                        for t in self.t_bbox[direction]
                        if t.x0 > cols[-1][1] or t.x1 < cols[0][0]
                    ]
                    inner_text.extend(outer_text)
                    cols = self._add_columns(cols, inner_text, self.row_tol)
                    cols = self._join_columns(cols, text_x_min, text_x_max)
        return cols, rows, None, None

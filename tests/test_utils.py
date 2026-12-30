"""Test to check intersection logic when no intersection area returned."""

import contextlib
import gzip
import http.server
import os
import random
import threading
import zlib
from types import SimpleNamespace
from unittest import mock

import playa.miner as pm
import pytest
from playa.miner import LAParams
from playa.miner import LTAnno
from playa.miner import LTChar
from playa.miner import LTTextBoxHorizontal
from playa.miner import LTTextLine

import camelot
from camelot.core import Table
from camelot.utils import _text_in_bbox_loop
from camelot.utils import bbox_from_str
from camelot.utils import bbox_from_textlines
from camelot.utils import bbox_intersection_area
from camelot.utils import bboxes_overlap
from camelot.utils import calculate_assignment_error
from camelot.utils import compute_accuracy
from camelot.utils import download_url
from camelot.utils import flag_font_size
from camelot.utils import get_rotation
from camelot.utils import get_table_index
from camelot.utils import image_bbox_to_pdf
from camelot.utils import split_textline
from camelot.utils import text_in_bbox
from tests.doubles import TextlineStub


def get_text_from_pdf(filename):
    """Method to extract text object from pdf."""
    for layout in pm.extract(filename, LAParams()):
        for element in layout:
            if isinstance(element, LTTextBoxHorizontal):
                return element


def test_bbox_intersection_text(testdir):
    """
    Test to check area of intersection between both boxes when no intersection area returned.
    """
    filename1 = os.path.join(testdir, "foo.pdf")
    pdftextelement1 = get_text_from_pdf(filename1)
    filename2 = os.path.join(testdir, "tabula/12s0324.pdf")
    pdftextelement2 = get_text_from_pdf(filename2)

    assert bbox_intersection_area(pdftextelement1, pdftextelement2) == 0.0


def _char_stub(text, size):
    """Stand-in for a PDFMiner LTChar: text plus its glyph box size.

    ``spec=LTChar`` keeps the typeguard session happy with the
    ``list[LTChar | LTAnno]`` annotation of flag_font_size.
    """
    char = mock.MagicMock(spec=LTChar)
    char.get_text.return_value = text
    char.height = float(size)
    char.width = float(size)
    return char


def _chars(*runs):
    return [_char_stub(ch, size) for text, size in runs for ch in text]


@pytest.mark.parametrize("direction", ["horizontal", "vertical"])
@pytest.mark.parametrize(
    ("runs", "expected"),
    [
        ([("H", 10), ("2", 6), ("O", 10)], "H<s>2</s>O"),
        ([("x", 10), ("2", 6), ("+y", 10), ("2", 6)], "x<s>2</s>+y<s>2</s>"),
        ([("1", 6), ("st place", 10)], "<s>1</s>st place"),
        ([("Area 10", 10), ("3", 6), (" km", 10)], "Area 10<s>3</s> km"),
    ],
)
def test_flag_font_size_keeps_reading_order(runs, expected, direction):
    assert flag_font_size(_chars(*runs), direction) == expected


@pytest.mark.parametrize(
    ("direction", "expected"),
    [
        ("horizontal", [(0, 0, "a"), (0, 1, "b")]),
        ("vertical", [(0, 0, "a"), (1, 0, "b")]),
    ],
)
def test_split_textline_keeps_text_in_merged_cell(direction, expected):
    # "a" is in the first cell, "b" in a merged cell made of the other two
    if direction == "horizontal":
        table = Table([(0, 10), (10, 20), (20, 30)], [(10, 0)]).set_all_edges()
        table.cells[0][1].right = table.cells[0][2].left = False
        boxes = [(4, 4, 6, 6), (14, 4, 16, 6)]
    else:
        table = Table([(0, 10)], [(30, 20), (20, 10), (10, 0)]).set_all_edges()
        table.cells[1][0].bottom = table.cells[2][0].top = False
        boxes = [(4, 24, 6, 26), (4, 14, 6, 16)]

    chars = _chars(("ab", 2))
    for char, box in zip(chars, boxes, strict=True):
        char.x0, char.y0, char.x1, char.y1 = box
    textline = mock.MagicMock(spec=LTTextLine)
    textline.is_empty.return_value = False
    textline.bbox = bbox_from_textlines(chars)
    textline._objs = chars

    assert split_textline(table, textline, direction) == expected


def test_split_textline_flags_a_size_after_a_space():
    # The space is a LTAnno, which has no position and goes to every cell
    table = Table([(0, 10), (10, 20)], [(10, 0)]).set_all_edges()
    chars = _chars(("ab", 4), ("2", 2), ("d", 4))
    for char, x in zip(chars, (0, 2, 5, 14), strict=True):
        char.x0, char.y0, char.x1, char.y1 = x, 4, x + 2, 6
    textline = mock.MagicMock(spec=LTTextLine)
    textline.is_empty.return_value = False
    textline.bbox = bbox_from_textlines(chars)
    textline._objs = [*chars[:2], LTAnno(" "), *chars[2:], LTAnno("\n")]

    cells = split_textline(table, textline, "horizontal", flag_size=True)
    assert [(r, c, text.strip()) for r, c, text in cells] == [
        (0, 0, "ab <s>2</s>"),
        (0, 1, "d"),
    ]


def test_replace_text_in_a_split_line(testdir):
    filename = os.path.join(testdir, "tabula/schools.pdf")
    tables = camelot.read_pdf(
        filename,
        flavor="network",
        split_text=True,
        replace_text={"0 retired": "none retired"},
    )
    text = "\n".join(cell for row in tables[0].data for cell in row)
    assert "none retired" in text
    assert "0 retired" not in text


@pytest.mark.parametrize(
    ("runs", "expected"),
    [
        ([("No.", 10), "\n", ("of HHs", 10)], "No.\nof HHs"),
        ([("24.91", 10), ("2", 6), "\n"], "24.91<s>2</s>\n"),
        ([("x", 10), ("2", 6), " ", ("m", 10)], "x<s>2</s> m"),
        ([("Area", 10), (" ", 8), ("3", 6)], "Area <s>3</s>"),
    ],
)
def test_flag_font_size_keeps_whitespace(runs, expected):
    textline = []
    for run in runs:
        textline += [LTAnno(run)] if isinstance(run, str) else _chars(run)
    assert flag_font_size(textline, "horizontal") == expected


def test_flag_size_keeps_spaces_and_line_breaks(foo_pdf):
    # foo.pdf has no super/subscripts, so flagging must not change any cell
    plain = camelot.read_pdf(foo_pdf)
    flagged = camelot.read_pdf(foo_pdf, flag_size=True)
    assert flagged[0].data == plain[0].data


@pytest.mark.parametrize(
    ("direction", "expected"),
    [
        ("horizontal", [(0, 0, "a"), (0, 1, "bc")]),
        ("vertical", [(0, 0, "a"), (1, 0, "bc")]),
    ],
)
def test_split_textline_keeps_text_past_the_table_edge(direction, expected):
    # "a" is in the first cell, "b" in the last one and "c" outside the table
    if direction == "horizontal":
        table = Table([(0, 10), (10, 20)], [(10, 0)]).set_all_edges()
        boxes = [(4, 4, 6, 6), (14, 4, 16, 6), (21, 4, 23, 6)]
    else:
        table = Table([(0, 10)], [(20, 10), (10, 0)]).set_all_edges()
        boxes = [(4, 14, 6, 16), (4, 4, 6, 6), (4, -3, 6, -1)]

    chars = _chars(("abc", 2))
    for char, box in zip(chars, boxes, strict=True):
        char.x0, char.y0, char.x1, char.y1 = box
    textline = mock.MagicMock(spec=LTTextLine)
    textline.is_empty.return_value = False
    textline.bbox = bbox_from_textlines(chars)
    textline._objs = chars

    assert split_textline(table, textline, direction) == expected


@pytest.mark.parametrize("split_text", [False, True])
@pytest.mark.parametrize(("x0", "x1", "c_idx"), [(-2, -1, 0), (21, 22, 1)])
def test_get_table_index_text_beside_the_table(x0, x1, c_idx, split_text):
    """Text that lies just outside the table goes to the column next to it."""
    table = Table([(0, 10), (10, 20)], [(10, 0)]).set_all_edges()
    chars = _chars(("*", 2))
    textline = mock.MagicMock(spec=LTTextLine)
    for obj in (*chars, textline):
        obj.x0, obj.y0, obj.x1, obj.y1 = x0, 4, x1, 6
    textline.is_empty.return_value = False
    textline.get_text.return_value = "*\n"
    textline.bbox = bbox_from_textlines(chars)
    textline._objs = chars

    with pytest.warns(UserWarning, match="does not lie in column range"):
        indices, error = get_table_index(
            table, textline, "horizontal", split_text=split_text, strip_text="\n"
        )
    assert indices == [(0, c_idx, "*")]
    assert error == 1.0


# --- Coverage for camelot.utils helpers refactored in #718 -------------------


def test_random_string_length_and_alphabet():
    """random_string returns a string of the requested length over the digit + letter alphabet."""
    import string

    from camelot.utils import random_string

    alphabet = string.digits + string.ascii_lowercase + string.ascii_uppercase

    s = random_string(0)
    assert s == ""

    s = random_string(32)
    assert isinstance(s, str)
    assert len(s) == 32
    assert all(ch in alphabet for ch in s)


def test_text_in_bbox_filters_and_discards_overlaps():
    """text_in_bbox keeps boxes whose centre is inside, then drops 80%-contained text-duplicate siblings."""
    from camelot.utils import text_in_bbox

    class _Box:
        """Minimal stand-in for a PDFMiner-style text object."""

        def __init__(self, x0, y0, x1, y1, txt=""):
            self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1
            self._txt = txt

        def get_text(self):
            return self._txt

    # Three non-overlapping boxes, all inside the query bbox: all kept.
    a = _Box(0, 0, 10, 5)
    b = _Box(20, 0, 30, 5)
    c = _Box(40, 0, 50, 5)
    assert set(text_in_bbox((0, 0, 60, 10), [a, b, c])) == {a, b, c}

    # A box whose centre is outside the query bbox is dropped by the filter.
    d_outside = _Box(100, 100, 110, 110)
    assert d_outside not in text_in_bbox((0, 0, 60, 10), [a, d_outside])

    # PDF font-render duplicates (#15): two textlines with identical
    # content placed at nearly the same coordinates — discard the
    # shorter (smaller-bbox) one as a true duplicate.
    big = _Box(0, 0, 100, 5, "SAME LINE")
    dup = _Box(10, 1, 80, 4, "SAME LINE")  # equal content, >80% inside big
    out = text_in_bbox((0, 0, 200, 10), [big, dup])
    assert big in out
    assert dup not in out

    # A single-character textline must NOT be classified as a duplicate
    # of a wider sibling that merely contains the letter (regression for
    # split_text=True lattice cells where 'B', 'C', etc. land next to
    # wider headers/labels).
    single = _Box(45, 1, 50, 4, "B")  # >80% inside a wider sibling below
    label = _Box(0, 0, 100, 5, "Category B")
    out_single = text_in_bbox((0, 0, 200, 10), [label, single])
    assert label in out_single
    assert single in out_single

    # Adjacent-cell text (#288, #625): a wide name overlaps a short
    # number that has nothing to do with it. The numeric textline must
    # survive — the old geometry-only rule dropped it incorrectly.
    name = _Box(0, 0, 100, 5, "Ackermann XXXXXXXXXXXXXXXXXX GmbH")
    number = _Box(70, 1, 95, 4, "11 111111111")  # >80% inside name's bbox
    out2 = text_in_bbox((0, 0, 200, 10), [name, number])
    assert name in out2
    assert number in out2

    # Empty input — empty output, no crash.
    assert text_in_bbox((0, 0, 100, 100), []) == []


@pytest.mark.parametrize("offset", [0, 0.3])
def test_text_in_bbox_keeps_one_copy_of_text_drawn_twice(offset):
    """Text drawn twice to look bold has two copies of the same width."""
    first = TextlineStub(10, 10, 60, 20, "Name")
    second = TextlineStub(10 + offset, 10, 60 + offset, 20, "Name")
    assert text_in_bbox((0, 0, 200, 50), [first, second]) == [second]


def test_text_in_bbox_keeps_repeated_glyphs_without_width():
    """Glyphs without width share a place, but the same one twice is no copy."""
    lines = [TextlineStub(10, 10, 10, 20, "m") for _ in range(2)]
    assert text_in_bbox((0, 0, 200, 50), lines) == lines


@pytest.mark.parametrize("limit", [0, 1500])
@pytest.mark.parametrize("size", [(0, 10), (10, 0)])
def test_text_in_bbox_keeps_degenerate_glyphs_in_other_cells(monkeypatch, limit, size):
    """A wider copy can only hide a zero-area glyph where the boxes meet."""
    monkeypatch.setattr(camelot.utils, "_TEXT_IN_BBOX_NUMPY_MAX", limit)
    width, height = size
    first = TextlineStub(10, 10, 10 + width, 10 + height, "m")
    second = TextlineStub(10, 10, 10 + width, 10 + height, "m")
    adjacent = TextlineStub(40, 10, 60, 20, "m")
    below = TextlineStub(5, 30, 25, 40, "m")
    lines = [first, second, adjacent, below]
    assert text_in_bbox((0, 0, 100, 100), lines) == lines

    wider = TextlineStub(5, 10, 25, 20, "m")
    assert text_in_bbox((0, 0, 100, 100), [first, wider]) == [wider]


def test_text_in_bbox_agrees_with_loop():
    """The NumPy pass and the loop for crowded boxes keep the same text."""
    rng = random.Random(0)  # noqa: S311
    for _ in range(300):
        lines = []
        for _ in range(rng.randint(2, 12)):
            x, y = rng.randint(0, 4), rng.randint(0, 4)
            width, height = rng.randint(1, 6), rng.randint(1, 3)
            lines.append(TextlineStub(x, y, x + width, y + height, rng.choice("ab")))
        assert text_in_bbox((0, 0, 50, 50), lines) == _text_in_bbox_loop(lines)


# --- Coverage for #733: get_table_index NumPy / bisect refactor -------------


def _make_textline(x0, y0, x1, y1, text="x"):
    """Build a TextlineStub — kept as a thin helper for call-site readability."""
    return TextlineStub(x0, y0, x1, y1, text)


def test_get_table_index_lazy_caches():
    """Table search caches are populated on first get_table_index call only."""
    from camelot.core import Table
    from camelot.utils import get_table_index

    rows = [(100.0, 90.0), (90.0, 80.0), (80.0, 70.0)]
    cols = [(0.0, 50.0), (50.0, 100.0)]
    table = Table(cols, rows)
    # caches empty initially
    assert table._rows_np_cache is None
    assert table._cols_np_cache is None
    assert table._neg_y_tops_list is None
    assert table._col_widths_list is None

    # Trigger the lookup
    textline = _make_textline(10.0, 84.0, 40.0, 86.0)
    indices, _err = get_table_index(table, textline, direction="horizontal")
    # exactly one (r, c, text) tuple
    assert len(indices) == 1
    r_idx, c_idx, text = indices[0]
    assert r_idx == 1  # row band (90, 80) contains y_mid=85
    assert c_idx == 0  # x_mid=25 is in column (0, 50)

    # caches now populated
    assert table._rows_np_cache is not None
    assert table._cols_np_cache is not None
    assert table._neg_y_tops_list == [-100.0, -90.0, -80.0]
    assert table._col_widths_list == [50.0, 50.0]
    assert table._rows_disjoint is True  # the disjoint fast-path triggered


def test_get_table_index_column_without_width():
    """A column without width, as text without width makes, has no overlap to divide."""
    from camelot.core import Table
    from camelot.utils import get_table_index

    table = Table([(10.0, 10.0)], [(100.0, 90.0)])
    textline = _make_textline(10.0, 92.0, 10.0, 98.0)
    indices, _err = get_table_index(table, textline, direction="horizontal")
    assert [(r_idx, c_idx) for r_idx, c_idx, _text in indices] == [(0, 0)]


def test_get_table_index_rows_overlap_fallback():
    """Overlapping rows force the linear-scan fallback (still bit-identical)."""
    from camelot.core import Table
    from camelot.utils import get_table_index

    # Deliberately overlap: y_bot of row 0 (85) < y_top of row 1 (90), so the
    # disjoint invariant rows[i].y_bot >= rows[i+1].y_top fails.
    rows = [(100.0, 85.0), (90.0, 75.0)]
    cols = [(0.0, 100.0)]
    table = Table(cols, rows)
    # Build caches and confirm we did NOT mark the rows disjoint
    table._build_search_caches()
    assert table._rows_disjoint is False

    # Textline mid-Y = 87.5 lies in both rows; the original code returns the
    # *first* matching row (index 0). The fallback path must do the same.
    textline = _make_textline(10.0, 86.0, 40.0, 89.0)
    indices, _err = get_table_index(table, textline, direction="horizontal")
    assert len(indices) == 1
    r_idx, c_idx, _text = indices[0]
    assert r_idx == 0
    assert c_idx == 0


def test_get_table_index_text_outside_any_row():
    """Textline whose mid-Y is outside every row band returns (empty, 1.0)."""
    from camelot.core import Table
    from camelot.utils import get_table_index

    rows = [(100.0, 90.0), (90.0, 80.0)]
    cols = [(0.0, 100.0)]
    table = Table(cols, rows)

    # mid-Y = 50 is below every row band
    textline = _make_textline(10.0, 49.0, 40.0, 51.0)
    indices, err = get_table_index(table, textline, direction="horizontal")
    assert indices == []
    assert err == 1.0


def test_bbox_from_str_normalises_corner_order():
    # top-left/bottom-right and the inverted-y form both normalise to
    # (xmin, ymin, xmax, ymax) — no error for a valid, non-degenerate box.
    assert bbox_from_str("49,403,568,217") == (49, 217, 568, 403)
    assert bbox_from_str("49,217,568,403") == (49, 217, 568, 403)


@pytest.mark.parametrize("bad", ["49,217,568,217", "100,100,100,400"])
def test_bbox_from_str_rejects_zero_area(bad):
    # Zero width or height is the usual cause of the cryptic downstream
    # ZeroDivisionError (#63); it must raise a clear, hint-bearing error.
    with pytest.raises(ValueError, match="zero width or height"):
        bbox_from_str(bad)


def test_bbox_from_str_rejects_malformed():
    with pytest.raises(ValueError, match="four"):
        bbox_from_str("1,2,3")
    with pytest.raises(ValueError, match="must be numbers"):
        bbox_from_str("a,b,c,d")


@pytest.mark.parametrize("bad", ["nan,0,1,1", "0,0,100,NaN", "nan,nan,nan,nan"])
def test_bbox_from_str_rejects_nan(bad):
    # float("nan") parses, but a table area with it fails later with
    # "cannot convert float NaN to integer" (lattice, hybrid) or finds nothing
    # (stream, network).
    with pytest.raises(ValueError, match="must be numbers"):
        bbox_from_str(bad)


def test_image_bbox_to_pdf_300_dpi_letter_page():
    pdf_bbox = image_bbox_to_pdf((300, 600, 1800, 1500), (2550, 3300), (612, 792))

    assert pdf_bbox == pytest.approx((72.0, 648.0, 432.0, 432.0))
    assert pdf_bbox[0] < pdf_bbox[2]
    assert pdf_bbox[1] > pdf_bbox[3]


def test_image_bbox_to_pdf_identity_scale_flips_y_axis():
    pdf_bbox = image_bbox_to_pdf((10, 20, 110, 70), (200, 100), (200, 100))

    assert pdf_bbox == pytest.approx((10.0, 80.0, 110.0, 30.0))


def test_image_bbox_to_pdf_string_round_trips_through_bbox_from_str():
    area = image_bbox_to_pdf(
        (300, 600, 1800, 1500), (2550, 3300), (612, 792), as_string=True
    )

    assert isinstance(area, str)
    assert bbox_from_str(area) == pytest.approx((72.0, 432.0, 432.0, 648.0))
    assert camelot.image_bbox_to_pdf((10, 20, 110, 70), (200, 100), (200, 100)) == (
        pytest.approx((10.0, 80.0, 110.0, 30.0))
    )


def test_image_bbox_to_pdf_top_and_bottom_edges():
    top_edge = image_bbox_to_pdf((10, 0, 110, 25), (200, 100), (200, 100))
    bottom_edge = image_bbox_to_pdf((10, 75, 110, 100), (200, 100), (200, 100))

    assert top_edge == pytest.approx((10.0, 100.0, 110.0, 75.0))
    assert bottom_edge == pytest.approx((10.0, 25.0, 110.0, 0.0))


def test_image_bbox_to_pdf_scales_axes_independently():
    pdf_bbox = image_bbox_to_pdf((20, 40, 120, 240), (200, 400), (100, 300))

    assert pdf_bbox == pytest.approx((10.0, 270.0, 60.0, 120.0))


@pytest.mark.parametrize(
    ("bbox", "image_size", "pdf_size", "message"),
    [
        ((10, 20, 10, 70), (200, 100), (200, 100), "non-zero width and height"),
        ((10, 20, 110, 20), (200, 100), (200, 100), "non-zero width and height"),
        ((10, 20, 110, 70), (0, 100), (200, 100), "image_size dimensions"),
        ((10, 20, 110, 70), (200, 100), (0, 100), "pdf_size dimensions"),
    ],
)
def test_image_bbox_to_pdf_rejects_degenerate_input(
    bbox, image_size, pdf_size, message
):
    with pytest.raises(ValueError, match=message):
        image_bbox_to_pdf(bbox, image_size, pdf_size)


def _raw_deflate(data):
    """Deflate with no zlib wrapper, as some servers send it."""
    compressor = zlib.compressobj(wbits=-zlib.MAX_WBITS)
    return compressor.compress(data) + compressor.flush()


@contextlib.contextmanager
def _serve_once(body, extra_headers):
    """Serve `body` as application/pdf on localhost and yield the URL."""

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "application/pdf")
            for key, value in extra_headers.items():
                self.send_header(key, value)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/table.pdf"
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


@pytest.mark.parametrize(
    ("encode", "content_encoding"),
    [
        (lambda data: data, None),
        (lambda data: data, "identity"),
        (gzip.compress, "gzip"),
        (gzip.compress, "x-gzip"),
        (zlib.compress, "deflate"),
        (_raw_deflate, "deflate"),
    ],
)
def test_download_url_decodes_the_content_encoding(testdir, encode, content_encoding):
    """A server may apply any coding download_url asked for in Accept-Encoding."""
    with open(os.path.join(testdir, "foo.pdf"), "rb") as f:
        expected = f.read()
    headers = {} if content_encoding is None else {"Content-Encoding": content_encoding}
    with _serve_once(encode(expected), headers) as url:
        filepath = download_url(url)

    with open(filepath, "rb") as f:
        downloaded = f.read()
    os.remove(filepath)
    assert downloaded == expected
    assert downloaded.startswith(b"%PDF-")


def test_download_url_rejects_a_coding_it_did_not_ask_for(tmp_path, monkeypatch):
    """A server ignoring Accept-Encoding should say so without leaking a temp file."""
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    with _serve_once(b"not really compressed", {"Content-Encoding": "br"}) as url:
        with pytest.raises(NotImplementedError, match="Content-Encoding"):
            download_url(url)
    assert list(tmp_path.iterdir()) == []


def test_scale_image_handles_empty_table_joints():
    """scale_image should handle a table bbox that has no detected joints."""
    from camelot.utils import scale_image

    tables, v_segs, h_segs = scale_image(
        {(10.0, 20.0, 50.0, 80.0): []},
        [(10.0, 20.0, 10.0, 80.0)],
        [(10.0, 20.0, 50.0, 20.0)],
        (0.5, 0.5, 100.0),
    )

    assert tables == {(5.0, 40.0, 25.0, 10.0): {"joints": []}}
    assert v_segs == [(5.0, 40.0, 5.0, 10.0)]
    assert h_segs == [(5.0, 40.0, 25.0, 40.0)]


def test_calculate_assignment_error_caps_unmatched_and_overflowing_text():
    """Assignment error must stay in [0.0, 1.0], including for c_idx == -1 (#44)."""
    table = Table(cols=[(100.0, 200.0), (200.0, 300.0)], rows=[(100.0, 80.0)])

    # Textline completely left of every column gets c_idx == -1 in get_table_index.
    # Previously c_idx == -1 indexed table.cols[-1], yielding error=19.0 and
    # driving table.accuracy negative.
    outside = TextlineStub(10.0, 85.0, 20.0, 95.0, "outside")
    with pytest.warns(UserWarning, match="does not lie in column range"):
        _, err = get_table_index(table, outside, "horizontal")
    assert err == 1.0
    assert calculate_assignment_error(outside, table, 0, -1) == 1.0
    assert calculate_assignment_error(outside, table, -1, 0) == 1.0

    # A zero-width textline placed outside a valid cell still caps at 1.0.
    zero_width_outside = TextlineStub(50.0, 85.0, 50.0, 95.0, "z")
    assert calculate_assignment_error(zero_width_outside, table, 0, 0) == 1.0

    # Textline inside the assigned cell keeps zero error.
    inside = TextlineStub(110.0, 85.0, 150.0, 95.0, "ok")
    assert calculate_assignment_error(inside, table, 0, 0) == 0.0


def test_compute_accuracy_stays_within_0_to_100():
    """compute_accuracy must stay in [0.0, 100.0] even with out-of-range errors (#44)."""
    assert compute_accuracy([[100, [19.0]]]) == 0.0
    assert compute_accuracy([[100, [0.0, 0.0, 0.0, 19.0]]]) == pytest.approx(75.0)
    assert compute_accuracy([[100, [-0.5]]]) == 100.0
    # Guard against floating-point accumulation exceeding 100.0 (e.g. 67*3 cells).
    assert compute_accuracy([[100, [0.0] * 201]]) <= 100.0
    assert compute_accuracy([[100, []]]) == 0
    with pytest.raises(ValueError, match="Sum of weights should be equal to 100"):
        compute_accuracy([[50, [0.0]]])


@pytest.mark.parametrize("flavor", ["lattice", "stream", "hybrid", "network"])
def test_parsed_accuracy_and_confidence_stay_in_range(testdir, flavor):
    """A real parse must respect the bounds compute_accuracy now enforces.

    Every flavor reads this file with no assignment error at all, which is the
    case the float accumulation used to push past the ceiling.
    """
    filename = os.path.join(testdir, "lattice_one_row_next_page.pdf")
    tables = camelot.read_pdf(filename, flavor=flavor, pages="1")

    assert len(tables) > 0
    for table in tables:
        assert 0 <= table.accuracy <= 100
        assert 0.0 <= table.confidence <= 1.0


@pytest.mark.parametrize(
    ("scale", "fontsize", "rotation"),
    [(1, 12, ""), (-1, 12, "upside_down"), (-1, -12, ""), (1, -12, "upside_down")],
)
def test_get_rotation_upside_down(scale, fontsize, rotation):
    """A negative font size turns the text just like a negative matrix."""
    char = SimpleNamespace(
        matrix=(scale, 0, 0, scale, 0, 0),
        graphicstate=SimpleNamespace(fontsize=fontsize),
    )
    assert get_rotation([char], [], []) == rotation


@pytest.mark.parametrize(
    "bbox1, bbox2, expected",
    [
        # bbox2 sticks into bbox1
        ((0, 0, 10, 10), (5, 5, 15, 15), True),
        # bbox2 inside bbox1, and the other way round
        ((0, 0, 10, 10), (2, 2, 8, 8), True),
        ((2, 2, 8, 8), (0, 0, 10, 10), True),
        # same box
        ((0, 0, 10, 10), (0, 0, 10, 10), True),
        # bbox2 is wider but shorter, the boxes form a cross
        ((4, 0, 6, 10), (0, 4, 10, 6), True),
        # apart, or only sharing an edge
        ((0, 0, 10, 10), (20, 0, 30, 10), False),
        ((0, 0, 10, 10), (0, 20, 10, 30), False),
        ((0, 0, 10, 10), (10, 0, 20, 10), False),
    ],
)
def test_bboxes_overlap(bbox1, bbox2, expected):
    assert bboxes_overlap(bbox1, bbox2) is expected
    assert bboxes_overlap(bbox2, bbox1) is expected

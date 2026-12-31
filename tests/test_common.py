import logging
import os
from pathlib import Path

import pandas as pd
import pypdfium2 as pdfium
import pytest
from pandas.testing import assert_frame_equal

import camelot
from camelot.backends.ghostscript_backend import GhostscriptBackend
from camelot.core import Table
from camelot.core import TableList
from camelot.io import PDFHandler

from .conftest import skip_on_windows
from .conftest import skip_pdftopng
from .data import *


def _processing_page_messages(caplog):
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == "camelot"
        and record.levelno == logging.INFO
        and record.getMessage().startswith("Processing page ")
    ]


@skip_on_windows
def test_parsing_report(testdir):
    # #659: parsing_report also now includes a 'confidence' composite in
    # [0, 1] computed from accuracy + whitespace. The other keys are
    # unchanged; this test keeps pinning those values and adds the
    # derived 'confidence' alongside.
    expected = {
        "accuracy": 99.02,
        "whitespace": 12.24,
        "order": 1,
        "page": 1,
        "confidence": round((99.02 / 100.0) * (1.0 - 12.24 / 100.0), 4),
    }

    filename = os.path.join(testdir, "foo.pdf")
    tables = camelot.read_pdf(filename)
    assert tables[0].parsing_report == expected


def test_password(testdir):
    df = pd.DataFrame(data_stream)

    filename = os.path.join(testdir, "health_protected.pdf")
    tables = camelot.read_pdf(filename, password="ownerpass", flavor="stream")
    assert_frame_equal(df, tables[0].df)

    tables = camelot.read_pdf(filename, password="userpass", flavor="stream")
    assert_frame_equal(df, tables[0].df)


def test_repr_pdfium(testdir):
    filename = os.path.join(testdir, "foo.pdf")
    tables = camelot.read_pdf(
        filename,
        flavor="lattice",
        backend="pdfium",
        use_fallback=False,
        engine="raster",
    )
    assert repr(tables) == "<TableList n=1>"
    assert repr(tables[0]) == "<Table shape=(7, 7)>"
    assert repr(tables[0].cells[0][0]) == "<Cell x1=121 y1=218 x2=165 y2=234>"


@skip_pdftopng
def test_repr_poppler(testdir):
    filename = os.path.join(testdir, "foo.pdf")
    tables = camelot.read_pdf(filename, backend="poppler", engine="raster")
    assert repr(tables) == "<TableList n=1>"
    assert repr(tables[0]) == "<Table shape=(7, 7)>"
    assert repr(tables[0].cells[0][0]) == "<Cell x1=120 y1=218 x2=165 y2=234>"


@skip_on_windows
def test_repr_ghostscript(testdir):
    filename = os.path.join(testdir, "foo.pdf")
    tables = camelot.read_pdf(filename, backend="ghostscript", engine="raster")
    assert repr(tables) == "<TableList n=1>"
    assert repr(tables[0]) == "<Table shape=(7, 7)>"
    assert repr(tables[0].cells[0][0]) == "<Cell x1=120 y1=218 x2=165 y2=234>"


@skip_on_windows
def test_repr_ghostscript_custom_backend(testdir):
    filename = os.path.join(testdir, "foo.pdf")
    tables = camelot.read_pdf(filename, backend=GhostscriptBackend(), engine="raster")
    assert repr(tables) == "<TableList n=1>"
    assert repr(tables[0]) == "<Table shape=(7, 7)>"
    assert repr(tables[0].cells[0][0]) == "<Cell x1=120 y1=218 x2=165 y2=234>"


def test_url_pdfium():
    url = "https://camelot-py.readthedocs.io/en/latest/_static/pdf/foo.pdf"
    tables = camelot.read_pdf(
        url, flavor="lattice", backend="pdfium", use_fallback=False, engine="raster"
    )
    assert repr(tables) == "<TableList n=1>"
    assert repr(tables[0]) == "<Table shape=(7, 7)>"
    assert repr(tables[0].cells[0][0]) == "<Cell x1=121 y1=218 x2=165 y2=234>"


@skip_pdftopng
def test_url_poppler():
    url = "https://camelot-py.readthedocs.io/en/latest/_static/pdf/foo.pdf"
    tables = camelot.read_pdf(url, backend="poppler", engine="raster")
    assert repr(tables) == "<TableList n=1>"
    assert repr(tables[0]) == "<Table shape=(7, 7)>"
    assert repr(tables[0].cells[0][0]) == "<Cell x1=120 y1=218 x2=165 y2=234>"


@skip_on_windows
def test_url_ghostscript(testdir):
    url = "https://camelot-py.readthedocs.io/en/latest/_static/pdf/foo.pdf"
    tables = camelot.read_pdf(url, backend="ghostscript", engine="raster")
    assert repr(tables) == "<TableList n=1>"
    assert repr(tables[0]) == "<Table shape=(7, 7)>"
    assert repr(tables[0].cells[0][0]) == "<Cell x1=120 y1=218 x2=165 y2=234>"


@skip_on_windows
def test_url_ghostscript_custom_backend(testdir):
    url = "https://camelot-py.readthedocs.io/en/latest/_static/pdf/foo.pdf"
    tables = camelot.read_pdf(url, backend=GhostscriptBackend(), engine="raster")
    assert repr(tables) == "<TableList n=1>"
    assert repr(tables[0]) == "<Table shape=(7, 7)>"
    assert repr(tables[0].cells[0][0]) == "<Cell x1=120 y1=218 x2=165 y2=234>"


def test_pages_pdfium():
    url = "https://camelot-py.readthedocs.io/en/latest/_static/pdf/foo.pdf"
    tables = camelot.read_pdf(
        url, backend="pdfium", use_fallback=False, engine="raster"
    )
    assert repr(tables) == "<TableList n=1>"
    assert repr(tables[0]) == "<Table shape=(7, 7)>"
    assert repr(tables[0].cells[0][0]) == "<Cell x1=121 y1=218 x2=165 y2=234>"

    tables = camelot.read_pdf(
        url, pages="1-end", backend="pdfium", use_fallback=False, engine="raster"
    )
    assert repr(tables) == "<TableList n=1>"
    assert repr(tables[0]) == "<Table shape=(7, 7)>"
    assert repr(tables[0].cells[0][0]) == "<Cell x1=121 y1=218 x2=165 y2=234>"

    tables = camelot.read_pdf(
        url, pages="all", backend="pdfium", use_fallback=False, engine="raster"
    )
    assert repr(tables) == "<TableList n=1>"
    assert repr(tables[0]) == "<Table shape=(7, 7)>"
    assert repr(tables[0].cells[0][0]) == "<Cell x1=121 y1=218 x2=165 y2=234>"


@skip_pdftopng
def test_pages_poppler():
    url = "https://camelot-py.readthedocs.io/en/latest/_static/pdf/foo.pdf"
    tables = camelot.read_pdf(
        url, backend="poppler", use_fallback=False, engine="raster"
    )
    assert repr(tables) == "<TableList n=1>"
    assert repr(tables[0]) == "<Table shape=(7, 7)>"
    assert repr(tables[0].cells[0][0]) == "<Cell x1=120 y1=218 x2=165 y2=234>"

    tables = camelot.read_pdf(
        url, pages="1-end", backend="poppler", use_fallback=False, engine="raster"
    )
    assert repr(tables) == "<TableList n=1>"
    assert repr(tables[0]) == "<Table shape=(7, 7)>"
    assert repr(tables[0].cells[0][0]) == "<Cell x1=120 y1=218 x2=165 y2=234>"

    tables = camelot.read_pdf(
        url, pages="all", backend="poppler", use_fallback=False, engine="raster"
    )
    assert repr(tables) == "<TableList n=1>"
    assert repr(tables[0]) == "<Table shape=(7, 7)>"
    assert repr(tables[0].cells[0][0]) == "<Cell x1=120 y1=218 x2=165 y2=234>"


@skip_on_windows
def test_pages_ghostscript():
    url = "https://camelot-py.readthedocs.io/en/latest/_static/pdf/foo.pdf"
    tables = camelot.read_pdf(
        url, backend="ghostscript", use_fallback=False, engine="raster"
    )
    assert repr(tables) == "<TableList n=1>"
    assert repr(tables[0]) == "<Table shape=(7, 7)>"
    assert repr(tables[0].cells[0][0]) == "<Cell x1=120 y1=218 x2=165 y2=234>"

    tables = camelot.read_pdf(
        url, pages="1-end", backend="ghostscript", use_fallback=False, engine="raster"
    )
    assert repr(tables) == "<TableList n=1>"
    assert repr(tables[0]) == "<Table shape=(7, 7)>"
    assert repr(tables[0].cells[0][0]) == "<Cell x1=120 y1=218 x2=165 y2=234>"

    tables = camelot.read_pdf(
        url, pages="all", backend="ghostscript", use_fallback=False, engine="raster"
    )
    assert repr(tables) == "<TableList n=1>"
    assert repr(tables[0]) == "<Table shape=(7, 7)>"
    assert repr(tables[0].cells[0][0]) == "<Cell x1=120 y1=218 x2=165 y2=234>"


@skip_on_windows
def test_pages_ghostscript_custom_backend():
    url = "https://camelot-py.readthedocs.io/en/latest/_static/pdf/foo.pdf"
    custom_backend = GhostscriptBackend()
    tables = camelot.read_pdf(
        url, backend=custom_backend, use_fallback=False, engine="raster"
    )
    assert repr(tables) == "<TableList n=1>"
    assert repr(tables[0]) == "<Table shape=(7, 7)>"
    assert repr(tables[0].cells[0][0]) == "<Cell x1=120 y1=218 x2=165 y2=234>"

    tables = camelot.read_pdf(
        url, pages="1-end", backend=custom_backend, use_fallback=False, engine="raster"
    )
    assert repr(tables) == "<TableList n=1>"
    assert repr(tables[0]) == "<Table shape=(7, 7)>"
    assert repr(tables[0].cells[0][0]) == "<Cell x1=120 y1=218 x2=165 y2=234>"

    tables = camelot.read_pdf(
        url, pages="all", backend=custom_backend, use_fallback=False, engine="raster"
    )
    assert repr(tables) == "<TableList n=1>"
    assert repr(tables[0]) == "<Table shape=(7, 7)>"
    assert repr(tables[0].cells[0][0]) == "<Cell x1=120 y1=218 x2=165 y2=234>"


@pytest.mark.parametrize(
    "flavor, filename",
    [
        # drops a near-empty ruled grid next to the tables
        ("lattice", "eu-015.pdf"),
        # drops partial copies of the second table
        ("network", "eu-001.pdf"),
    ],
)
def test_dropped_tables_leave_no_gap_in_order(testdir, tmp_path, flavor, filename):
    dataset = "tabula/icdar2013-dataset/competition-dataset-eu"
    tables = camelot.read_pdf(os.path.join(testdir, dataset, filename), flavor=flavor)
    assert [table.parsing_report["order"] for table in tables] == [1, 2]

    tables.export(str(tmp_path / "out.csv"), f="csv")
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "out-page-1-table-1.csv",
        "out-page-1-table-2.csv",
    ]


def test_read_pdf_logs_processing_progress_per_page(testdir, caplog):
    filename = os.path.join(testdir, "hybrid_multipage.pdf")
    caplog.set_level(logging.INFO, logger="camelot")

    camelot.read_pdf(filename, pages="1-2")

    assert _processing_page_messages(caplog) == [
        "Processing page 1",
        "Processing page 2",
    ]


def test_read_pdf_suppresses_processing_progress(testdir, caplog):
    filename = os.path.join(testdir, "hybrid_multipage.pdf")
    caplog.set_level(logging.INFO, logger="camelot")

    camelot.read_pdf(filename, pages="1-2", suppress_stdout=True)

    assert _processing_page_messages(caplog) == []


def test_read_pdf_logs_processing_progress_for_page_subset(testdir, caplog):
    filename = os.path.join(testdir, "vertical_header.pdf")
    caplog.set_level(logging.INFO, logger="camelot")

    camelot.read_pdf(filename, pages="1,3", flavor="stream")

    assert _processing_page_messages(caplog) == [
        "Processing page 1",
        "Processing page 3",
    ]


def test_read_pdf_logs_processing_progress_for_single_page(testdir, caplog):
    filename = os.path.join(testdir, "foo.pdf")
    caplog.set_level(logging.INFO, logger="camelot")

    camelot.read_pdf(filename)

    assert _processing_page_messages(caplog) == ["Processing page 1"]


def test_table_order():
    def _make_table(page, order):
        t = Table([], [])
        t.page = page
        t.order = order
        return t

    table_list = TableList(
        [_make_table(2, 1), _make_table(1, 1), _make_table(3, 4), _make_table(1, 2)]
    )

    assert [(t.page, t.order) for t in sorted(table_list)] == [
        (1, 1),
        (1, 2),
        (2, 1),
        (3, 4),
    ]
    assert [(t.page, t.order) for t in sorted(table_list, reverse=True)] == [
        (3, 4),
        (2, 1),
        (1, 2),
        (1, 1),
    ]


def test_table_less_than_returns_false_when_not_earlier():
    def _make_table(page, order):
        table = Table([], [])
        table.page = page
        table.order = order
        return table

    earlier = _make_table(1, 1)
    later_page = _make_table(2, 1)
    later_order = _make_table(1, 2)

    assert (earlier < later_page) is True
    assert (earlier < later_order) is True
    assert (later_page < earlier) is False
    assert (later_order < earlier) is False
    assert (earlier < earlier) is False
    assert (later_page > earlier) is True
    assert (earlier > later_page) is False


def test_handler_pages_generator(testdir):
    filename = os.path.join(testdir, "foo.pdf")

    handler = PDFHandler(filename)
    assert handler._get_pages("1") == [1]

    handler = PDFHandler(filename)
    assert handler._get_pages("all") == [1]

    handler = PDFHandler(filename)
    assert handler._get_pages("1-end") == [1]

    handler = PDFHandler(filename)
    assert handler._get_pages("1,2,3,4") == [1, 2, 3, 4]

    handler = PDFHandler(filename)
    assert handler._get_pages("1,2,5-10") == [1, 2, 5, 6, 7, 8, 9, 10]

    handler = PDFHandler(
        os.path.join(testdir, "health_protected.pdf"), password="ownerpass"
    )

    assert handler._get_pages("all") == [1]


@pytest.mark.parametrize(
    "pages",
    [
        pytest.param("0", id="page-zero"),
        pytest.param("0-2", id="range-from-zero"),
        pytest.param("4", id="past-the-end"),
        pytest.param("2-5", id="range-past-the-end"),
    ],
)
def test_expand_pages_spec_rejects_out_of_range_pages(pages):
    with pytest.raises(ValueError, match="out of range"):
        PDFHandler._expand_pages_spec(pages, 3)


@pytest.mark.parametrize(
    "pages",
    [
        pytest.param("3-1", id="reversed-range"),
        pytest.param("1,3-2", id="reversed-range-in-a-list"),
    ],
)
def test_expand_pages_spec_rejects_reversed_ranges(pages):
    with pytest.raises(ValueError, match="ends before it starts"):
        PDFHandler._expand_pages_spec(pages, 3)


def test_expand_pages_spec_rejects_a_range_from_past_the_end():
    # "5-end" of a 3-page PDF is reversed too, but its first page is the error.
    with pytest.raises(ValueError, match="Page 5 is out of range"):
        PDFHandler._expand_pages_spec("5-end", 3)


def test_expand_pages_spec_strips_spaces_around_end():
    assert PDFHandler._expand_pages_spec("2 - end", 3) == [2, 3]


def test_expand_pages_spec_rejects_huge_out_of_range_before_expanding():
    # Expanding before checking bounds would try to allocate a 10**12-item list.
    with pytest.raises(ValueError, match="Page 1000000000000 is out of range"):
        PDFHandler._expand_pages_spec("1-1000000000000", 3)


def test_read_pdf_rejects_a_pdf_without_pages(tmp_path):
    # The default page "1" used to fail inside playa with an IndexError.
    filename = tmp_path / "empty.pdf"
    doc = pdfium.PdfDocument.new()
    doc.save(filename)
    doc.close()
    with pytest.raises(ValueError, match="Page 1 is out of range"):
        camelot.read_pdf(str(filename))


def test_read_pdf_rejects_page_zero(testdir):
    # Page 0 used to become index -1 and return the last page's tables.
    filename = os.path.join(testdir, "foo.pdf")
    with pytest.raises(ValueError, match="Page 0 is out of range"):
        camelot.read_pdf(filename, pages="0")


def test_read_pdf_accepts_a_page_number_as_an_int(testdir):
    # pages=1 used to fail with "'int' object has no attribute 'split'".
    filename = os.path.join(testdir, "foo.pdf")
    from_int = camelot.read_pdf(filename, pages=1)
    from_str = camelot.read_pdf(filename, pages="1")
    assert len(from_int) == len(from_str) > 0
    assert from_int[0].df.equals(from_str[0].df)


def test_handler_pages_accepts_an_int(testdir):
    filename = os.path.join(testdir, "vertical_header.pdf")
    handler = PDFHandler(filename, pages=2)
    assert handler.pages == [2]


def test_handler_with_pathlib(testdir):
    filename = Path(os.path.join(testdir, "foo.pdf"))
    handler = PDFHandler(filename)
    assert handler._get_pages("1") == [1]


def test_table_list_iter():
    def _make_table(page, order):
        t = Table([], [])
        t.page = page
        t.order = order
        return t

    table_list = TableList(
        [_make_table(2, 1), _make_table(1, 1), _make_table(3, 4), _make_table(1, 2)]
    )
    # https://docs.python.org/3.12/library/functions.html#iter
    # https://docs.python.org/3.12/library/stdtypes.html#typeiter
    iterator_a = iter(table_list)
    assert iterator_a is not None
    item_a = next(iterator_a)
    assert item_a is not None

    item_b = table_list.__getitem__(0)
    assert item_b is not None

    iterator_b = table_list.__iter__()
    assert iterator_b is not None
    item_c = next(iterator_b)
    assert item_c is not None


def test_tablelist_accepts_iterable():
    """Accept any Iterable[Table] for TableList — not just Sized (#655)."""
    from unittest.mock import MagicMock

    # Empty generator: bool / len must work without consuming-issues.
    empty = TableList(t for t in [])
    assert len(empty) == 0
    assert bool(empty) is False

    # Non-empty generator: previously raised TypeError on len/bool. Use
    # MagicMock(spec=Table) so the typeguard session is happy with
    # __getitem__'s `-> Table` annotation; plain `object()` would trip
    # `typeguard.TypeCheckError: the return value (object) is not an
    # instance of camelot.core.Table`.
    sentinels = [MagicMock(spec=Table), MagicMock(spec=Table)]
    tl = TableList(iter(sentinels))
    assert len(tl) == 2
    assert bool(tl) is True
    assert tl[0] is sentinels[0]
    assert tl[1] is sentinels[1]


def test_parsing_report_includes_confidence():
    """parsing_report now includes a unified 'confidence' composite in [0, 1] (#659)."""
    import math

    from camelot.core import Table

    t = Table([(0.0, 100.0), (100.0, 200.0)], [(100.0, 90.0), (90.0, 80.0)])
    t.accuracy = 90.0
    t.whitespace = 10.0
    t.order = 1
    t.page = 1

    report = t.parsing_report
    # Schema: legacy keys still there, new key added.
    assert {"page", "order", "accuracy", "whitespace", "confidence"} == set(report)
    assert math.isclose(report["confidence"], 0.81, abs_tol=1e-4)
    assert 0.0 <= report["confidence"] <= 1.0

    # Edge cases.
    t.accuracy, t.whitespace = 100.0, 0.0
    assert math.isclose(t.confidence, 1.0)
    t.accuracy, t.whitespace = 0.0, 50.0
    assert t.confidence == 0.0
    t.accuracy, t.whitespace = 100.0, 100.0
    assert t.confidence == 0.0


@pytest.mark.parametrize("flavor", ["Stream", "Lattice"])
def test_read_pdf_flavor_is_case_insensitive(foo_pdf, flavor):
    """Excalibur rules use capitalized flavor names (#323)."""
    expected = camelot.read_pdf(foo_pdf, flavor=flavor.lower())
    tables = camelot.read_pdf(foo_pdf, flavor=flavor)
    assert tables[0].flavor == flavor.lower()
    assert_frame_equal(tables[0].df, expected[0].df)


def test_auto_flavor_warns_and_extracts(testdir):
    """flavor='auto' picks one of the supported flavors, warns, and parses."""
    import re
    import warnings

    import camelot

    filename = os.path.join(testdir, "foo.pdf")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tables = camelot.read_pdf(filename, flavor="auto")
    # The auto-detection warning must fire with one of the supported flavor
    # names. We deliberately don't pin which one — the heuristic depends on
    # the rendered-image line-detection sensitivity, which varies slightly
    # across cv2/Pillow builds. What matters is that auto returned a real
    # flavor (not 'auto' echoed back), the warning fired, and the parse
    # produced at least one table on foo.pdf.
    auto_warns = [w for w in caught if "auto-detected" in str(w.message)]
    assert auto_warns, f"expected an auto-detection UserWarning, got: {caught!r}"
    msg = str(auto_warns[-1].message)
    # auto now reports its choice(s) per page, e.g.
    # "auto-detected per-page flavors {1: 'lattice'}".
    flavors = set(re.findall(r"'(lattice|stream|network|hybrid)'", msg))
    assert flavors, f"unexpected warning text: {msg!r}"
    assert flavors <= {"lattice", "stream", "network", "hybrid"}
    assert len(tables) >= 1


def test_auto_flavor_rejects_unknown():
    """flavor='unknown' still raises NotImplementedError with the new value listed."""
    import pytest

    import camelot

    with pytest.raises(NotImplementedError, match=r"auto"):
        camelot.read_pdf("nonexistent.pdf", flavor="banana")


def test_overlapping_text_preserves_adjacent_cell(testdir):
    """Adjacent-cell text isn't dropped when a wide neighbour overlaps it (#288, #625).

    issue_288.pdf has rows where a long company name ("Ackermann …
    XXXXXXXXXXXXXXXXXX GmbH") physically extends past its column into
    the neighbouring Vers.-Nummer cell. The old text_in_bbox dedup —
    geometry-only, no content check — discarded the Vers.-Nummer
    textlines as "duplicates" of the longer Name textline. The
    content-aware fix keeps them, because a numeric Vers.-Nummer string
    is not equal to the company name.

    The assertion is on data preservation, not exact column placement:
    stream's column inference can merge cells when wide and narrow
    textlines coexist at the same Y, so the Vers.-Nummer may land in
    the Name cell as a wrapped line. The important user-visible point
    is that the number is no longer silently dropped from the output.
    """
    import re

    filename = os.path.join(testdir, "issue_288.pdf")
    tables = camelot.read_pdf(filename, flavor="stream", suppress_stdout=True)
    df = tables[0].df

    # Vers.-Nummer strings follow the "DD DDDDDDDDD" pattern in this PDF.
    vers_nr_re = re.compile(r"\b\d{2}\s\d{9}\b")
    ackermann_mask = df.apply(
        lambda row: row.astype(str).str.contains("Ackermann", regex=False).any(),
        axis=1,
    )
    ackermann_rows = df[ackermann_mask]
    assert len(ackermann_rows) >= 1, "fixture changed: no Ackermann rows found"

    row_texts = ackermann_rows.astype(str).agg(" ".join, axis=1)
    missing = row_texts[~row_texts.str.contains(vers_nr_re)]
    assert missing.empty, (
        f"rows {list(missing.index)} are missing their Vers.-Nummer — "
        "text_in_bbox content-aware dedup regressed."
    )


@pytest.mark.parametrize("flavor", ["lattice", "stream", "network", "hybrid"])
def test_upside_down_page(testdir, tmp_path, flavor):
    """A page turned by 180 degrees gives the same table as the upright one."""
    pdf = os.path.join(testdir, "background_lines_1.pdf")
    turned = str(tmp_path / "turned.pdf")
    doc = pdfium.PdfDocument(pdf)
    doc[0].set_rotation(180)
    doc.save(turned)
    doc.close()

    expected = camelot.read_pdf(pdf, flavor=flavor, extract_background_colors=True)
    tables = camelot.read_pdf(turned, flavor=flavor, extract_background_colors=True)
    assert len(tables) == len(expected)
    for table, reference in zip(tables, expected, strict=True):
        assert_frame_equal(table.df, reference.df)
        assert_frame_equal(table.background_colors, reference.background_colors)

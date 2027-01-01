import os
from pathlib import Path

import numpy as np
import pandas as pd
import pypdfium2 as pdfium
import pytest
from pandas.testing import assert_frame_equal

import camelot
from camelot.parsers import Lattice

from .data import *


def test_lattice(testdir):
    df = pd.DataFrame(data_lattice)

    filename = os.path.join(
        testdir, "tabula/icdar2013-dataset/competition-dataset-us/us-030.pdf"
    )
    tables = camelot.read_pdf(filename, pages="2")
    assert_frame_equal(df, tables[0].df)


def test_lattice_table_rotated(testdir):
    df = pd.DataFrame(data_lattice_table_rotated)

    filename = os.path.join(testdir, "clockwise_table_1.pdf")
    tables = camelot.read_pdf(filename)
    assert_frame_equal(df, tables[0].df)

    filename = os.path.join(testdir, "anticlockwise_table_1.pdf")
    tables = camelot.read_pdf(filename)
    assert_frame_equal(df, tables[0].df)


def test_lattice_two_tables(testdir):
    df1 = pd.DataFrame(data_lattice_two_tables_1)
    df2 = pd.DataFrame(data_lattice_two_tables_2)

    filename = os.path.join(testdir, "twotables_2.pdf")
    tables = camelot.read_pdf(filename)
    assert len(tables) == 2
    assert df1.equals(tables[0].df)
    assert df2.equals(tables[1].df)


def test_lattice_table_regions(testdir):
    df = pd.DataFrame(data_lattice_table_regions)

    filename = os.path.join(testdir, "table_region.pdf")
    tables = camelot.read_pdf(filename, table_regions=["170,370,560,270"])
    assert_frame_equal(df, tables[0].df)


def test_lattice_table_areas(testdir):
    df = pd.DataFrame(data_lattice_table_areas)

    filename = os.path.join(testdir, "twotables_2.pdf")
    tables = camelot.read_pdf(filename, table_areas=["80,693,535,448"])
    assert_frame_equal(df, tables[0].df)


@pytest.mark.parametrize("engine", ["combined", "raster", "vector"])
@pytest.mark.parametrize(
    ("first", "last", "cols"),
    [
        (0, 5, 7),  # the lines between the columns go on below the area
        (2, 7, 3),  # the lines go on above it and to the right
        (2, 5, 3),
    ],
)
def test_lattice_table_area_of_a_part_of_a_table(foo_pdf, engine, first, last, cols):
    whole = camelot.read_pdf(foo_pdf, engine=engine)[0]
    left, top = whole.cells[first][0].lt
    right, bottom = whole.cells[last - 1][cols - 1].rb
    area = f"{left},{top},{right},{bottom}"
    tables = camelot.read_pdf(foo_pdf, engine=engine, table_areas=[area])
    assert [t.data for t in tables] == [[r[:cols] for r in whole.data[first:last]]]


def test_lattice_process_background(testdir):
    df = pd.DataFrame(data_lattice_process_background)

    filename = os.path.join(testdir, "background_lines_1.pdf")
    tables = camelot.read_pdf(filename, process_background=True)
    assert_frame_equal(df, tables[1].df)


@pytest.mark.parametrize("engine", ["combined", "raster"])
@pytest.mark.parametrize("option", ["table_areas", "table_regions"])
@pytest.mark.parametrize(
    "area",
    [
        "0,1000,612,0",  # above the page
        "-50,792,700,-50",  # to the left, to the right and below
        "0,0,612,792",  # the bottom left corner first
    ],
)
def test_lattice_area_reaches_past_the_page(testdir, engine, option, area):
    filename = os.path.join(testdir, "column_span_2.pdf")
    page, tables = (
        camelot.read_pdf(filename, engine=engine, **{option: [a]})
        for a in ("0,792,612,0", area)
    )
    assert len(tables) == len(page) == 1
    assert_frame_equal(tables[0].df, page[0].df)


def test_lattice_copy_text(testdir):
    df = pd.DataFrame(data_lattice_copy_text)

    filename = os.path.join(testdir, "row_span_1.pdf")
    tables = camelot.read_pdf(filename, line_scale=60, copy_text="v")
    assert_frame_equal(df, tables[0].df)


def test_lattice_shift_text(testdir):
    df_lt = pd.DataFrame(data_lattice_shift_text_left_top)
    df_disable = pd.DataFrame(data_lattice_shift_text_disable)
    df_rb = pd.DataFrame(data_lattice_shift_text_right_bottom)

    filename = os.path.join(testdir, "column_span_2.pdf")
    tables = camelot.read_pdf(filename, line_scale=40)
    assert df_lt.equals(tables[0].df)

    tables = camelot.read_pdf(filename, line_scale=40, shift_text=[""])
    assert df_disable.equals(tables[0].df)

    tables = camelot.read_pdf(filename, line_scale=40, shift_text=["r", "b"])
    assert df_rb.equals(tables[0].df)


def test_lattice_arabic(testdir):
    df = pd.DataFrame(data_arabic)

    filename = os.path.join(testdir, "tabula/arabic.pdf")
    tables = camelot.read_pdf(filename)
    assert_frame_equal(df, tables[0].df)


def test_lattice_split_text(testdir):
    df = pd.DataFrame(data_lattice_split_text)

    filename = os.path.join(testdir, "split_text_lattice.pdf")
    tables = camelot.read_pdf(filename, line_scale=60, split_text=True)

    assert_frame_equal(df, tables[0].df)


def test_lattice_rejects_mostly_empty_grid():
    # #36 precision gate: a near-empty ruled grid is detection noise, not a
    # table, and must be dropped; a normally-filled table is kept.
    from types import SimpleNamespace

    from camelot.parsers.lattice import _GRID_WHITESPACE_REJECT
    from camelot.parsers.lattice import Lattice

    parser = Lattice()
    assert parser._reject_table(SimpleNamespace(whitespace=_GRID_WHITESPACE_REJECT + 1))
    assert not parser._reject_table(SimpleNamespace(whitespace=40.0))


def test_lattice_keeps_filled_one_row_grid():
    # #689: a 1-row continuation is not page-border noise. The 90%
    # whitespace gate (#36) must not drop it — stack_contiguous cannot
    # stitch a row that was never emitted.
    from types import SimpleNamespace

    from camelot.parsers.lattice import Lattice

    parser = Lattice()
    one_row = SimpleNamespace(whitespace=90.0, shape=(1, 10))
    assert not parser._reject_table(one_row)


def test_lattice_keeps_last_row_alone_on_next_page(testdir):
    # #689: last table row sitting alone on the next page must be
    # detected as a 1-row grid, not dropped. stack_contiguous cannot
    # recover a page that emitted zero tables.
    filename = os.path.join(testdir, "lattice_one_row_next_page.pdf")
    tables = camelot.read_pdf(filename, flavor="lattice", pages="all")
    df = pd.concat([t.df for t in tables], ignore_index=True)
    assert "2026-02" in df.astype(str).to_string()
    page2 = [t for t in tables if t.page == 2]
    assert len(page2) == 1
    assert page2[0].shape[0] == 1


def test_network_keeps_sparse_tables():
    # The gate is lattice-only — text-based parsers must not inherit it.
    from types import SimpleNamespace

    from camelot.parsers import Network

    assert not Network()._reject_table(SimpleNamespace(whitespace=99.0))


def test_lattice_engine_default_is_combined():
    # #763 / item-2: 'combined' is the default lattice engine.
    from camelot.parsers import Lattice

    assert Lattice().engine == "combined"


def test_lattice_engine_auto_rejected():
    # engine='auto' was dropped in the flavor x engine cleanup.
    import pytest

    from camelot.parsers import Lattice

    with pytest.raises(ValueError, match="engine must be"):
        Lattice(engine="auto")


def test_engine_rejected_for_non_lattice_flavor(testdir):
    # engine is lattice-only; passing it to a text-based flavor errors.
    import pytest

    import camelot

    filename = os.path.join(testdir, "foo.pdf")
    with pytest.raises(ValueError, match="engine"):
        camelot.read_pdf(filename, flavor="network", engine="combined")


def test_combined_respects_table_regions(testdir):
    # Regression: combined's vector lines must be clipped to table_regions,
    # so it never expands the table beyond the region vs raster.
    import camelot

    filename = os.path.join(testdir, "table_region.pdf")
    region = ["170,370,560,270"]
    r = camelot.read_pdf(
        filename, table_regions=region, engine="raster", suppress_stdout=True
    )
    c = camelot.read_pdf(
        filename, table_regions=region, engine="combined", suppress_stdout=True
    )
    assert c[0].shape == r[0].shape


def test_combined_clips_lines_to_regions(foo_pdf):
    whole = camelot.read_pdf(foo_pdf)[0].data
    tables = camelot.read_pdf(foo_pdf, table_regions=["120,235,258,148"])
    assert [t.data for t in tables] == [[row[:3] for row in whole[:5]]]


def test_combined_clips_lines_across_separate_regions(foo_pdf):
    whole = camelot.read_pdf(foo_pdf)[0].data
    tables = camelot.read_pdf(
        foo_pdf, table_regions=["120,235,492,194", "120,149,492,117"]
    )
    assert [t.data for t in tables] == [whole[:2], whole[-2:]]


def test_lattice_narrow_column_gap(testdir):
    """Text hugging a shared ruling stays in its own column (#341)."""
    df = pd.DataFrame([["Symbol A1", "Drain current"], ["Symbol B2", "Gate voltage"]])

    filename = os.path.join(testdir, "narrow_column_gap.pdf")
    tables = camelot.read_pdf(filename)
    assert_frame_equal(df, tables[0].df)


@pytest.mark.parametrize("split_text", [False, True])
def test_lattice_narrow_column_gap_merged_cell(testdir, split_text):
    """Text split at a ruling is kept when it ends inside a merged cell."""
    df = pd.DataFrame(
        [["Symbol A1", "Drain current", ""], ["Symbol B2", "Gate voltage", "Unit"]]
    )

    filename = os.path.join(testdir, "narrow_column_gap_merged_cell.pdf")
    tables = camelot.read_pdf(filename, split_text=split_text)
    assert_frame_equal(df, tables[0].df)


@pytest.mark.parametrize("engine", ["combined", "raster"])
def test_lattice_cropped_page(foo_pdf, tmp_path, engine):
    """The lines of a page with a CropBox line up with its text."""
    cropped = str(tmp_path / "cropped.pdf")
    doc = pdfium.PdfDocument(foo_pdf)
    doc[0].set_cropbox(100, 100, 520, 300)
    doc.save(cropped)
    doc.close()

    expected = camelot.read_pdf(foo_pdf, engine=engine)
    tables = camelot.read_pdf(cropped, engine=engine)
    assert len(tables) == 1
    assert_frame_equal(tables[0].df, expected[0].df)


@pytest.mark.parametrize("flavor", ["lattice", "stream"])
def test_cropped_page_background_colors(testdir, tmp_path, flavor):
    pdf = os.path.join(testdir, "background_lines_1.pdf")
    cropped = str(tmp_path / "cropped.pdf")
    doc = pdfium.PdfDocument(pdf)
    width, height = doc[0].get_size()
    doc[0].set_cropbox(20, 30, width - 40, height - 10)
    doc.save(cropped)
    doc.close()

    expected = camelot.read_pdf(pdf, flavor=flavor, extract_background_colors=True)
    tables = camelot.read_pdf(cropped, flavor=flavor, extract_background_colors=True)
    assert len(tables) == len(expected)
    for table, reference in zip(tables, expected, strict=True):
        assert_frame_equal(table.background_colors, reference.background_colors)


def _read_cropped(filename, tmp_path, box):
    """Read a page that has been cut to `box`, with its lines going on past it."""
    cropped = str(tmp_path / "cropped.pdf")
    doc = pdfium.PdfDocument(filename)
    doc[0].set_mediabox(*box)
    doc[0].set_cropbox(*box)
    doc.save(cropped)
    doc.close()
    return camelot.read_pdf(cropped)


@pytest.mark.parametrize(
    ("name", "box", "rows"),
    [
        # The first row is empty: the edge of the page cuts it
        ("background_lines_1.pdf", (0, 0, 594, 423), range(1, 5)),
        ("electoral_roll.pdf", (0, 0, 595, 420), range(15)),
        # The last row is cut by the edge of the page
        ("assam.pdf", (0, 421, 595, 842), range(5)),
    ],
)
def test_lattice_table_goes_on_past_the_page(testdir, tmp_path, name, box, rows):
    """The part of a table that is on the page reads as in the whole table."""
    filename = os.path.join(testdir, name)
    whole = [row for table in camelot.read_pdf(filename) for row in table.data]
    data = _read_cropped(filename, tmp_path, box)[0].data
    assert [i for i, row in enumerate(data) if row in whole] == list(rows)


def test_lattice_line_off_the_page_does_not_split_a_cell(testdir, tmp_path):
    """Lines below the page are not mirrored into the merged cells on it."""
    filename = os.path.join(testdir, "background_lines_2.pdf")
    whole = camelot.read_pdf(filename)[0].data
    data = _read_cropped(filename, tmp_path, (0, 554, 612, 792))[0].data
    assert any("SIZE \nGROUP\n(HA)" in row for row in whole)
    assert any("SIZE \nGROUP\n(HA)" in row for row in data)


def test_vector_lines_are_cut_at_the_edges_of_the_image():
    """Only the part of a line that lies on the page is used."""
    mask = np.zeros((100, 100), dtype=np.uint8)
    lines = {
        (10, 20, 10, 80): (10, 80, 10, 20),  # on the page
        (10, 0, 90, 0): (10, 100, 90, 100),  # on the bottom edge
        (10, 100, 90, 100): (10, 0, 90, 0),  # on the top edge
        (10, -50, 10, 150): (10, 100, 10, 0),  # past both edges
        (10, 102, 90, 102): (10, 0, 90, 0),  # just past the edge
        (10, -2, 90, -2): (10, 100, 90, 100),
        (10, 103, 90, 103): None,  # off the page
        (10, -3, 90, -3): None,
        (10, 150, 90, 150): None,
        (10, -50, 90, -50): None,
        (10, 120, 10, 150): None,
        (10, -50, 10, -20): None,
        (10, 100, 10, 150): None,  # only touches the page
        (10, -50, 10, 0): None,
    }
    for line, expected in lines.items():
        segments = Lattice._stamp_vector_lines([line], mask, (1, 1, 100))
        assert segments == ([expected] if expected else []), line


def test_lattice_accepts_pathlike(foo_pdf):
    """A pathlib.Path reaches the image backend without a type error."""
    tables = camelot.read_pdf(Path(foo_pdf), flavor="lattice")
    assert tables.n >= 1

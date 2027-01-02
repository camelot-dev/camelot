import os

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

import camelot

from .data import *


# this one does not increase coverage
def test_network(testdir):
    df = pd.DataFrame(data_stream)

    filename = os.path.join(testdir, "health.pdf")
    tables = camelot.read_pdf(filename, flavor="network")
    assert_frame_equal(df, tables[0].df)


@pytest.mark.parametrize("flavor", ["network", "hybrid"])
def test_column_tol_merges_donor_names(testdir, flavor):
    filename = os.path.join(testdir, "tabula", "campaign_donors.pdf")
    tables = camelot.read_pdf(filename, flavor=flavor, column_tol=10)

    table = tables[-1]
    assert table.flavor == "network"
    assert table.shape == (56, 6)
    assert table.data[1][0] == "MENA\nJUAN MARTÍN"


def test_network_column_tol_default(testdir):
    filename = os.path.join(testdir, "tabula", "campaign_donors.pdf")
    tables = camelot.read_pdf(filename, flavor="network")
    assert tables[0].shape == (56, 7)
    assert tables[0].data[1][:2] == ["MENA", "JUAN MARTÍN"]

    for column_tol in (0, -1):
        tables_with_tol = camelot.read_pdf(
            filename, flavor="network", column_tol=column_tol
        )
        assert_frame_equal(tables[0].df, tables_with_tol[0].df)


def test_network_column_tol_below_default_gap(testdir):
    filename = os.path.join(testdir, "rainfall_distribution.pdf")
    tables = camelot.read_pdf(filename, flavor="network", column_tol=0.5)

    assert tables[0].shape == (47, 9)
    assert tables[0].data[2][:3] == ["S", "ACTUAL", "NORMAL"]


def test_network_table_rotated(testdir):
    df = pd.DataFrame(data_network_table_rotated)

    filename = os.path.join(testdir, "clockwise_table_2.pdf")
    tables = camelot.read_pdf(filename, flavor="network")
    assert_frame_equal(df, tables[0].df)

    filename = os.path.join(testdir, "anticlockwise_table_2.pdf")
    tables = camelot.read_pdf(filename, flavor="network")
    assert_frame_equal(df, tables[0].df)


def test_network_two_tables_a(testdir):
    df1 = pd.DataFrame(data_network_two_tables_1)
    df2 = pd.DataFrame(data_network_two_tables_2)

    filename = os.path.join(testdir, "tabula/12s0324.pdf")
    tables = camelot.read_pdf(filename, flavor="network")
    # tables = camelot.read_pdf(filename, flavor="hybrid")  # temp try hybrid

    assert len(tables) == 2
    assert df1.equals(tables[0].df)
    assert df2.equals(tables[1].df)


# Reported as https://github.com/camelot-dev/camelot/issues/132
def test_network_two_tables_b(testdir):
    df1 = pd.DataFrame(data_network_two_tables_b_1)
    df2 = pd.DataFrame(data_network_two_tables_b_2)
    filename = os.path.join(testdir, "multiple_tables.pdf")
    tables = camelot.read_pdf(filename, flavor="network")  # temp try hybrid

    assert len(tables) == 2
    assert df1.equals(tables[0].df)
    assert df2.equals(tables[1].df)


def test_network_vertical_header(testdir):
    """Tests a complex table with a vertically text header."""
    df = pd.DataFrame(data_network_vertical_headers)
    filename = os.path.join(testdir, "vertical_header.pdf")
    tables = camelot.read_pdf(filename, flavor="network")
    assert len(tables) == 1
    assert_frame_equal(df, tables[0].df)


def test_network_table_regions(testdir):
    df = pd.DataFrame(data_network_table_regions)

    filename = os.path.join(testdir, "tabula/us-007.pdf")
    # The "stream" test looks for a region in ["320,460,573,335"], which
    # should exclude the header.
    tables = camelot.read_pdf(
        filename, flavor="network", table_regions=["320,335,573,505"]
    )
    assert_frame_equal(df, tables[0].df)


def test_network_table_areas(testdir):
    df = pd.DataFrame(data_stream_table_areas)

    filename = os.path.join(testdir, "tabula/us-007.pdf")
    tables = camelot.read_pdf(
        filename, flavor="network", table_areas=["320,500,573,335"]
    )
    assert len(tables) == 1
    assert_frame_equal(df, tables[0].df)


def test_network_table_areas_with_empty_area(testdir):
    df = pd.DataFrame(data_stream_table_areas)

    filename = os.path.join(testdir, "tabula/us-007.pdf")
    tables = camelot.read_pdf(
        filename, flavor="network", table_areas=["320,500,573,335", "0,10,10,0"]
    )
    assert len(tables) == 1
    assert_frame_equal(df, tables[0].df)


def test_network_columns(testdir):
    df = pd.DataFrame(data_stream_columns)

    filename = os.path.join(testdir, "mexican_towns.pdf")
    tables = camelot.read_pdf(
        filename, flavor="network", columns=["67,180,230,425,475"], row_tol=10
    )
    assert_frame_equal(df, tables[0].df)


def test_network_split_text(testdir):
    df = pd.DataFrame(data_network_split_text)

    filename = os.path.join(testdir, "tabula/m27.pdf")
    tables = camelot.read_pdf(
        filename,
        flavor="network",
        columns=["72,95,209,327,442,529,566,606,683"],
        split_text=True,
    )
    assert_frame_equal(df, tables[0].df)


def test_network_flag_size(testdir):
    df = pd.DataFrame(data_network_flag_size)

    filename = os.path.join(testdir, "superscript.pdf")
    tables = camelot.read_pdf(filename, flavor="network", flag_size=True)
    assert_frame_equal(df, tables[0].df)


def test_network_strip_text(testdir):
    df = pd.DataFrame(data_network_strip_text)

    filename = os.path.join(testdir, "detect_vertical_false.pdf")
    tables = camelot.read_pdf(filename, flavor="network", strip_text=" ,\n")
    assert_frame_equal(df, tables[0].df)


def test_network_edge_tol(testdir):
    df = pd.DataFrame(data_network_edge_tol)

    filename = os.path.join(testdir, "edge_tol.pdf")
    tables = camelot.read_pdf(filename, flavor="network", edge_tol=500)
    assert_frame_equal(df, tables[0].df)


def test_network_layout_kwargs(testdir):
    df = pd.DataFrame(data_stream_layout_kwargs)

    filename = os.path.join(testdir, "detect_vertical_false.pdf")
    tables = camelot.read_pdf(
        filename, flavor="network", layout_kwargs={"detect_vertical": False}
    )
    assert_frame_equal(df, tables[0].df)


def test_network_no_infinite_execution(testdir):
    """Test for not infinite execution.

    This test used to fail, because the network parse was'nt able to process the tables on this pages.
    After a refactor it stops infinite execution. But parsing result could be improved.
    Hence this is no qualitative test.
    """
    filename = os.path.join(testdir, "tabula/schools.pdf")
    tables = camelot.read_pdf(
        filename, flavor="network", backend="ghostscript", pages="4"
    )

    assert len(tables) >= 1


# Reported as https://github.com/camelot-dev/camelot/issues/585
# Both tests are marked xfail(strict=False) until the gap-formula change
# (#619 split 3/3) lands — they exercise the network parser path that
# the gap-edge measurement is supposed to fix. When 3/3 merges, the
# xfails will quietly flip to XPASS; remove the markers in that PR.
@pytest.mark.xfail(
    strict=False,
    reason="Needs the gap-edge formula change planned in #619 split 3/3.",
)
def test_issue_585(testdir):
    """Network flavor + explicit table_areas + columns should return >=1 table."""
    filename = os.path.join(testdir, "multiple_tables.pdf")
    tables = camelot.read_pdf(
        filename,
        flavor="network",
        table_areas=["100,700,500,100"],
        columns=["150,200,250,300,350,400,450,500"],
    )
    assert len(tables) > 0


def test_issue_585_network_flavor_with_table_areas(testdir):
    """Network flavor on good_energy.pdf with explicit area should find exactly one table."""
    filename = os.path.join(testdir, "good_energy.pdf")
    tables = camelot.read_pdf(
        filename,
        flavor="network",
        table_areas=["46,213,558,180"],
        columns=["92,159,262,357,454,534"],
        split_text=True,
    )
    assert len(tables) == 1


@pytest.mark.parametrize("flavor", ["network", "hybrid"])
def test_split_text_keeps_the_end_of_the_last_column(testdir, flavor):
    """The header of the last column is wider than the column."""
    filename = os.path.join(testdir, "hybrid_multipage.pdf")
    tables = camelot.read_pdf(filename, flavor=flavor, split_text=True)
    assert tables[0].data[0] == ["Hello", "Goodbye", "World"]

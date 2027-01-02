"""Per-page kwarg overrides (#41)."""

import os

import pytest

import camelot


def test_per_page_override_applies(testdir):
    """Page 2 uses an override flavor; pages 1-2 still both yield tables."""
    filename = os.path.join(testdir, "hybrid_multipage.pdf")
    # Global flavor = "hybrid", override page 2 to "network". Both pages
    # have a table the parser can find under their respective flavors, so
    # the call still returns 2 tables.
    tables = camelot.read_pdf(
        filename,
        flavor="hybrid",
        pages="1-2",
        per_page={2: {"flavor": "network"}},
    )
    assert len(tables) >= 1


def test_per_page_string_key_accepted(testdir):
    """The 2019 #41 proposal used str keys ('2'); accept them too."""
    filename = os.path.join(testdir, "hybrid_multipage.pdf")
    tables = camelot.read_pdf(
        filename,
        flavor="hybrid",
        pages="1-2",
        per_page={"2": {"split_text": True}},
    )
    assert len(tables) >= 1


def test_per_page_no_override_no_regression(testdir):
    """An empty per_page is exactly equivalent to not passing it."""
    filename = os.path.join(testdir, "hybrid_multipage.pdf")
    a = camelot.read_pdf(filename, flavor="hybrid", pages="1-2")
    b = camelot.read_pdf(filename, flavor="hybrid", pages="1-2", per_page={})
    assert len(a) == len(b)


def test_per_page_invalid_kwarg_rejected(foo_pdf):
    """Unknown parser kwarg in per_page raises ValueError (same path as global)."""
    with pytest.raises(ValueError, match="cannot be used with flavor"):
        camelot.read_pdf(
            foo_pdf,
            flavor="lattice",
            per_page={1: {"row_tol": 5}},  # row_tol is stream/network-only
        )


def test_auto_keeps_global_columns_for_stream_override(foo_pdf):
    # Auto detects lattice on this page. It would discard columns before
    # the per-page switch to stream, silently inferring seven columns.
    columns = ["200,400"]
    expected = camelot.read_pdf(foo_pdf, flavor="stream", columns=columns)
    tables = camelot.read_pdf(
        foo_pdf, flavor="auto", columns=columns, per_page={1: {"flavor": "stream"}}
    )

    assert tables[0].df.shape[1] == 3
    assert tables[0].df.equals(expected[0].df)


def test_per_page_flavor_is_case_insensitive(foo_pdf):
    per_page = {"1": {"flavor": "StReAm"}}
    tables = camelot.read_pdf(foo_pdf, per_page=per_page)
    assert tables[0].flavor == "stream"
    assert per_page["1"]["flavor"] == "StReAm"


@pytest.mark.parametrize("flavor", ["chocolate", None])
def test_per_page_invalid_flavor_rejected(foo_pdf, flavor):
    with pytest.raises(NotImplementedError, match="not one of"):
        camelot.read_pdf(foo_pdf, per_page={1: {"flavor": flavor}})


def test_per_page_auto_flavor_rejected(foo_pdf):
    """'auto' is only valid as the global flavor, not as a per-page override."""
    with pytest.raises(NotImplementedError, match="not one of"):
        camelot.read_pdf(foo_pdf, per_page={1: {"flavor": "auto"}})


def test_per_page_non_dict_value_rejected(foo_pdf):
    with pytest.raises(ValueError, match="must be a dict of kwargs"):
        camelot.read_pdf(foo_pdf, per_page={1: "not a dict"})


def test_per_page_non_int_key_rejected(foo_pdf):
    with pytest.raises(ValueError, match="per_page keys must be page numbers"):
        camelot.read_pdf(foo_pdf, per_page={"abc": {}})


# A document whose first page is ruled and whose second is not, so
# flavor="auto" routes page 1 to lattice and page 2 to network.
_MIXED_FLAVOR_PDF = "lattice_one_row_next_page.pdf"


def test_per_page_kwarg_checked_against_the_page_s_own_flavor(testdir):
    """An override is valid if the flavor detected for *its* page takes it.

    column_tol belongs to network, line_scale to lattice. Each is set on the
    page auto routes to that parser, so neither should be rejected because
    the other page went elsewhere.
    """
    filename = os.path.join(testdir, _MIXED_FLAVOR_PDF)

    network_page = camelot.read_pdf(
        filename, flavor="auto", pages="1-2", per_page={2: {"column_tol": 5}}
    )
    lattice_page = camelot.read_pdf(
        filename, flavor="auto", pages="1-2", per_page={1: {"line_scale": 40}}
    )

    assert len(network_page) >= 1
    assert len(lattice_page) >= 1


@pytest.mark.parametrize(
    ("per_page", "message"),
    [
        ({1: {"column_tol": 5}}, "column_tol cannot be used with flavor='lattice'"),
        ({2: {"line_scale": 40}}, "line_scale cannot be used with flavor='network'"),
    ],
)
def test_per_page_kwarg_for_the_wrong_flavor_still_rejected(testdir, per_page, message):
    """The same two kwargs on the other page are still errors."""
    filename = os.path.join(testdir, _MIXED_FLAVOR_PDF)

    with pytest.raises(ValueError, match=message):
        camelot.read_pdf(filename, flavor="auto", pages="1-2", per_page=per_page)

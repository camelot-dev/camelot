"""Rendered cell backgrounds (#391)."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from PIL import Image

import camelot
from camelot.backends.pdfium_backend import PdfiumBackend
from camelot.core import Table
from camelot.core import TableList
from camelot.parsers import MachineLearning


def test_stream_does_not_render_by_default(foo_pdf):
    with patch.object(PdfiumBackend, "to_array") as render:
        table = camelot.read_pdf(foo_pdf, flavor="stream")[0]
    render.assert_not_called()
    assert table.background_colors is None


@pytest.mark.parametrize("flavor", ["lattice", "hybrid"])
def test_render_once_per_page_and_match_filtered_grid(testdir, flavor):
    pdf = Path(testdir, "background_lines_1.pdf").read_bytes()
    with patch.object(
        PdfiumBackend, "to_array", autospec=True, side_effect=PdfiumBackend.to_array
    ) as render:
        tables = camelot.read_pdf(
            pdf,
            flavor=flavor,
            engine="raster",
            process_background=True,
            extract_background_colors=True,
        )
    render.assert_called_once()
    assert len(tables) >= 2
    for table in tables:
        assert table.background_colors.index.equals(table.df.index)
        assert table.background_colors.columns.equals(table.df.columns)
    # A red header, even where white text covers the cell centre.
    assert set(tables[1].background_colors.iloc[0]) == {"#cc2229"}


def test_encrypted_stream_backgrounds(testdir):
    tables = camelot.read_pdf(
        Path(testdir, "health_protected.pdf"),
        flavor="stream",
        password="userpass",
        extract_background_colors=True,
    )
    colors = tables[0].background_colors
    assert colors.shape == tables[0].df.shape
    assert colors.nunique().max() > 1


def test_auto_reuses_network_probe(foo_pdf):
    # Have the probe keep its rendered image, but route this page to Network.
    with (
        patch("camelot.io._AUTO_FLAVOR_LINE_THRESHOLD", 10000),
        patch.object(PdfiumBackend, "to_array") as render,
        pytest.warns(UserWarning, match="network"),
    ):
        tables = camelot.read_pdf(
            foo_pdf, flavor="auto", extract_background_colors=True
        )
    render.assert_not_called()
    assert tables[0].background_colors.shape == tables[0].df.shape


def test_cropped_page_backgrounds():
    # BGR image of a 100 x 40 point crop at (20, 10), sampled at 2 px/pt.
    image = np.zeros((80, 200, 3), dtype=np.uint8)
    image[:40, :100] = (0, 0, 255)
    image[40:, :100] = (255, 0, 0)
    image[:40, 100:] = (0, 255, 0)
    image[40:, 100:] = 255
    image[12:24, 35:60] = 0  # foreground mark over the centre
    table = Table([(0, 10), (20, 70), (70, 150)], [(50, 30), (30, 10)])
    table.df = pd.DataFrame(table.data)
    table._set_background_colors(image, (20, 10, 120, 50))
    assert table.background_colors.values.tolist() == [
        [None, "#ff0000", "#00ff00"],
        [None, "#0000ff", "#ffffff"],
    ]


def test_ml_uses_the_image_that_defined_its_grid(foo_pdf):
    def extract(parser):
        parser._image_rgb = Image.new("RGB", (100, 100), "#214365")
        table = Table([(0, 100)], [(100, 0)])
        table.df = pd.DataFrame(table.data)
        table.flavor = parser.id
        return [table]

    with (
        patch.object(MachineLearning, "extract_tables", extract),
        patch.object(PdfiumBackend, "to_array") as render,
    ):
        table = camelot.read_pdf(foo_pdf, flavor="ml", extract_background_colors=True)[
            0
        ]
    render.assert_not_called()
    assert table.background_colors.iloc[0, 0] == "#214365"


@pytest.mark.parametrize("drop", [True, False])
def test_stack_backgrounds(drop):
    tables = []
    for page, color in enumerate(["#123456", "#654321"], 1):
        t = Table([(0, 20)], [(40, 20), (20, 0)])
        t.page, t.order = page, 1
        t.df = pd.DataFrame([["Header"], ["Row"]])
        t.background_colors = pd.DataFrame([["#ffffff"], [color]])
        tables.append(t)
    result = TableList(tables).stack_contiguous(
        match="first_row", keep_first_header=not drop
    )[0]
    expected = ["#ffffff", "#123456", "#ffffff", "#654321"]
    if drop:
        del expected[2]
    assert result.background_colors[0].tolist() == expected
    assert len(tables[0].background_colors) == 2

    tables[0].background_colors = None
    mixed = TableList(tables).stack_contiguous()[0].background_colors
    assert mixed.iloc[:2].isna().all().all()
    assert mixed.iloc[-1, 0] == "#654321"

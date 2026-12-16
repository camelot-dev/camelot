"""Torch-free tests for the ML (Table Transformer) backend — flavor='ml'.

These cover the pieces that do not need the optional ML dependencies:
the pure box->grid post-processing, the image->PDF coordinate mapping, the
spanning-cell edge application, parser registration, and the friendly error
raised when torch/transformers are missing. Live model inference is validated
separately once the [ml] extra is installed.
"""

import copy
import importlib.util
from dataclasses import dataclass

import pytest

from camelot.core import Table
from camelot.parsers.ml import DetectedObject
from camelot.parsers.ml import MachineLearning
from camelot.parsers.ml import _OCRWord
from camelot.parsers.ml import apply_spans
from camelot.parsers.ml import grid_to_pdf_cols_rows
from camelot.parsers.ml import objects_to_grid

_HAS_TORCH = importlib.util.find_spec("torch") is not None


def _col(x0, x1, y0=0.0, y1=100.0, score=0.99):
    return DetectedObject("table column", score, (x0, y0, x1, y1))


def _row(y0, y1, x0=0.0, x1=100.0, score=0.99):
    return DetectedObject("table row", score, (x0, y0, x1, y1))


def _span(x0, y0, x1, y1, score=0.99):
    return DetectedObject("table spanning cell", score, (x0, y0, x1, y1))


# --------------------------------------------------------------------------- #
# objects_to_grid
# --------------------------------------------------------------------------- #
def test_objects_to_grid_clean_2x2():
    objects = [_col(0, 50), _col(50, 100), _row(0, 50), _row(50, 100)]
    grid = objects_to_grid(objects)
    assert grid.col_bounds == [(0.0, 50.0), (50.0, 100.0)]
    assert grid.row_bounds == [(0.0, 50.0), (50.0, 100.0)]
    assert grid.spans == []


def test_objects_to_grid_gap_split_at_midpoint():
    # Columns separated by a gap -> the separator lands in the gap centre.
    objects = [_col(0, 40), _col(60, 100), _row(0, 50), _row(50, 100)]
    grid = objects_to_grid(objects)
    assert grid.col_bounds == [(0.0, 50.0), (50.0, 100.0)]


def test_objects_to_grid_spanning_cell():
    objects = [
        _col(0, 30),
        _col(30, 60),
        _col(60, 90),
        _row(0, 40),
        _row(40, 80),
        _span(0, 0, 60, 40),  # row 0 spans columns 0 and 1
    ]
    grid = objects_to_grid(objects)
    assert len(grid.col_bounds) == 3
    assert len(grid.row_bounds) == 2
    assert grid.spans == [(0, 0, 0, 1)]


def test_objects_to_grid_score_threshold_drops_low_confidence():
    objects = [
        _col(0, 50),
        _col(50, 100, score=0.10),  # below threshold -> ignored
        _row(0, 100),
    ]
    grid = objects_to_grid(objects, score_thresh=0.5)
    assert len(grid.col_bounds) == 1


def test_objects_to_grid_merges_duplicate_bands():
    # Two near-identical detections of the same column collapse to one.
    objects = [_col(0, 50), _col(2, 52), _col(50, 100), _row(0, 100)]
    grid = objects_to_grid(objects, merge_tol=6.0)
    assert len(grid.col_bounds) == 2


def test_objects_to_grid_empty_without_rows_or_cols():
    assert objects_to_grid([]).col_bounds == []
    assert objects_to_grid([_col(0, 50)]).row_bounds == []  # cols but no rows
    assert objects_to_grid([_row(0, 50)]).col_bounds == []  # rows but no cols


# --------------------------------------------------------------------------- #
# grid_to_pdf_cols_rows
# --------------------------------------------------------------------------- #
def test_grid_to_pdf_cols_rows_flips_y_and_orders():
    grid = objects_to_grid([_col(0, 50), _col(50, 100), _row(0, 40), _row(40, 80)])
    # pdf_scalers = (sx, sy, image_height)
    cols, rows = grid_to_pdf_cols_rows(grid, (0.5, 0.5, 80))
    # x just scales; columns stay increasing.
    assert cols == [(0.0, 25.0), (25.0, 50.0)]
    # y flips (image top-left -> pdf bottom-left): rows decreasing by y_top.
    assert rows == [(40.0, 20.0), (20.0, 0.0)]
    assert rows[0][0] > rows[1][0]  # top row sits higher in PDF space


# --------------------------------------------------------------------------- #
# table_areas -> image regions
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("area", ["100,700,300,500", "100,500,300,700"])
def test_table_areas_map_to_image_top_left_and_bottom_right(area):
    """A table area maps to (left, top, right, bottom) in image pixels, the box a crop needs."""
    parser = MachineLearning(table_areas=[area])
    parser._image_scalers = (2.0, 2.0, 800.0)  # 2 px per point, 800 pt page
    assert parser._detect_table_regions() == [(200, 200, 600, 600)]


# --------------------------------------------------------------------------- #
# apply_spans
# --------------------------------------------------------------------------- #
def test_apply_spans_opens_interior_edges():
    table = Table([(0, 1), (1, 2), (2, 3)], [(1, 0)]).set_all_edges()
    apply_spans(table, [(0, 0, 0, 1)])  # merge the first two cells of row 0
    assert table.cells[0][0].hspan  # right edge opened
    assert table.cells[0][1].hspan  # left edge opened
    assert not table.cells[0][2].hspan  # untouched cell stays bounded


# --------------------------------------------------------------------------- #
# registration + wiring
# --------------------------------------------------------------------------- #
def test_ml_flavor_registered():
    from camelot.handlers import PARSERS
    from camelot.utils import flavor_to_kwargs
    from camelot.utils import validate_input

    assert PARSERS["ml"] is MachineLearning
    assert "ml" in flavor_to_kwargs
    # Common + ML-specific kwargs validate; an unrelated one is rejected.
    validate_input({"split_text": True, "device": "cpu"}, flavor="ml")
    with pytest.raises(ValueError, match="cannot be used with flavor='ml'"):
        validate_input({"line_scale": 40}, flavor="ml")


def test_ml_constructs_without_torch():
    parser = MachineLearning(device="cpu", structure_threshold=0.7)
    assert parser.id == "machine_learning"
    assert parser.structure_threshold == 0.7
    assert parser.shift_text == ["l", "t"]


@pytest.mark.skipif(_HAS_TORCH, reason="torch installed; the import guard is moot")
def test_ml_without_deps_raises_helpful_error():
    parser = MachineLearning()
    with pytest.raises(ImportError, match=r"camelot-py\[ml\]"):
        parser._load_models()


@pytest.mark.skipif(_HAS_TORCH, reason="torch installed; would fetch real models")
def test_ml_read_pdf_surfaces_install_hint(foo_pdf):
    """End-to-end dispatch wiring: read_pdf -> handler -> ML parser -> hint."""
    import camelot

    with pytest.raises(ImportError, match=r"camelot-py\[ml\]"):
        camelot.read_pdf(foo_pdf, flavor="ml")


# --------------------------------------------------------------------------- #
# processor size normalisation (torch-free)
# --------------------------------------------------------------------------- #
@dataclass
class _SizeDict:
    """Stand-in for transformers' ``SizeDict`` (>= 5.24): unset edges are None."""

    height: int | None = None
    width: int | None = None
    longest_edge: int | None = None
    shortest_edge: int | None = None


class _Processor:
    def __init__(self, size):
        self.size = size


def test_normalize_processor_size_longest_edge_only_dict():
    proc = _Processor({"longest_edge": 800})
    MachineLearning._normalize_processor_size(proc)
    assert proc.size == {"shortest_edge": 800, "longest_edge": 800}


def test_normalize_processor_size_longest_edge_only_sizedict():
    proc = _Processor(_SizeDict(longest_edge=800))
    MachineLearning._normalize_processor_size(proc)
    assert proc.size == _SizeDict(shortest_edge=800, longest_edge=800)


@pytest.mark.parametrize(
    "size",
    [
        {"shortest_edge": 800, "longest_edge": 1333},
        {"height": 800, "width": 800},
        _SizeDict(shortest_edge=800, longest_edge=1333),
        _SizeDict(height=800, width=800),
        None,
    ],
)
def test_normalize_processor_size_leaves_valid_configs(size):
    expected = copy.deepcopy(size)
    proc = _Processor(size)
    MachineLearning._normalize_processor_size(proc)
    assert proc.size == expected


def test_normalize_processor_size_real_sizedict():
    """The same fix on transformers' own SizeDict, when transformers has one."""
    utils = pytest.importorskip("transformers.image_processing_utils")
    size_dict = getattr(utils, "SizeDict", None)
    if size_dict is None:
        pytest.skip("this transformers keeps size as a plain dict")
    proc = _Processor(size_dict(longest_edge=800))
    MachineLearning._normalize_processor_size(proc)
    assert proc.size.shortest_edge == 800
    assert proc.size.longest_edge == 800


# --------------------------------------------------------------------------- #
# OCR text-source plumbing (torch-free; engine not required)
# --------------------------------------------------------------------------- #
def test_ocrword_exposes_textline_interface():
    w = _OCRWord("hi", 1.0, 2.0, 3.0, 4.0)
    assert (w.x0, w.y0, w.x1, w.y1) == (1.0, 2.0, 3.0, 4.0)
    assert w.get_text() == "hi"


def test_ml_use_ocr_modes():
    # ocr=True -> always; ocr=False -> never (regardless of text layer).
    always = MachineLearning(ocr=True)
    always.horizontal_text = []
    assert always._use_ocr() is True
    never = MachineLearning(ocr=False)
    never.horizontal_text = []
    assert never._use_ocr() is False
    # ocr='auto' -> only when the page has no born-digital text layer.
    auto = MachineLearning(ocr="auto")
    auto.horizontal_text = []
    assert auto._use_ocr() is True
    auto.horizontal_text = ["a textline"]
    assert auto._use_ocr() is False


def test_ml_document_has_no_text_defers_to_ocr():
    # With OCR available a text-less page is processed, not skipped.
    ocr_on = MachineLearning(ocr=True)
    ocr_on.horizontal_text, ocr_on.images, ocr_on.page = [], [], 1
    assert ocr_on._document_has_no_text() is False
    # Without OCR, a text-less page still short-circuits (base behaviour).
    ocr_off = MachineLearning(ocr=False)
    ocr_off.horizontal_text, ocr_off.images, ocr_off.page = [], [], 1
    assert ocr_off._document_has_no_text() is True


@pytest.mark.skipif(
    importlib.util.find_spec("rapidocr_onnxruntime") is not None,
    reason="rapidocr installed; the import guard is moot",
)
def test_ml_ocr_requires_engine_when_missing():
    """If rapidocr isn't installed, asking for OCR gives the [ocr] hint."""
    parser = MachineLearning(ocr=True)
    with pytest.raises(ImportError, match=r"camelot-py\[ocr\]"):
        parser._get_ocr_engine()

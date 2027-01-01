"""Torch-free tests for the ML (Table Transformer) backend — flavor='ml'.

These cover the pieces that do not need the optional ML dependencies:
the pure box->grid post-processing, the image->PDF coordinate mapping, the
spanning-cell edge application, parser registration, and the friendly error
raised when torch/transformers are missing. Live model inference is validated
separately once the [ml] extra is installed.
"""

import builtins
import copy
import importlib.util
import os
import sys
import types
from dataclasses import dataclass

import pypdfium2 as pdfium
import pytest
from pandas.testing import assert_frame_equal
from PIL import Image

import camelot
import camelot.parsers.ml as ml
from camelot.core import Table
from camelot.parsers.ml import DetectedObject
from camelot.parsers.ml import MachineLearning
from camelot.parsers.ml import _OCRWord
from camelot.parsers.ml import apply_spans
from camelot.parsers.ml import grid_to_pdf_cols_rows
from camelot.parsers.ml import lynxtsr_to_grid
from camelot.parsers.ml import objects_to_grid
from camelot.utils import scale_pdf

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


def test_table_area_above_the_page_is_not_mirrored():
    parser = MachineLearning(table_areas=["100,900,300,500"])
    parser._image_scalers = (2.0, 2.0, 800.0)
    assert parser._detect_table_regions() == [(200, -200, 600, 600)]


# --------------------------------------------------------------------------- #
# page image
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "name", ["foo.pdf", "clockwise_table_1.pdf", "anticlockwise_table_1.pdf"]
)
@pytest.mark.parametrize("turn", [0, 180])
def test_page_image_has_the_rotation_of_the_text(
    testdir, tmp_path, monkeypatch, name, turn
):
    """The text of a rotated page lies on dark pixels of the image the model gets."""
    pdf = str(tmp_path / "turned.pdf")
    doc = pdfium.PdfDocument(os.path.join(testdir, name))
    doc[0].set_rotation(turn)
    doc.save(pdf)
    doc.close()
    dark = []

    def extract(parser):
        parser._render()
        for line in parser.horizontal_text:
            if not line.get_text().strip():
                continue
            box = scale_pdf((line.x0, line.y1, line.x1, line.y0), parser._image_scalers)
            dark.append(parser._image_rgb.convert("L").crop(box).getextrema()[0] < 128)
        return []

    monkeypatch.setattr(MachineLearning, "extract_tables", extract)
    camelot.read_pdf(pdf, flavor="ml")
    assert dark
    assert all(dark)


def test_page_image_has_the_requested_resolution(foo_pdf, monkeypatch):
    scalers = []

    def extract(parser):
        parser._render()
        scalers.append(parser._image_scalers[0])  # pixels per point
        return []

    monkeypatch.setattr(MachineLearning, "extract_tables", extract)
    camelot.read_pdf(foo_pdf, flavor="ml", resolution=144)
    assert scalers == [pytest.approx(2, abs=0.01)]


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


def test_ocr_words_on_one_line_keep_their_order():
    parser = MachineLearning(ocr=True)
    words = [
        _OCRWord("Total ", 10.0, 50.0, 30.0, 60.0),
        _OCRWord("12.50", 40.0, 50.5, 60.0, 60.5),
    ]
    parser.t_bbox = {"horizontal": words, "vertical": []}
    table = Table([(0, 100)], [(100, 0)])
    parser.compute_parse_errors(table)
    assert table.data == [["Total 12.50"]]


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


def test_ml_ocr_options_are_page_local(monkeypatch):
    """A scanned page must not disable glyph handling on the next text page."""
    parser = MachineLearning(ocr="auto", split_text=True, flag_size=True)
    monkeypatch.setattr(parser, "_load_models", lambda: None)
    monkeypatch.setattr(parser, "_render", lambda: None)
    options = []

    def detect():
        options.append((parser.split_text, parser.flag_size))
        return []

    monkeypatch.setattr(parser, "_detect_table_regions", detect)
    parser.horizontal_text = []
    with pytest.warns(UserWarning, match="ignoring them for this page"):
        parser.extract_tables()
    parser.horizontal_text = [object()]
    parser.extract_tables()
    assert options == [(False, False), (True, True)]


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


# --------------------------------------------------------------------------- #
# LynxTSR structure model (torch-free; a stand-in lynxtsr module)
# --------------------------------------------------------------------------- #
@dataclass
class _Cell:
    row: int
    col: int
    row_span: int = 1
    col_span: int = 1


def test_lynxtsr_to_grid_bounds_and_spans():
    cells = [
        _Cell(0, 0, col_span=2),
        _Cell(0, 2),
        _Cell(1, 0, row_span=2),
        _Cell(1, 1),
        _Cell(1, 2),
        _Cell(2, 1),
        _Cell(2, 2),
    ]
    grid = lynxtsr_to_grid([0, 10, 20, 30], [0, 5, 15, 30], cells)
    assert grid.col_bounds == [(0.0, 5.0), (5.0, 15.0), (15.0, 30.0)]
    assert grid.row_bounds == [(0.0, 10.0), (10.0, 20.0), (20.0, 30.0)]
    # Inclusive (r0, c0, r1, c1), only for cells covering more than one place.
    assert grid.spans == [(0, 0, 0, 1), (1, 0, 2, 0)]


def test_lynxtsr_to_grid_adds_the_crop_offset():
    grid = lynxtsr_to_grid([0, 10], [0, 5], [_Cell(0, 0)], offset=(100, 50))
    assert grid.col_bounds == [(100.0, 105.0)]
    assert grid.row_bounds == [(50.0, 60.0)]
    assert grid.spans == []


def test_lynxtsr_to_grid_empty_without_rows_or_cols():
    assert lynxtsr_to_grid([0], [0, 5], []).col_bounds == []
    assert lynxtsr_to_grid([0, 10], [], []).row_bounds == []


class _FakeTableReader:
    """Stands in for ``lynxtsr.TableReader``: records its device and inputs."""

    def __init__(self, device="auto"):
        self.device = device
        self.sizes = []

    def read(self, image):
        self.sizes.append(image.size)
        return types.SimpleNamespace(
            row_edges=[0.0, 40.0, 80.0],
            col_edges=[0.0, 60.0, 120.0],
            cells=[_Cell(0, 0, col_span=2), _Cell(1, 0), _Cell(1, 1)],
        )


@pytest.fixture
def fake_lynxtsr(monkeypatch):
    """A stand-in ``lynxtsr`` module, and an empty reader cache."""
    module = types.ModuleType("lynxtsr")
    module.TableReader = _FakeTableReader
    monkeypatch.setitem(sys.modules, "lynxtsr", module)
    monkeypatch.setattr(ml, "_LYNXTSR_READERS", {})
    return module


def test_ml_lynxtsr_with_table_areas_needs_no_torch(fake_lynxtsr, monkeypatch):
    real_import = builtins.__import__

    def no_torch(name, *args, **kwargs):
        if name.split(".")[0] in ("torch", "transformers"):
            raise ImportError(f"{name} must not be imported")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_torch)
    parser = MachineLearning(structure_model="lynxtsr", table_areas=["0,100,100,0"])
    models = parser._load_models()
    assert models.torch is None
    assert models.det_model is None
    assert models.str_model is None
    assert isinstance(parser._load_lynxtsr(), _FakeTableReader)


@pytest.mark.parametrize(
    ("device", "expected"), [("cpu", "cpu"), ("cuda", "auto"), ("cuda:0", "auto")]
)
def test_ml_lynxtsr_device(fake_lynxtsr, device, expected):
    parser = MachineLearning(structure_model="lynxtsr", device=device)
    assert parser._load_lynxtsr().device == expected


def test_ml_lynxtsr_reader_is_reused(fake_lynxtsr):
    first = MachineLearning(structure_model="lynxtsr")._load_lynxtsr()
    second = MachineLearning(structure_model="lynxtsr")._load_lynxtsr()
    assert first is second


def test_ml_lynxtsr_missing_raises_helpful_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "lynxtsr", None)  # importing it now fails
    monkeypatch.setattr(ml, "_LYNXTSR_READERS", {})
    parser = MachineLearning(structure_model="lynxtsr", table_areas=["0,100,100,0"])
    with pytest.raises(ImportError, match=r"camelot-py\[lynxtsr\]"):
        parser._load_models()


def test_ml_lynxtsr_reads_the_padded_crop(fake_lynxtsr):
    """LynxTSR reads the same padded crop as TATR; edges map back to the page."""
    parser = MachineLearning(structure_model="lynxtsr", crop_padding=10)
    parser._image_rgb = Image.new("RGB", (200, 100), "white")
    grid = parser._read_structure_lynxtsr((50, 20, 150, 80))
    # The crop is (40, 10)-(160, 90): 120 x 80 pixels.
    assert parser._load_lynxtsr().sizes == [(120, 80)]
    assert grid.col_bounds == [(40.0, 100.0), (100.0, 160.0)]
    assert grid.row_bounds == [(10.0, 50.0), (50.0, 90.0)]
    assert grid.spans == [(0, 0, 0, 1)]


@pytest.mark.skipif(
    importlib.util.find_spec("lynxtsr") is None,
    reason="needs the [lynxtsr] extra (downloads LynxTSR's weights)",
)
def test_ml_lynxtsr_reads_foo_pdf_like_lattice(foo_pdf):
    """End to end: LynxTSR reads foo.pdf's ruled table cell for cell as Lattice."""
    import camelot

    area = "120.24,234.41,492.0,116.84"  # foo.pdf's table, as Lattice finds it
    lattice = camelot.read_pdf(foo_pdf, flavor="lattice", table_areas=[area])
    lynxtsr = camelot.read_pdf(
        foo_pdf, flavor="ml", structure_model="lynxtsr", table_areas=[area]
    )
    assert_frame_equal(lynxtsr[0].df, lattice[0].df)

from unittest.mock import Mock
from unittest.mock import create_autospec
from unittest.mock import patch

import pytest

import camelot
import camelot.backends.pdfium_backend as pdfium_backend
from camelot.backends import ImageConversionBackend
from camelot.backends.poppler_backend import PopplerBackend
from tests.doubles import GhostscriptBackendError
from tests.doubles import GhostscriptBackendNoError
from tests.doubles import PdfiumBackendError
from tests.doubles import PopplerBackendError


@pytest.fixture
def patch_backends(monkeypatch):
    monkeypatch.setattr(
        "camelot.backends.image_conversion.BACKENDS",
        {
            "poppler": PopplerBackendError,
            "ghostscript": GhostscriptBackendNoError,
            "pdfdium": PdfiumBackendError,
        },
        raising=True,
    )


def test_poppler_backend_error_when_no_use_fallback(patch_backends):
    backend = ImageConversionBackend(backend="poppler", use_fallback=False)

    message = r"Image conversion failed with image conversion backend.+Poppler"
    with pytest.raises(ValueError, match=message):
        backend.convert("foo", "bar")


def test_ghostscript_backend_when_use_fallback(patch_backends):
    backend = ImageConversionBackend(backend="ghostscript")
    backend.convert("foo", "bar")


def test_last_fallback_error_when_all_backends_fail(monkeypatch):
    """Report the last backend error after all conversion fallbacks fail."""
    backends = {
        "pdfium": PdfiumBackendError,
        "ghostscript": GhostscriptBackendError,
        "poppler": PopplerBackendError,
    }

    monkeypatch.setattr(
        "camelot.backends.image_conversion.BACKENDS", backends, raising=True
    )
    backend = ImageConversionBackend(backend="pdfium")

    message = "Image conversion failed with image conversion backend 'poppler'\n error: Image conversion failed"
    with pytest.raises(ValueError, match=message):
        backend.convert("foo", "bar")


@pytest.mark.xfail
def test_invalid_backend():
    ImageConversionBackend(backend="invalid_backend")


def test_conversion_tries_next_fallback_after_failure(monkeypatch):
    successful_backend = Mock()
    monkeypatch.setattr(
        "camelot.backends.image_conversion.BACKENDS",
        {
            "pdfium": PdfiumBackendError,
            "ghostscript": GhostscriptBackendError,
            "poppler": lambda: successful_backend,
        },
    )

    ImageConversionBackend(backend="pdfium").convert("foo", "bar", page=3)

    successful_backend.convert.assert_called_once_with("foo", "bar", page=3)


def test_fallback_backend_gets_the_resolution(monkeypatch):
    poppler = create_autospec(PopplerBackend, instance=True)
    monkeypatch.setattr(
        "camelot.backends.image_conversion.BACKENDS",
        {"pdfium": PdfiumBackendError, "poppler": lambda: poppler},
    )

    ImageConversionBackend(backend="pdfium").convert("foo", "bar", resolution=150)

    poppler.convert.assert_called_once_with("foo", "bar", page=1, resolution=150)


@pytest.mark.parametrize("flavor", ["lattice", "hybrid", "auto"])
def test_read_pdf_renders_at_the_resolution(foo_pdf, flavor):
    with patch.object(
        pdfium_backend, "_render_page", wraps=pdfium_backend._render_page
    ) as render:
        tables = camelot.read_pdf(foo_pdf, flavor=flavor, resolution=150)

    # The first render of flavor="auto" is the one that detects the flavor
    assert render.call_args.args[1] == 150
    assert len(tables) == 1


def test_custom_backend_failure_is_not_swallowed():
    backend = ImageConversionBackend(backend=PdfiumBackendError())

    with pytest.raises(ValueError, match="Image conversion failed"):
        backend.convert("foo", "bar")


def test_poppler_backend_passes_a_list_of_arguments(monkeypatch):
    """On Linux and macOS, a single string would be the name of the program."""
    check_output = Mock()
    monkeypatch.setattr("shutil.which", lambda name, path=None: name)
    monkeypatch.setattr("subprocess.check_output", check_output)

    PopplerBackend().convert("my file.pdf", "page.png", page=3)

    command = "pdftocairo -png -singlefile -r 300 -f 3 -l 3".split()
    assert check_output.call_args.args == ([*command, "my file.pdf", "page"],)

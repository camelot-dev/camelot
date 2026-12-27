"""Regression tests for the flavor='auto' detection probe (_detect_flavor)."""

from unittest.mock import patch

import pytest

import camelot
from camelot.io import _detect_flavor


def test_detect_flavor_returns_lattice_for_ruled_pdf(foo_pdf):
    # foo.pdf is a ruled (lattice) table. The probe must classify it as
    # 'lattice'. Regression: _detect_flavor passed a non-existent
    # `resolution=` kwarg to backend.convert(), which raised TypeError that
    # the bare except swallowed, so 'auto' silently fell back to 'network'
    # for *every* PDF.
    assert _detect_flavor(foo_pdf) == "lattice"


def test_auto_flavor_extracts_ruled_table(foo_pdf):
    # End-to-end: flavor='auto' on a ruled PDF should pick lattice and
    # extract the table (not mis-route to network).
    tables = camelot.read_pdf(foo_pdf, flavor="auto")
    assert len(tables) == 1
    assert tables[0].shape[0] >= 2 and tables[0].shape[1] >= 2


def test_auto_routes_lattice_pages_through_combined_engine(foo_pdf, monkeypatch):
    # (#763) auto must parse ruled pages with lattice + engine='combined',
    # the strongest detector.
    import camelot.handlers as handlers_mod

    seen = {}
    original = handlers_mod.PDFHandler.parse

    def spy(self, *args, **kwargs):
        if kwargs.get("flavor") == "lattice":
            seen["engine"] = kwargs.get("engine")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(handlers_mod.PDFHandler, "parse", spy)
    camelot.read_pdf(foo_pdf, flavor="auto")
    assert seen.get("engine") == "combined"


def test_auto_reuses_render_with_per_page_settings(foo_pdf):
    import camelot.backends.pdfium_backend as pdfium

    # Both the PNG probe and the in-memory parser render pass through here.
    with patch.object(pdfium, "_render_page", wraps=pdfium._render_page) as render:
        tables = camelot.read_pdf(
            foo_pdf, flavor="auto", per_page={1: {"line_scale": 40}}
        )
    assert len(tables) == 1
    render.assert_called_once()


@pytest.mark.parametrize("override", [False, True])
def test_auto_respects_custom_lattice_backend(foo_pdf, override):
    from camelot.backends.pdfium_backend import PdfiumBackend

    backend = PdfiumBackend()
    kwargs = {"backend": backend}
    if override:
        kwargs = {"per_page": {1: kwargs}}
    with patch.object(backend, "to_array", wraps=backend.to_array) as render:
        tables = camelot.read_pdf(foo_pdf, flavor="auto", **kwargs)
    assert len(tables) == 1
    render.assert_called_once()


def test_auto_does_not_reuse_fallback_when_disabled(foo_pdf, monkeypatch):
    from camelot.backends.image_conversion import ImageConversionError
    from camelot.backends.pdfium_backend import PdfiumBackend
    from tests.doubles import PdfiumBackendError

    # Detection can succeed via fallback, but extraction must respect the flag.
    monkeypatch.setattr(
        "camelot.backends.image_conversion.BACKENDS",
        {"pdfium": PdfiumBackendError, "ghostscript": PdfiumBackend},
    )
    with pytest.raises(ImageConversionError):
        camelot.read_pdf(foo_pdf, flavor="auto", use_fallback=False)


def test_auto_render_cache_avoids_double_render(foo_pdf, monkeypatch):
    # The page rendered for the auto probe is reused by the lattice parse,
    # so a ruled page is rasterised exactly once, not twice.
    import camelot.backends.image_conversion as ic

    rendered_pages = []
    original = ic.ImageConversionBackend.convert

    def spy(self, pdf_path, png_path, page=1):
        rendered_pages.append(page)
        return original(self, pdf_path, png_path, page=page)

    monkeypatch.setattr(ic.ImageConversionBackend, "convert", spy)
    camelot.read_pdf(foo_pdf, flavor="auto")  # foo.pdf: 1 ruled page
    assert rendered_pages.count(1) == 1


def test_detect_flavor_uses_the_password(testdir):
    # health_protected.pdf is health.pdf with owner/user passwords. The probe
    # has to rasterise the page to count ruled lines, so without the password
    # the render failed and every page of an encrypted document was classified
    # 'network', whatever it looked like.
    import os

    plain = os.path.join(testdir, "health.pdf")
    protected = os.path.join(testdir, "health_protected.pdf")

    assert _detect_flavor(plain) == "lattice"
    for password in ("ownerpass", "userpass"):
        assert _detect_flavor(protected, password=password) == "lattice"


def test_encrypted_pdf_rasterises_like_its_plaintext_twin(testdir):
    # The password did not reach the image conversion backend, so 'lattice'
    # raised ImageConversionError on an encrypted document even when the
    # correct password was given, and 'auto' silently parsed it as 'network'.
    import os

    plain = os.path.join(testdir, "health.pdf")
    protected = os.path.join(testdir, "health_protected.pdf")

    for flavor in ("lattice", "auto"):
        expected = camelot.read_pdf(plain, flavor=flavor)[0].df
        for password in ("ownerpass", "userpass"):
            tables = camelot.read_pdf(protected, flavor=flavor, password=password)
            assert len(tables) == 1
            assert tables[0].df.equals(expected)

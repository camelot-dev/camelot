"""Classes and functions for the ImageConversionBackend backends."""

import inspect
import os
from typing import Any

from .base import ConversionBackend
from .ghostscript_backend import GhostscriptBackend
from .pdfium_backend import PdfiumBackend
from .poppler_backend import PopplerBackend

BACKENDS: dict[str, type[ConversionBackend]] = {
    "pdfium": PdfiumBackend,
    "ghostscript": GhostscriptBackend,
    "poppler": PopplerBackend,
}


def _supports(func, name: str) -> bool:
    """Whether *func* declares a parameter called *name*.

    Only pdfium can open an encrypted document; the ghostscript and poppler
    commands take no password, so they are called as before and the fallback
    chain reports their failure. A custom backend may take neither a password
    nor a resolution.
    """
    try:
        return name in inspect.signature(func).parameters
    except (TypeError, ValueError):  # pragma: no cover - builtins/C callables
        return False


class ImageConversionError(ValueError):  # noqa D101
    pass


class ImageConversionBackend:
    """Classes the ImageConversionBackend backend."""

    def __init__(self, backend: Any = "pdfium", use_fallback: bool = True) -> None:
        """Initialize the conversion backend .

        Parameters
        ----------
        backend : Any, optional
            Backend for image conversion, by default "pdfium"
        use_fallback : bool, optional
            Fallback to another backend if unavailable, by default True

        Raises
        ------
        ValueError
            Raise an error if the backend is not supported.
        """
        self.backend: ConversionBackend = self.get_backend(backend)
        self.use_fallback: bool = use_fallback
        self.fallbacks: list[str] = list(
            filter(lambda x: isinstance(backend, str) and x != backend, BACKENDS.keys())
        )

    def get_backend(self, backend):
        """Retrieve the specified backend for processing.

        This method checks if the provided backend is a string representing
        a known backend or an object implementing a 'convert' method. It
        returns an instance of the backend if valid.

        Parameters
        ----------
        backend : str or object
            The backend to retrieve. This can be:
                - A string ('poppler' or 'ghostscript') corresponding to a pre-defined backend.
                - An object that must implement a 'convert' method.

        Returns
        -------
        object
            An instance of the specified backend.

        Raises
        ------
        NotImplementedError
            If the backend is a string that is not recognized or if it is an
            object that does not implement the 'convert' method.

        Examples
        --------
        >> backend_instance = get_backend('poppler')
        >> backend_instance = get_backend(my_custom_backend)

        Notes
        -----
        The valid backends are defined in the BACKENDS dictionary. The
        method verifies the backend type and raises exceptions for
        unsupported backends.
        """

        def implements_convert():
            methods = [
                method for method in dir(backend) if method.startswith("__") is False
            ]
            return "convert" in methods

        if isinstance(backend, str):
            if backend not in BACKENDS.keys():
                raise NotImplementedError(
                    f"Unknown backend {backend!r} specified. Please use 'pdfium', 'poppler' or 'ghostscript'."
                )

            return BACKENDS[backend]()
        else:
            if not implements_convert():
                raise NotImplementedError(
                    f"{backend!r} must implement a 'convert' method"
                )

            return backend

    def convert(
        self,
        pdf_path: str | os.PathLike[str],
        png_path: str,
        page: int = 1,
        password: str | None = None,
        resolution: int | None = None,
    ) -> None:
        """Convert PDF to png_path.

        Parameters
        ----------
        pdf_path : str or os.PathLike
            Path where to read the pdf file.
        png_path : str
            Path where to save png file.
        page: int, optional
            Single page to convert.
        password: str, optional
            Password of an encrypted document.
        resolution: int, optional
            Resolution of the image in dots per inch, by default the one of
            the backend.

        Raises
        ------
        type
            [description]
        type
            [description]
        """
        pdf_path = os.fspath(pdf_path)
        try:
            self.backend.convert(
                pdf_path,
                png_path,
                page=page,
                **self._optional_kwargs(self.backend.convert, password, resolution),
            )
        except Exception as error:
            failed_backend: object = self.backend
            last_error = error
            if self.use_fallback:
                for fallback in self.fallbacks:
                    try:
                        converter = BACKENDS[fallback]()
                        converter.convert(
                            pdf_path,
                            png_path,
                            page=page,
                            **self._optional_kwargs(
                                converter.convert, password, resolution
                            ),
                        )
                    except Exception as fallback_error:
                        failed_backend = fallback
                        last_error = fallback_error
                    else:
                        return
            msg = f"Image conversion failed with image conversion backend {failed_backend!r}\n error: {last_error}"
            raise ImageConversionError(msg) from last_error

    @staticmethod
    def _optional_kwargs(
        func, password: str | None, resolution: int | None
    ) -> dict[str, Any]:
        """Return the password and resolution that are set and *func* takes."""
        kwargs: dict[str, Any] = {}
        if password and _supports(func, "password"):
            kwargs["password"] = password
        if resolution is not None and _supports(func, "resolution"):
            kwargs["resolution"] = resolution
        return kwargs

    def to_array(
        self,
        pdf_path: str | os.PathLike[str],
        page: int = 1,
        password: str | None = None,
        resolution: int | None = None,
    ):
        """Render a page to an in-memory BGR ndarray, skipping the PNG file.

        Uses the backend's native in-memory render (``to_array``) when it
        has one — pdfium does, which avoids the PNG encode+decode that
        ``convert`` + ``cv2.imread`` would otherwise pay. Backends that can
        only write files (ghostscript/poppler) transparently fall back to
        ``convert`` into a temp PNG and read it back, so behaviour is
        identical, just without the speed-up.
        """
        pdf_path = os.fspath(pdf_path)
        if hasattr(self.backend, "to_array"):
            try:
                return self.backend.to_array(
                    pdf_path,
                    page=page,
                    **self._optional_kwargs(
                        self.backend.to_array, password, resolution
                    ),
                )
            except Exception as f:
                if not self.use_fallback:
                    msg = f"Image conversion failed with backend {self.backend!r}\n error: {f}"
                    raise ImageConversionError(msg) from f
        # Fallback: write a temp PNG (with convert's own fallback chain) and
        # read it back. Local imports keep these off the hot import path.
        import cv2

        from ..utils import build_file_path_in_temp_dir

        png_path = build_file_path_in_temp_dir("icb_to_array", ".png")
        self.convert(
            pdf_path, png_path, page=page, password=password, resolution=resolution
        )
        return cv2.imread(png_path)

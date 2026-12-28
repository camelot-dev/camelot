import os
import shutil
import sys

import pytest

skip_on_windows = pytest.mark.skipif(
    sys.platform.startswith("win"),
    reason="Ghostscript not installed in Windows test environment",
)

skip_pdftopng = pytest.mark.skipif(
    shutil.which("pdftocairo") is None,
    reason="pdftocairo (poppler-utils) not installed",
)


@pytest.fixture
def testdir():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "files")


@pytest.fixture
def foo_pdf(testdir):
    return os.path.join(testdir, "foo.pdf")

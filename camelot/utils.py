"""General helper utilities to parse the pdf tables."""

from __future__ import annotations

import atexit
import gzip
import math
import os
import random
import re
import shutil
import string
import tempfile
import warnings
import zlib
from bisect import bisect_left
from collections.abc import Callable
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from typing import Any
from urllib.parse import urlparse as parse_url
from urllib.parse import uses_netloc
from urllib.parse import uses_params
from urllib.parse import uses_relative
from urllib.request import Request
from urllib.request import urlopen

import numpy as np
import playa.miner as pm
from playa.miner import LAParams
from playa.miner import LTAnno
from playa.miner import LTChar
from playa.miner import LTContainer
from playa.miner import LTImage
from playa.miner import LTItem
from playa.miner import LTTextLine
from playa.miner import LTTextLineHorizontal
from playa.miner import LTTextLineVertical

_VALID_URLS = set(uses_relative + uses_netloc + uses_params)
_VALID_URLS.discard("")


# https://github.com/pandas-dev/pandas/blob/master/pandas/io/common.py
def is_url(url):
    """Check to see if a URL has a valid protocol.

    Parameters
    ----------
    url : str or unicode

    Returns
    -------
    isurl : bool
        If url has a valid protocol return True otherwise False.

    """
    try:
        return parse_url(url).scheme in _VALID_URLS
    except Exception:
        return False


_RANDOM_STRING_ALPHABET = (
    string.digits + string.ascii_lowercase + string.ascii_uppercase
)


def random_string(length):
    """Generate a random string.

    Parameters
    ----------
    length : int
        The length of the string to return.

    Returns
    -------
    string
        returns a random string
    """
    # Single random.choices + str.join is several times faster than the old
    # per-char loop with string concatenation and rebuilds the alphabet
    # once at import time instead of on every call.
    return "".join(random.choices(_RANDOM_STRING_ALPHABET, k=length))  # noqa S311


def _decode_content_encoding(data: bytes, content_encoding: str) -> bytes:
    """Undo the content coding a server applied to a response body.

    ``urlopen`` hands back the bytes exactly as they arrived, so whatever
    we ask for in ``Accept-Encoding`` we have to undo here. Only the
    codings listed in that header are handled; anything else is a server
    ignoring it, which is worth a clear error rather than a PDF parse
    failure several frames later.
    """
    coding = content_encoding.strip().lower()
    if coding in ("", "identity"):
        return data
    if coding in ("gzip", "x-gzip"):
        return gzip.decompress(data)
    if coding == "deflate":
        # RFC 9110 means zlib-wrapped, but raw deflate is common in the wild.
        try:
            return zlib.decompress(data)
        except zlib.error:
            return zlib.decompress(data, -zlib.MAX_WBITS)
    raise NotImplementedError(f"Unsupported Content-Encoding: {content_encoding}")


def download_url(url: str) -> str | Path:
    """Download file from specified URL.

    Parameters
    ----------
    url : str

    Returns
    -------
    filepath : Union[str, Path]
        Temporary filepath.

    """
    filename = f"{random_string(6)}.pdf"
    headers = {
        "User-Agent": "Mozilla/5.0",
        # Ask only for codings _decode_content_encoding can undo.
        "Accept-Encoding": "gzip;q=1.0, deflate;q=0.9, identity;q=0.5",
    }
    request = Request(url, None, headers)  # noqa: S310 - documented URL feature
    with urlopen(request) as obj:  # noqa: S310 - user-supplied PDF URL; documented feature
        content_type = obj.info().get_content_type()
        if content_type != "application/pdf":
            raise NotImplementedError("File format not supported")
        payload = _decode_content_encoding(
            obj.read(), obj.headers.get("Content-Encoding", "")
        )

    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile("wb", delete=False) as f:  # noqa S310
            tmp_path = f.name
            f.write(payload)
        filepath = os.path.join(os.path.dirname(tmp_path), filename)
        shutil.move(tmp_path, filepath)
    except BaseException:
        if tmp_path is not None and os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise
    return filepath


common_kwargs = [
    "flag_size",
    "margins",
    "replace_text",
    "split_text",
    "strip_text",
    "table_areas",
    "table_regions",
    "backend",
]
text_kwargs = common_kwargs + [
    "columns",
    "header_text",
    "footer_text",
    "edge_tol",
    "row_tol",
    "column_tol",
]
lattice_kwargs = common_kwargs + [
    "process_background",
    "line_scale",
    "copy_text",
    "shift_text",
    "line_tol",
    "joint_tol",
    "threshold_blocksize",
    "threshold_constant",
    "iterations",
    "erode_iterations",
    "resolution",
    "use_fallback",
    "engine",
]
# The ML parser (flavor='ml', optional [ml] extra) gets its structure from a
# neural model, so it shares the common text-handling kwargs (split/strip/flag/
# regions/areas) + the spanning-text controls, plus a few model-specific knobs.
ml_kwargs = common_kwargs + [
    "copy_text",
    "shift_text",
    "resolution",
    "use_fallback",
    "device",
    "structure_model",
    "detection_model",
    "detection_threshold",
    "structure_threshold",
    "crop_padding",
    "ocr",
]
flavor_to_kwargs = {
    "stream": text_kwargs,
    "network": text_kwargs,
    "lattice": lattice_kwargs,
    "hybrid": text_kwargs + lattice_kwargs,
    "ml": ml_kwargs,
}


def validate_input(kwargs, flavor="lattice"):
    """Validates input keyword arguments.

    Parameters
    ----------
    kwargs : [type]
        [description]
    flavor : str, optional
        [description], by default "lattice"

    Raises
    ------
    ValueError
        [description]
    """
    parser_kwargs = flavor_to_kwargs[flavor]
    # s.difference(t): new set with elements in s but not in t
    isec = set(kwargs.keys()).difference(set(parser_kwargs))
    if isec:
        raise ValueError(
            "{} cannot be used with flavor='{}'".format(",".join(sorted(isec)), flavor)
        )


def remove_extra(kwargs, flavor="lattice"):
    """Remove extra key - value pairs from a kwargs dictionary.

    Parameters
    ----------
    kwargs : [type]
        [description]
    flavor : str, optional
        [description], by default "lattice"

    Returns
    -------
    [type]
        [description]

    """
    parser_kwargs = flavor_to_kwargs[flavor]
    # Avoid "dictionary changed size during iteration"
    kwargs_keys = list(kwargs.keys())
    for key in kwargs_keys:
        if key not in parser_kwargs:
            kwargs.pop(key)
    return kwargs


# https://stackoverflow.com/a/22726782
# and https://stackoverflow.com/questions/10965479
class TemporaryDirectory:
    """A class method that will be used to create temporary directories."""

    def __enter__(self):
        """Enter the temporary directory .

        Returns
        -------
        [type]
            [description]
        """
        self.name = tempfile.mkdtemp()
        # Only delete the temporary directory upon
        # program exit.
        atexit.register(shutil.rmtree, self.name)
        return self.name

    def __exit__(self, exc_type, exc_value, traceback):
        """Called when the client exits.

        Parameters
        ----------
        exc_type : [type]
            [description]
        exc_value : [type]
            [description]
        traceback : [type]
            [description]
        """


def build_file_path_in_temp_dir(filename, extension=None):
    """Generate a new path within a temporary directory.

    Parameters
    ----------
    filename : str
    extension : str

    Returns
    -------
    file_path_in_temporary_dir : str

    """
    with TemporaryDirectory() as temp_dir:
        if extension:
            filename = filename + extension
        path = os.path.join(temp_dir, filename)
    return path


def translate(x1: float, x2: float) -> float:
    """Translate x2 by x1.

    Parameters
    ----------
    x1 : float
        The offset to apply.
    x2 : float
        The original y-coordinate.

    Returns
    -------
    float
        The translated y-coordinate.

    """
    return x2 + x1


def scale(value: float, factor: float) -> float:
    """Scale a given value by a factor.

    Parameters
    ----------
    value : float
        The value to scale.
    factor : float
        The scaling factor.

    Returns
    -------
    float
        The scaled value.
    """
    return value * factor


def scale_pdf(k, factors):
    """Translate and scale pdf coordinate space to image coordinate space.

    Parameters
    ----------
    k : tuple
        Tuple (x1, y1, x2, y2) representing table bounding box where
        (x1, y1) -> lt and (x2, y2) -> rb in PDFMiner coordinate
        space.
    factors : tuple
        Tuple (scaling_factor_x, scaling_factor_y, pdf_y) where the
        first two elements are scaling factors and pdf_y is height of
        pdf.

    Returns
    -------
    knew : tuple
        Tuple (x1, y1, x2, y2) representing table bounding box where
        (x1, y1) -> lt and (x2, y2) -> rb in OpenCV coordinate
        space.

    """
    x1, y1, x2, y2 = k
    scaling_factor_x, scaling_factor_y, pdf_y = factors
    x1 = scale(x1, scaling_factor_x)
    y1 = scale(pdf_y - y1, scaling_factor_y)
    x2 = scale(x2, scaling_factor_x)
    y2 = scale(pdf_y - y2, scaling_factor_y)
    knew = (int(x1), int(y1), int(x2), int(y2))
    return knew


def scale_image(
    tables: dict[tuple[float, float, float, float], list[tuple[float, float]]],
    v_segments: list[tuple[float, float, float, float]],
    h_segments: list[tuple[float, float, float, float]],
    factors: tuple[float, float, float],
) -> tuple[
    dict[tuple[float, float, float, float], dict[str, list[tuple[float, float]]]],
    list[tuple[float, float, float, float]],
    list[tuple[float, float, float, float]],
]:
    """Translate and scale image coordinate space to PDF coordinate space.

    Parameters
    ----------
    tables : dict
        A dictionary with table boundaries as keys (tuples of four floats)
        and a list of intersections (list of tuples of two floats) as values.
    v_segments : list
        A list of vertical line segments, where each segment is a tuple
        of four floats (x1, y1, x2, y2).
    h_segments : list
        A list of horizontal line segments, where each segment is a tuple
        of four floats (x1, y1, x2, y2).
    factors : tuple
        A tuple (scaling_factor_x, scaling_factor_y, img_y) where the
        first two elements are scaling factors and img_y is the height of
        the image.

    Returns
    -------
    Tuple[Dict[Tuple[float, float, float, float], Dict[str, List[Tuple[float, float]]]],
          List[Tuple[float, float, float, float]],
          List[Tuple[float, float, float, float]]]
        A tuple containing:
        - tables_new: A new dictionary with scaled table boundaries and joints.
        - v_segments_new: A new list of scaled vertical segments.
        - h_segments_new: A new list of scaled horizontal segments.
    """
    scaling_factor_x, scaling_factor_y, img_y = factors
    tables_new = {}

    for k in tables.keys():
        x1, y1, x2, y2 = k
        x1 = scale(x1, scaling_factor_x)
        y1 = scale(abs(translate(-img_y, y1)), scaling_factor_y)
        x2 = scale(x2, scaling_factor_x)
        y2 = scale(abs(translate(-img_y, y2)), scaling_factor_y)

        joints = tables[k]
        if joints:
            # j_x and j_y are tuples of floats
            j_x, j_y = zip(*joints)  # noqa B905
            j_x_scaled = [scale(j, scaling_factor_x) for j in j_x]
            j_y_scaled = [
                scale(abs(translate(-img_y, j)), scaling_factor_y) for j in j_y
            ]
            scaled_joints = list(zip(j_x_scaled, j_y_scaled))  # noqa B905
        else:
            scaled_joints = []

        tables_new[(x1, y1, x2, y2)] = {"joints": scaled_joints}

    # Scale vertical segments
    v_segments_new = []
    for v in v_segments:
        x1, x2 = scale(v[0], scaling_factor_x), scale(v[2], scaling_factor_x)
        y1, y2 = (
            scale(abs(translate(-img_y, v[1])), scaling_factor_y),
            scale(abs(translate(-img_y, v[3])), scaling_factor_y),
        )
        v_segments_new.append((x1, y1, x2, y2))

    # Scale horizontal segments
    h_segments_new = []
    for h in h_segments:
        x1, x2 = scale(h[0], scaling_factor_x), scale(h[2], scaling_factor_x)
        y1, y2 = (
            scale(abs(translate(-img_y, h[1])), scaling_factor_y),
            scale(abs(translate(-img_y, h[3])), scaling_factor_y),
        )
        h_segments_new.append((x1, y1, x2, y2))

    return tables_new, v_segments_new, h_segments_new


def get_rotation(chars, horizontal_text, vertical_text):
    """Get text rotation.

    Detects if text in table is rotated or not using the current
    transformation matrix (CTM) and returns its orientation.

    Parameters
    ----------
    horizontal_text : list
        List of PDFMiner LTTextLineHorizontal objects.
    vertical_text : list
        List of PDFMiner LTTextLineVertical objects.
    ltchar : list
        List of PDFMiner LTChar objects.

    Returns
    -------
    rotation : string
        '' if text in table is upright, 'anticlockwise' if
        rotated 90 degree anticlockwise, 'clockwise' if
        rotated 90 degree clockwise and 'upside_down' if
        rotated 180 degree.

    """
    rotation = ""
    hlen = len([t for t in horizontal_text if t.get_text().strip()])
    vlen = len([t for t in vertical_text if t.get_text().strip()])
    if hlen < vlen:
        clockwise = sum(t.matrix[1] < 0 and t.matrix[2] > 0 for t in chars)
        anticlockwise = sum(t.matrix[1] > 0 and t.matrix[2] < 0 for t in chars)
        rotation = "anticlockwise" if clockwise < anticlockwise else "clockwise"
    else:
        # The matrix leaves out the font size, and a negative one turns the text.
        upside_down = sum(
            t.matrix[0] * t.graphicstate.fontsize < 0
            and t.matrix[3] * t.graphicstate.fontsize < 0
            for t in chars
        )
        if upside_down > len(chars) / 2:
            rotation = "upside_down"
    return rotation


def segments_in_bbox(bbox, v_segments, h_segments):
    """Return the parts of the line segments that lie inside a bounding box.

    Parameters
    ----------
    bbox : tuple
        Tuple (x1, y1, x2, y2) representing a bounding box where
        (x1, y1) -> lb and (x2, y2) -> rt in PDFMiner coordinate
        space.
    v_segments : list
        List of vertical line segments.
    h_segments : list
        List of vertical horizontal segments.

    Returns
    -------
    v_s : list
        List of vertical line segments that lie inside table.
    h_s : list
        List of horizontal line segments that lie inside table.

    """
    lb = (bbox[0], bbox[1])
    rt = (bbox[2], bbox[3])

    def cut(start, end, low, high):
        # A line that ends within 2 points of the box is kept as it is.
        return (
            start if start > low - 2 else low,
            end if end < high + 2 else high,
        )

    v_s = []
    for x1, y1, x2, y2 in v_segments:
        y1, y2 = cut(y1, y2, lb[1], rt[1])
        if y1 < y2 and lb[0] - 2 <= x1 <= rt[0] + 2:
            v_s.append((x1, y1, x2, y2))
    h_s = []
    for x1, y1, x2, y2 in h_segments:
        x1, x2 = cut(x1, x2, lb[0], rt[0])
        if x1 < x2 and lb[1] - 2 <= y1 <= rt[1] + 2:
            h_s.append((x1, y1, x2, y2))
    return v_s, h_s


def get_textline_coords(textline):
    """Calculate the coordinates of each alignment for a given textline."""
    return {
        "left": textline.x0,
        "right": textline.x1,
        "middle": (textline.x0 + textline.x1) / 2.0,
        "bottom": textline.y0,
        "top": textline.y1,
        "center": (textline.y0 + textline.y1) / 2.0,
    }


def bbox_from_str(bbox_str):
    """Deserialize bbox from string ("x1,y1,x2,y2") to tuple (x1, y1, x2, y2).

    Parameters
    ----------
    bbox_str : str
        Serialized bbox with comma separated coordinates, "x1,y1,x2,y2".

    Returns
    -------
    bbox : tuple
        Tuple (x1, y1, x2, y2).

    Raises
    ------
    ValueError
        If the string isn't four numbers, or describes a zero-area box.
        The latter is the usual cause of the otherwise cryptic
        ``ZeroDivisionError`` downstream (#63), commonly because the
        coordinates came from a top-left-origin tool — PDF space has its
        origin at the bottom-left, so ``y1`` must be greater than ``y2``.

    """
    parts = bbox_str.split(",")
    if len(parts) != 4:
        raise ValueError(
            f"Invalid table area/region {bbox_str!r}: expected four "
            "comma-separated numbers in the form 'x1,y1,x2,y2'."
        )
    try:
        x1, y1, x2, y2 = (float(p) for p in parts)
        if any(math.isnan(c) for c in (x1, y1, x2, y2)):
            raise ValueError("a coordinate is not a number")
    except ValueError:
        raise ValueError(
            f"Invalid table area/region {bbox_str!r}: coordinates must be "
            "numbers, in the form 'x1,y1,x2,y2'."
        ) from None
    if x1 == x2 or y1 == y2:
        raise ValueError(
            f"Invalid table area/region {bbox_str!r}: it has zero width or "
            "height. Use 'x1,y1,x2,y2' where (x1, y1) is the top-left and "
            "(x2, y2) the bottom-right corner in PDF coordinate space — the "
            "origin is the bottom-left of the page, so y1 must be greater "
            "than y2."
        )
    return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))


def image_bbox_to_pdf(bbox, image_size, pdf_size, as_string=False):
    """Convert an image-space bbox to a PDF-space table area.

    Parameters
    ----------
    bbox : tuple
        Tuple (x1, y1, x2, y2) in image-pixel space, where the origin is the
        top-left corner of the image.
    image_size : tuple
        Tuple (img_w, img_h) containing the rendered image width and height in
        pixels.
    pdf_size : tuple
        Tuple (pdf_w, pdf_h) containing the PDF page width and height in
        points.
    as_string : bool, optional
        If True, return the converted bbox as "x1,y1,x2,y2", suitable for use
        as an entry in ``table_areas``. The default is False.

    Returns
    -------
    bbox : tuple or str
        Tuple (x1, y1, x2, y2) in PDF coordinate space, where the origin is the
        bottom-left corner and y1 is greater than y2, or the same coordinates
        serialized as "x1,y1,x2,y2" when ``as_string`` is True.

    Raises
    ------
    ValueError
        If an image or PDF dimension is zero or negative, or if ``bbox`` has
        zero width or height in image-pixel space.

    """
    x1, y1, x2, y2 = bbox
    img_w, img_h = image_size
    pdf_w, pdf_h = pdf_size

    if img_w <= 0 or img_h <= 0:
        raise ValueError(
            "image_size dimensions must be positive; pass the rendered image "
            "size as (img_w, img_h)."
        )
    if pdf_w <= 0 or pdf_h <= 0:
        raise ValueError(
            "pdf_size dimensions must be positive; pass the PDF page size in "
            "points as (pdf_w, pdf_h)."
        )
    if x1 == x2 or y1 == y2:
        raise ValueError(
            "bbox must have non-zero width and height in image-pixel space; "
            "pass (x1, y1, x2, y2) from the rendered image."
        )

    scaling_factor_x = pdf_w / img_w
    scaling_factor_y = pdf_h / img_h

    left = scale(min(x1, x2), scaling_factor_x)
    right = scale(max(x1, x2), scaling_factor_x)
    top = translate(-scale(min(y1, y2), scaling_factor_y), pdf_h)
    bottom = translate(-scale(max(y1, y2), scaling_factor_y), pdf_h)

    pdf_bbox = (left, top, right, bottom)
    if as_string:
        return ",".join(str(coord) for coord in pdf_bbox)
    return pdf_bbox


def bboxes_overlap(bbox1, bbox2):
    """Check if boundingboxes overlap.

    Parameters
    ----------
    bbox1 : tuple
        Tuple (x1, y1, x2, y2) representing a bounding box where
        (x1, y1) -> lb and (x2, y2) -> rt in the PDF coordinate
        space.
    bbox2 : tuple
        Tuple (x1, y1, x2, y2) representing a bounding box where
        (x1, y1) -> lb and (x2, y2) -> rt in the PDF coordinate
        space.

    Returns
    -------
    bool
        Returns True if two bounding boxes overlap
    """
    left1, bottom1, right1, top1 = bbox1
    left2, bottom2, right2, top2 = bbox2
    return left1 < right2 and left2 < right1 and bottom1 < top2 and bottom2 < top1


def textlines_overlapping_bbox(bbox, textlines):
    """Return all text objects which overlap or are within a bounding box.

    Parameters
    ----------
    bbox : tuple
        Tuple (x1, y1, x2, y2) representing a bounding box where
        (x1, y1) -> lb and (x2, y2) -> rt in the PDF coordinate
        space.
    textlines : List of PDFMiner text objects.

    Returns
    -------
    t_bbox : list
        List of PDFMiner text objects.

    """
    t_bbox = [t for t in textlines if bboxes_overlap(bbox, (t.x0, t.y0, t.x1, t.y1))]
    return t_bbox


# Threshold above which the NumPy NxN intersection matrix in text_in_bbox
# would use too much memory. n=600 needs ~3MB (float64); n=2000 ~32MB.
# For larger inputs we fall back to the Python loop.
_TEXT_IN_BBOX_NUMPY_MAX = 1500


def _normalised_textline_text(t) -> str:
    """Whitespace-stripped text of a PDFMiner-style textline (#288, #625).

    Returns ``""`` if the textline has no get_text or no content. Used by
    the text_in_bbox dedup pass to confirm overlapping bboxes are *actual*
    duplicates before discarding the shorter one.
    """
    getter = getattr(t, "get_text", None)
    if getter is None:
        return ""
    s = getter()
    return s.strip() if s else ""


def _is_textual_duplicate(a_text: str, b_text: str) -> bool:
    """Return True if textline A's content can be considered a duplicate of B's.

    The bbox-overlap dedup pass introduced in #206 (to fix #15) was meant
    to drop *literal* duplicate textlines emitted by PDF font-render
    quirks — typically two textlines with identical content placed at
    nearly the same coordinates. Skipping the content check made it also
    discard legitimate adjacent-cell text whenever a wide neighbour's
    bbox happened to cover it (#288, #625). Restricting the discard to
    *equal* stripped text matches #206's original intent without false
    positives (a single-char "B" textline is not a duplicate of a wider
    sibling that merely contains the letter B).
    """
    if not a_text:
        return True
    return a_text == b_text


def _text_in_bbox_loop(t_bbox):
    """Reference Python implementation of the >80%-contained discard pass.

    Used as a fallback when ``len(t_bbox)`` is large enough that the
    NumPy NxN intersection matrix would exceed comfortable memory.
    """
    n = len(t_bbox)
    discarded: set[int] = set()
    texts = [_normalised_textline_text(t) for t in t_bbox]
    for i in range(n):
        if i in discarded:
            continue
        ba = t_bbox[i]
        ba_area = bbox_area(ba)
        ai_text = texts[i]
        for j in range(n):
            if i == j or j in discarded:
                continue
            bb = t_bbox[j]
            if not bbox_intersect(ba, bb):
                continue
            # Equal-width boxes need a positive area to establish a duplicate.
            if ba_area == 0 and bb.x1 - bb.x0 == ba.x1 - ba.x0:
                continue
            if ba_area == 0 or (bbox_intersection_area(ba, bb) / ba_area) > 0.8:
                if bbox_longer(bb, ba) and _is_textual_duplicate(ai_text, texts[j]):
                    discarded.add(i)
                    break
    return [t_bbox[i] for i in range(n) if i not in discarded]


def text_in_bbox(bbox, text):
    """Return all text objects in a bounding box.

    Keeps every text object whose centre lies inside the bbox (with a
    small pad), then discards each one whose bbox is >80% contained in a
    longer sibling *and* whose stripped text equals that sibling's
    stripped text. The content equality check (#288, #625) prevents
    adjacent-cell text from being dropped when a wide neighbour's bbox
    happens to cover it — the geometry-only rule introduced in #206 was
    meant to deduplicate PDF font-render duplicates (#15), not to
    discard legitimate non-duplicate content.

    Parameters
    ----------
    bbox : tuple
        Tuple (x1, y1, x2, y2) representing a bounding box where
        (x1, y1) -> lb and (x2, y2) -> rt in the PDF coordinate
        space.
    text : List of PDFMiner text objects.

    Returns
    -------
    t_bbox : list
        List of PDFMiner text objects that lie inside table, with
        duplicate-content overlapping siblings discarded.

    """
    if not text:
        return []

    # Pull coordinates into parallel float arrays in one pass.
    n_in = len(text)
    x0 = np.empty(n_in, dtype=np.float64)
    y0 = np.empty(n_in, dtype=np.float64)
    x1 = np.empty(n_in, dtype=np.float64)
    y1 = np.empty(n_in, dtype=np.float64)
    for i, t in enumerate(text):
        x0[i] = t.x0
        y0[i] = t.y0
        x1[i] = t.x1
        y1[i] = t.y1

    # Filter: centre inside bbox (+/- 2 pad), vectorised.
    x_lo, y_lo, x_hi, y_hi = bbox[0] - 2, bbox[1] - 2, bbox[2] + 2, bbox[3] + 2
    xm = (x0 + x1) * 0.5
    ym = (y0 + y1) * 0.5
    in_bbox = (xm >= x_lo) & (xm <= x_hi) & (ym >= y_lo) & (ym <= y_hi)
    idx_in = np.flatnonzero(in_bbox)
    n = idx_in.size
    if n == 0:
        return []
    if n == 1:
        return [text[int(idx_in[0])]]

    t_bbox = [text[i] for i in idx_in.tolist()]

    # For very large bbox populations the NxN pairwise matrix would blow the
    # memory budget — fall back to the side-set Python loop.
    if n > _TEXT_IN_BBOX_NUMPY_MAX:
        return _text_in_bbox_loop(t_bbox)

    # Vectorised >80%-contained-in-longer-sibling discard.
    sx0 = x0[idx_in]
    sy0 = y0[idx_in]
    sx1 = x1[idx_in]
    sy1 = y1[idx_in]

    # Pairwise AABB intersection area (axis-aligned), broadcasting nxn.
    x_left = np.maximum(sx0[:, None], sx0[None, :])
    y_bot = np.maximum(sy0[:, None], sy0[None, :])
    x_right = np.minimum(sx1[:, None], sx1[None, :])
    y_top = np.minimum(sy1[:, None], sy1[None, :])
    inter_w = np.clip(x_right - x_left, 0.0, None)
    inter_h = np.clip(y_top - y_bot, 0.0, None)
    inter_area = inter_w * inter_h

    # Per-row "ba" area. inter_area / ba_area is the fraction of A
    # contained in B. Check zero-area boxes for contact separately below.
    widths = sx1 - sx0
    heights = sy1 - sy0
    ba_areas = widths * heights
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(ba_areas[:, None] > 0, inter_area / ba_areas[:, None], 1.0)
    np.fill_diagonal(frac, 0.0)

    # B is longer than A: widths[j] > widths[i]  (rows = i, cols = j).
    b_longer = widths[None, :] > widths[:, None]

    # Text drawn twice, for example to look bold, has two boxes of the same
    # width. Boxes without an area can't tell copies from separate glyphs.
    same_width = (widths[None, :] == widths[:, None]) & (ba_areas[:, None] > 0)

    # Bbox-level discard candidates: A is >80%-contained in B.
    discard_candidate = (frac > 0.8) & (b_longer | same_width)

    # A zero-area box gets a fraction of 1 even for disjoint boxes. Check
    # contact explicitly for these rows, just as the loop does.
    empty = ba_areas == 0
    discard_candidate[empty] &= (x_left[empty] <= x_right[empty]) & (
        y_bot[empty] <= y_top[empty]
    )

    # Content check (#288, #625): only discard A when the offending B
    # actually contains A's text — otherwise we drop adjacent-cell
    # content that just happened to be physically overlapped. The check
    # runs per candidate row and bails on the first confirmed duplicate.
    keep = np.ones(n, dtype=bool)
    candidate_rows = np.flatnonzero(discard_candidate.any(axis=1)).tolist()
    if candidate_rows:
        texts = [_normalised_textline_text(t) for t in t_bbox]
        for i in candidate_rows:
            ai_text = texts[i]
            for j in np.flatnonzero(discard_candidate[i]).tolist():
                # Skip a B that is already gone, or two copies of the same
                # width would discard each other.
                if keep[j] and _is_textual_duplicate(ai_text, texts[j]):
                    keep[i] = False
                    break

    # keep is a boolean mask of length n derived from idx_in/t_bbox, so the
    # two iterables are equal-length by construction.
    return [t for t, k in zip(t_bbox, keep.tolist(), strict=True) if k]


def text_in_bbox_per_axis(bbox, horizontal_text, vertical_text):
    """Return all text objects present inside a bounding box.

    split between horizontal and vertical text.

    Parameters
    ----------
    bbox : tuple
        Tuple (x1, y1, x2, y2) representing a bounding box where
        (x1, y1) -> lb and (x2, y2) -> rt in the PDF coordinate
        space.
    horizontal_text : List of PDFMiner text objects.
    vertical_text : List of PDFMiner text objects.

    Returns
    -------
    t_bbox : dict
        Dict of lists of PDFMiner text objects that lie inside table, with one
        key each for "horizontal" and "vertical"
    """
    t_bbox = {}
    t_bbox["horizontal"] = text_in_bbox(bbox, horizontal_text)
    t_bbox["vertical"] = text_in_bbox(bbox, vertical_text)
    t_bbox["horizontal"].sort(key=lambda x: (-x.y0, x.x0))
    t_bbox["vertical"].sort(key=lambda x: (x.x0, -x.y0))
    return t_bbox


def expand_bbox_with_textline(bbox, textline):
    """Expand (if needed) a bbox so that it fits the parameter textline."""
    return (
        min(bbox[0], textline.x0),
        min(bbox[1], textline.y0),
        max(bbox[2], textline.x1),
        max(bbox[3], textline.y1),
    )


def bbox_from_textlines(textlines):
    """Return the smallest bbox containing all the text objects passed as a parameters.

    Parameters
    ----------
    textlines : List of PDFMiner text objects.

    Returns
    -------
    bbox : tuple
        Tuple (x1, y1, x2, y2) representing a bounding box where
        (x1, y1) -> lb and (x2, y2) -> rt in the PDF coordinate
        space.
    """
    if len(textlines) == 0:
        return None
    bbox = (textlines[0].x0, textlines[0].y0, textlines[0].x1, textlines[0].y1)

    for tl in textlines[1:]:
        bbox = expand_bbox_with_textline(bbox, tl)
    return bbox


def bbox_intersection_area(ba, bb) -> float:
    """Return area of the intersection of the bounding boxes of two PDFMiner objects.

    Parameters
    ----------
    ba : PDFMiner text object
    bb : PDFMiner text object

    Returns
    -------
    intersection_area : float
        Area of the intersection of the bounding boxes of both objects

    """
    x_left = max(ba.x0, bb.x0)
    y_top = min(ba.y1, bb.y1)
    x_right = min(ba.x1, bb.x1)
    y_bottom = max(ba.y0, bb.y0)

    if x_right < x_left or y_bottom > y_top:
        return 0.0

    intersection_area = (x_right - x_left) * (y_top - y_bottom)
    return intersection_area


def bbox_area(bb) -> float:
    """Return area of the bounding box of a PDFMiner object.

    Parameters
    ----------
    bb : PDFMiner text object

    Returns
    -------
    area : float
        Area of the bounding box of the object

    """
    return (bb.x1 - bb.x0) * (bb.y1 - bb.y0)


def bbox_intersect(ba, bb) -> bool:
    """Return True if the bounding boxes of two PDFMiner objects intersect.

    Parameters
    ----------
    ba : PDFMiner text object
    bb : PDFMiner text object

    Returns
    -------
    overlaps : bool
        True if the bounding boxes intersect

    """
    return ba.x1 >= bb.x0 and bb.x1 >= ba.x0 and ba.y1 >= bb.y0 and bb.y1 >= ba.y0


def find_columns_boundaries(tls, min_gap=1.0):
    """Make a list of disjunct cols boundaries for a list of text objects.

    Parameters
    ----------
    tls : list of PDFMiner text object.

    min_gap : minimum distance between columns. Any elements closer than
        this threshold are merged together.  This is to prevent spaces between
        words to be misinterpreted as boundaries.

    Returns
    -------
    boundaries : list
        List x-coordinates for cols.
        [(1st col left, 1st col right), (2nd col left, 2nd col right), ...]


    """
    cols_bounds = []
    tls.sort(key=lambda tl: tl.x0)
    for tl in tls:
        if (not cols_bounds) or cols_bounds[-1][1] + min_gap < tl.x0:
            cols_bounds.append([tl.x0, tl.x1])
        else:
            cols_bounds[-1][1] = max(cols_bounds[-1][1], tl.x1)
    return cols_bounds


def boundaries_to_split_lines(boundaries):
    """Find split lines given a list of boundaries between rows or cols.

    Boundaries:     [ a ]         [b]     [   c   ]  [d]
    Splits:         |        |         |            |  |

    Parameters
    ----------
    boundaries : list
        List of tuples of x- (for columns) or y- (for rows) coord boundaries.
        These are the (left, right most) or (bottom, top most) coordinates.

    Returns
    -------
    anchors : list
        List of coordinates representing the split points, each half way
        between boundaries
    """
    # Check if boundaries list is empty
    if not boundaries:
        return []

    # Check if boundaries have at least one tuple
    if len(boundaries) < 1:
        return []

    # From the row boundaries, identify splits by getting the mid points
    # between the boundaries.
    anchors = list(
        map(
            lambda idx: (boundaries[idx - 1][1] + boundaries[idx][0]) / 2.0,
            range(1, len(boundaries)),
        )
    )

    # Insert the first boundary's left coordinate
    anchors.insert(0, boundaries[0][0])

    # Append the last boundary's right coordinate
    anchors.append(boundaries[-1][1])

    return anchors


def get_index_closest_point(
    point: Any, sorted_list: list[Any], fn: Callable[[Any], Any] = lambda x: x
) -> int | None:
    """Find the index of the closest point in sorted_list.

    Parameters
    ----------
    point : Any
        The reference sortable element to search.
    sorted_list : List[Any]
        A sorted list of elements.
    fn : Callable[[Any], Any], optional
        Optional accessor function, by default lambda x: x

    Returns
    -------
    Optional[int]
        The index of the closest point, or None if the list is empty.
    """
    n = len(sorted_list)

    # If the list is empty, return None
    if n == 0:
        return None

    # Edge cases for points outside the range of the sorted list
    if point <= fn(sorted_list[0]):
        return 0
    if point >= fn(sorted_list[-1]):
        return n - 1

    # Binary search
    left, right = 0, n - 1

    while left < right:
        mid = (left + right) // 2
        mid_val = fn(sorted_list[mid])

        if mid_val < point:
            left = mid + 1
        else:
            right = mid

    # After the loop, left is the first index greater than or equal to the point
    # We need to check which of the closest points is closer to the reference point
    if left == 0:
        return 0
    if left == n:
        return n - 1

    # Compare the closest two points
    if abs(fn(sorted_list[left]) - point) < abs(fn(sorted_list[left - 1]) - point):
        return left
    else:
        return left - 1


def bbox_longer(ba, bb) -> bool:
    """Return True if the bounding box of the first PDFMiner object is longer or equal to the second.

    Parameters
    ----------
    ba : PDFMiner text object
    bb : PDFMiner text object

    Returns
    -------
    longer : bool
        True if the bounding box of the first object is longer or equal

    """
    return (ba.x1 - ba.x0) >= (bb.x1 - bb.x0)


def merge_close_lines(ar, line_tol=2):
    """Merge lines which are within a tolerance.

    By calculating a moving mean, based on their x or y axis projections.

    Parameters
    ----------
    ar : list
    line_tol : int, optional (default: 2)

    Returns
    -------
    ret : list

    """
    ret = []
    for a in ar:
        if not ret:
            ret.append(a)
        else:
            temp = ret[-1]
            if math.isclose(temp, a, abs_tol=line_tol):
                temp = (temp + a) / 2.0
                ret[-1] = temp
            else:
                ret.append(a)
    return ret


def text_replace(text, replacements):
    """Apply key→value substring substitutions to `text`.

    Parameters
    ----------
    text : str
        Text to process.
    replacements : dict[str, str] or sequence of (str, str), optional
        Mapping of pattern → replacement. Each key is matched as a
        literal substring (regex metacharacters are escaped) and every
        occurrence is replaced with the corresponding value. Empty
        keys are ignored. Falsy `replacements` returns the text
        unchanged. Order: when several keys could match at the same
        position, the longest one wins (so ``{"abc": "X", "ab": "Y"}``
        replaces ``"abc"`` with ``"X"`` rather than producing ``"Yc"``).

    Returns
    -------
    str
    """
    if not replacements:
        return text
    if hasattr(replacements, "items"):
        items = list(replacements.items())
    else:
        items = list(replacements)
    # Drop empty patterns and prefer longer keys (re's alternation is
    # left-first, so we sort longest-first to make {"abc":"X","ab":"Y"}
    # behave the obvious way).
    items = [(k, v) for k, v in items if k]
    if not items:
        return text
    items.sort(key=lambda kv: len(kv[0]), reverse=True)
    pattern = "|".join(re.escape(k) for k, _ in items)
    table = dict(items)
    return re.sub(pattern, lambda m: table[m.group(0)], text, flags=re.UNICODE)


def text_strip(text, strip=""):
    """Strip characters (or whole substrings) from `text`.

    Parameters
    ----------
    text : str
        Text to process and strip.
    strip : str or sequence of str, optional (default: '')
        If a ``str``: every occurrence of *any character* in `strip` is
        removed from `text` (the long-standing behaviour).
        If a list/tuple of ``str``: every occurrence of *each substring*
        is removed from `text`. This is the request from #484 — the
        whole-substring mode is opt-in by passing a sequence, so
        existing callers passing a single string keep their per-character
        semantics.

    Returns
    -------
    stripped : str
    """
    if not strip:
        return text

    if isinstance(strip, (list, tuple)):
        # Substring-strip mode: build an alternation of escaped pieces.
        # Drop empties so users passing ["", "foo"] don't get "match the
        # empty string everywhere" behaviour.
        pieces = [s for s in strip if s]
        if not pieces:
            return text
        pattern = "|".join(re.escape(s) for s in pieces)
        return re.sub(pattern, "", text, flags=re.UNICODE)

    # Backward-compatible character-class strip.
    stripped = re.sub(
        rf"[{''.join(map(re.escape, strip))}]", "", text, flags=re.UNICODE
    )
    return stripped


# TODO: combine the following functions into a TextProcessor class which
# applies corresponding transformations sequentially
# (inspired from sklearn.pipeline.Pipeline)


def flag_font_size(
    textline: list[LTChar | LTAnno], direction: str, strip_text: str = ""
) -> str:
    """Flag super/subscripts.

    Flag super/subscripts in text by enclosing them with <s></s>.
    May give false positives.

    Parameters
    ----------
    textline : List[LTChar | LTAnno]
        List of objects implementing the LTCharProtocol.
    direction : str
        Direction of the PDFMiner LTTextLine object.
    strip_text : str, optional (default: '')
        Characters that should be stripped from a string before
        assigning it to a cell.

    Returns
    -------
    str
        The processed string with flagged super/subscripts.
    """
    # Determine size based on direction and collect text and size
    if direction == "horizontal":
        dimension = "height"
    elif direction == "vertical":
        dimension = "width"
    else:
        raise ValueError("Invalid direction provided. Use 'horizontal' or 'vertical'.")

    # LTAnno objects are the spaces and line breaks added by layout analysis.
    # They have no size of their own, so they stay in the run they follow.
    d: list[tuple[str, float | None]] = []
    sizes: set[float] = set()
    size = None
    for t in textline:
        if not isinstance(t, LTAnno):
            size = np.round(getattr(t, dimension), decimals=6)
            sizes.add(size)
        d.append((t.get_text(), size))

    # Check if we have multiple font sizes
    if len(sizes) > 1:
        min_size = min(sizes)
        flist: list[str] = []

        # Walk runs of consecutive same-size characters so the text keeps
        # its reading order ("H<s>2</s>O", not "HO<s>2</s>").
        for size, run in groupby(d, itemgetter(1)):
            combined_chars = "".join(text for text, _ in run)
            flagged = combined_chars.strip()
            if size == min_size and flagged:
                # keep the surrounding whitespace outside the tags
                combined_chars = combined_chars.replace(flagged, f"<s>{flagged}</s>")
            flist.append(combined_chars)

        fstring = "".join(flist)
    else:
        fstring = "".join(text for text, _ in d)

    return text_strip(fstring, strip_text)


def in_reading_order(texts: list[tuple[Any, str]]) -> list[str]:
    """Put the texts of a cell in order: top to bottom, then left to right.

    The bottoms of textlines on the same line can differ a little, because they
    depend on the font and its size. Text that is raised by a quarter of its
    height or more, such as a superscript, does not count as text on the same
    line, and vertical text keeps its place.

    Parameters
    ----------
    texts : list of tuples
        List of tuples of the form (textline, text), sorted by the bottom of
        the textlines, highest first.

    Returns
    -------
    list of str
        The texts in reading order.
    """
    lines: list[list[tuple[Any, str]]] = []
    for t, text in texts:
        if lines:
            first = lines[-1][0][0]
            if (
                not isinstance(first, LTTextLineVertical)
                and not isinstance(t, LTTextLineVertical)
                and first.y0 - t.y0 < min(first.y1 - first.y0, t.y1 - t.y0) / 4
            ):
                lines[-1].append((t, text))
                continue
        lines.append([(t, text)])
    return [
        text for line in lines for _, text in sorted(line, key=lambda item: item[0].x0)
    ]


def split_textline(
    table: Any,
    textline: LTTextLine,
    direction: str,
    flag_size: bool = False,
    strip_text: str = "",
) -> list[tuple[int, int, str]]:
    """Split textline into substrings if it spans across multiple rows/columns.

    Parameters
    ----------
    table : camelot.core.Table
        The table structure containing rows and columns.
    textline : LTTextLine
        PDFMiner LTTextLine object.
    direction : str
        Direction of the PDFMiner LTTextLine object, either "horizontal" or "vertical".
    flag_size : bool
        Whether to highlight a substring using <s></s> if its size differs from the rest of the string.
    strip_text : str
        Characters to strip from a string before assigning it to a cell.

    Returns
    -------
    List[tuple[int, int, str]]
        A list of tuples of the form (idx, text) where idx is the index of row/column
        and text is an LTTextLine substring.
    """
    cut_text: list[tuple[int, int, LTChar | LTAnno]] = []
    bbox = textline.bbox

    if textline.is_empty():
        return [(-1, -1, textline.get_text())]

    if direction == "horizontal":
        cut_text = _process_horizontal_cut(table, textline, bbox)
    elif direction == "vertical":
        cut_text = _process_vertical_cut(table, textline, bbox)

    grouped_chars = _group_and_process_chars(cut_text, flag_size, direction, strip_text)
    return grouped_chars


def _process_horizontal_cut(
    table, textline, bbox
) -> list[tuple[int, int, LTChar | LTAnno]]:
    """Process horizontal cuts of the textline."""
    cut_text: list[tuple[int, int, LTChar | LTAnno]] = []
    x_overlap = [
        i for i, x in enumerate(table.cols) if x[0] <= bbox[2] and bbox[0] <= x[1]
    ]
    r_idx = [
        j for j, r in enumerate(table.rows) if r[1] <= (bbox[1] + bbox[3]) / 2 <= r[0]
    ]

    if not r_idx:
        return cut_text

    r = r_idx[0]
    x_cuts = [(c, table.cells[r][c].x2) for c in x_overlap if table.cells[r][c].right]
    if not table.cells[r][x_overlap[-1]].right:
        # The textline ends in a merged cell that continues to the right
        first = x_cuts[-1][0] + 1 if x_cuts else x_overlap[0]
        x_cuts.append((first, table.cells[r][-1].x2))
    # The last cell also gets the text that runs past the edge of the table
    x_cuts[-1] = (x_cuts[-1][0], math.inf)

    for obj in textline._objs:
        row = table.rows[r]
        for cut in x_cuts:
            if (
                isinstance(obj, LTChar)
                and row[1] <= (obj.y0 + obj.y1) / 2 <= row[0]
                and (obj.x0 + obj.x1) / 2 <= cut[1]
            ):
                cut_text.append((r, cut[0], obj))
                break
            elif isinstance(obj, LTAnno):
                cut_text.append((r, cut[0], obj))
    return cut_text


def _process_vertical_cut(
    table, textline, bbox
) -> list[tuple[int, int, LTChar | LTAnno]]:
    """Process vertical cuts of the textline."""
    cut_text: list[tuple[int, int, LTChar | LTAnno]] = []
    y_overlap = [
        j for j, y in enumerate(table.rows) if y[1] <= bbox[3] and bbox[1] <= y[0]
    ]
    c_idx = [
        i for i, c in enumerate(table.cols) if c[0] <= (bbox[0] + bbox[2]) / 2 <= c[1]
    ]

    if not c_idx:
        return cut_text

    c = c_idx[0]
    y_cuts = [(r, table.cells[r][c].y1) for r in y_overlap if table.cells[r][c].bottom]
    if not table.cells[y_overlap[-1]][c].bottom:
        # The textline ends in a merged cell that continues downwards
        first = y_cuts[-1][0] + 1 if y_cuts else y_overlap[0]
        y_cuts.append((first, table.cells[-1][c].y1))
    # The last cell also gets the text that runs past the edge of the table
    y_cuts[-1] = (y_cuts[-1][0], -math.inf)

    for obj in textline._objs:
        col = table.cols[c]
        for cut in y_cuts:
            if (
                isinstance(obj, LTChar)
                and col[0] <= (obj.x0 + obj.x1) / 2 <= col[1]
                and (obj.y0 + obj.y1) / 2 >= cut[1]
            ):
                cut_text.append((cut[0], c, obj))
                break
            elif isinstance(obj, LTAnno):
                cut_text.append((cut[0], c, obj))
    return cut_text


def _group_and_process_chars(
    cut_text: list[tuple[int, int, LTChar | LTAnno]],
    flag_size: bool,
    direction: str,
    strip_text: str,
) -> list[tuple[int, int, str]]:
    """
    Group characters and process them based on size flag.

    All the characters of a cell form one group. They are not always next to
    each other in ``cut_text``: a space or line break added by layout analysis
    is there once for every cell.

    Parameters
    ----------
    cut_text : list of tuples
        Each tuple consists of (x0, y0, character), where x0 and y0 are
        coordinates and character can be an instance of LTChar or LTAnno.

    flag_size : bool
        A flag indicating whether to group by font size.

    direction : str
        Direction for processing the text (e.g., 'horizontal' or 'vertical').

    strip_text : str
        Characters to strip from the text.

    Returns
    -------
    list of tuples
        Each tuple consists of (x0, y0, processed_text), where processed_text
        is the grouped and processed text based on the specified conditions.
    """
    grouped_chars: list[tuple[int, int, str]] = []

    cells: dict[tuple[int, int], list[LTChar | LTAnno]] = {}
    for r_idx, c_idx, char in cut_text:
        cells.setdefault((r_idx, c_idx), []).append(char)

    for (r_idx, c_idx), chars in cells.items():
        if flag_size:
            text = flag_font_size(chars, direction, strip_text=strip_text)
        else:
            text = text_strip("".join(t.get_text() for t in chars), strip_text)
        grouped_chars.append((r_idx, c_idx, text))

    return grouped_chars


def get_table_index(  # noqa: C901  - cyclomatic complexity is inherent to the row/col scan
    table, t, direction, split_text=False, flag_size=False, strip_text=""
):
    """
    Get indices of the table cell.

    Get the index of a table cell where a given text object lies by
    comparing their y and x-coordinates.

    Parameters
    ----------
    table : camelot.core.Table
        The table structure containing rows and columns.
    t : object
        PDFMiner LTTextLine object.
    direction : string
        Direction of the PDFMiner LTTextLine object.
    split_text : bool, optional (default: False)
        Whether or not to split a text line if it spans across multiple cells.
    flag_size : bool, optional (default: False)
        Whether to highlight a substring using <s></s> if its size is different
        from the rest of the string.
    strip_text : str, optional (default: '')
        Characters that should be stripped from a string before assigning it to a cell.

    Returns
    -------
    list
        List of tuples of the form (r_idx, c_idx, text) where r_idx and c_idx
        are row and column indices, respectively.
    float
        Assignment error, percentage of text area that lies outside a cell.
        +-------+
        |       |
        |   [Text bounding box]
        |       |
        +-------+
    """
    # Vectorised row/column search. ``table._rows_np`` and
    # ``table._cols_np`` are built lazily on first access (see
    # ``core.Table``) so they're available to any caller that needs an
    # ndarray view of the table geometry, while the hot inner loop uses
    # the companion ``-y_top`` Python list with :mod:`bisect` to find
    # the row band in O(log rows) and a tight pre-computed loop over the
    # columns for the per-column overlap.
    #
    # Rationale (see ``bench/bench_get_table_index.py``): at Camelot's
    # table sizes (~tens of rows, ~tens of columns) the per-call dispatch
    # overhead of ``np.searchsorted``, ``np.argmax`` etc. is several
    # hundred ns — comparable to or larger than the actual work —
    # whereas ``bisect.bisect_left`` is a pure-C builtin on a Python list
    # with negligible per-call overhead. The numpy arrays remain the
    # source of truth so callers downstream can lift the bulk-search
    # work into NumPy when batching many textlines at once.
    #
    # Semantics match the previous Python-loop implementation bit-for-bit,
    # including the "first index with the max overlap" tie-break and the
    # ``c_idx = -1`` fallback when no column overlaps the textline. See
    # PERF in the perf report.
    y_mid = (t.y0 + t.y1) * 0.5
    t_x0 = t.x0
    t_x1 = t.x1
    rows = table.rows
    cols = table.cols

    # Direct attribute access is materially cheaper than the
    # ``_rows_np``/``_cols_np`` property dance for the 100k-calls-per-page
    # hot path. Populate on first call only.
    neg_tops = table._neg_y_tops_list
    if neg_tops is None:
        table._build_search_caches()
        neg_tops = table._neg_y_tops_list
        if not neg_tops:
            return [], 1.0

    # Row band lookup. Rows are sorted descending by ``y_top``, so the
    # previous Python loop ``break``s as soon as ``y_mid >= y_top``. That
    # means only rows with ``y_top > y_mid`` (equivalently
    # ``-y_top < -y_mid``) are candidates. ``bisect_left`` on the ascending
    # ``-y_top`` list gives that candidate count in O(log n).
    r_end = bisect_left(neg_tops, -y_mid)
    if r_end == 0:
        return [], 1.0  # textline mid-Y is at or above every row's top edge

    # Among the ``[0, r_end)`` candidate rows the original loop returns
    # the *first* one (in iteration order) whose ``y_bot < y_mid`` —
    # critical for bit-identity when rows overlap. When the table was
    # built by Camelot's parsers the rows are non-overlapping (verified
    # in ``_build_search_caches``) and the hit is always ``r_end - 1``,
    # so we shortcut. Synthetic inputs with overlapping rows fall through
    # to the original ``for``-scan.
    if table._rows_disjoint:
        last = r_end - 1
        if rows[last][1] < y_mid:
            r_idx = last
        else:
            return [], 1.0
    else:
        r_idx = -1
        for r in range(r_end):
            if rows[r][1] < y_mid:
                r_idx = r
                break
        if r_idx == -1:
            return [], 1.0

    # Per-column overlap. The width of each column is pre-computed once
    # at Table construction (cached on ``table._col_widths_list``), so the
    # hot loop is a single subtraction + division per column. Tie-break:
    # first index with the maximum overlap. ``best_c`` doubles as the
    # "any column hit" flag — it stays ``-1`` iff no column overlapped.
    widths = table._col_widths_list
    best_overlap = -1.0
    best_c = -1
    for cidx, (c_left, c_right) in enumerate(cols):
        if c_left <= t_x1 and c_right >= t_x0:
            left = t_x0 if c_left <= t_x0 else c_left
            right = t_x1 if c_right >= t_x1 else c_right
            # a column of zero width (all the text of the table has no width)
            # has no fraction to compute; text that lies on it covers it
            width = widths[cidx]
            ov = abs(left - right) / width if width else 1.0
            if ov > best_overlap:
                best_overlap = ov
                best_c = cidx
    if best_c == -1:
        text = t.get_text().strip("\n")
        text_range = (t_x0, t_x1)
        col_range = (cols[0][0], cols[-1][1])
        warnings.warn(
            f"{text} {text_range} does not lie in column range {col_range}",
            stacklevel=1,
        )
    c_idx = best_c

    error = calculate_assignment_error(t, table, r_idx, c_idx)

    if split_text:
        return (
            split_textline(
                table, t, direction, flag_size=flag_size, strip_text=strip_text
            ),
            error,
        )
        text = t.get_text().strip("\n")
    if flag_size:
        return [
            (r_idx, c_idx, flag_font_size(t._objs, direction, strip_text=strip_text))
        ], error
    else:
        return [(r_idx, c_idx, text_strip(t.get_text(), strip_text))], error


def calculate_assignment_error(t, table, r_idx, c_idx):
    """
    Calculate the assignment error for the given text object.

    Parameters
    ----------
    t : object
        PDFMiner LTTextLine object.
    table : camelot.core.Table
        The table structure containing rows and columns.
    r_idx : int
        Row index where the text object is located.
    c_idx : int
        Column index where the text object is located.

    Returns
    -------
    float
        The calculated assignment error in ``[0.0, 1.0]``.
    """
    if r_idx < 0 or c_idx < 0:
        return 1.0

    y0_offset, y1_offset, x0_offset, x1_offset = [0] * 4
    if t.y0 > table.rows[r_idx][0]:
        y0_offset = abs(t.y0 - table.rows[r_idx][0])
    if t.y1 < table.rows[r_idx][1]:
        y1_offset = abs(t.y1 - table.rows[r_idx][1])
    if t.x0 < table.cols[c_idx][0]:
        x0_offset = abs(t.x0 - table.cols[c_idx][0])
    if t.x1 > table.cols[c_idx][1]:
        x1_offset = abs(t.x1 - table.cols[c_idx][1])

    x = 1.0 if abs(t.x0 - t.x1) == 0.0 else abs(t.x0 - t.x1)
    y = 1.0 if abs(t.y0 - t.y1) == 0.0 else abs(t.y0 - t.y1)

    charea = x * y
    error = ((x * (y0_offset + y1_offset)) + (y * (x0_offset + x1_offset))) / charea
    return min(error, 1.0)


def compute_accuracy(error_weights):
    """Compute Accuracy.

    Calculates a score based on weights assigned to various
    parameters and their error percentages.

    Parameters
    ----------
    error_weights : list
        Two-dimensional list of the form [[p1, e1], [p2, e2], ...]
        where pn is the weight assigned to list of errors en.
        Sum of pn should be equal to 100.

    Returns
    -------
    score : float

    """
    score_val = 100
    try:
        score = 0.0
        if sum([ew[0] for ew in error_weights]) != score_val:
            raise ValueError("Sum of weights should be equal to 100.")
        for ew in error_weights:
            weight = ew[0] / len(ew[1])
            for error_percentage in ew[1]:
                clamped_error = min(max(error_percentage, 0.0), 1.0)
                score += weight * (1 - clamped_error)
    except ZeroDivisionError:
        score = 0.0
    return min(max(score, 0.0), float(score_val))


def compute_whitespace(d: list[list[str]]) -> float:
    """Calculate the percentage of empty strings in a two-dimensional list.

    Parameters
    ----------
    d : list
        A two-dimensional list (list of lists) containing strings.

    Returns
    -------
    whitespace : float
        Percentage of empty cells.
    """
    # Single pass via builtin sum() + generator expressions: same result,
    # ~10% faster than the old nested-loop accumulator and noticeably easier
    # to read. See PERF 3 in the perf report.
    rows = [row for row in d if isinstance(row, list)]
    total_elements = sum(len(row) for row in rows)
    if total_elements == 0:
        return 0.0
    whitespace = sum(
        1 for row in rows for cell in row if isinstance(cell, str) and not cell.strip()
    )
    return 100 * (whitespace / total_elements)


def get_page_layout(
    page,
    line_overlap=0.5,
    char_margin=1.0,
    line_margin=0.5,
    word_margin=0.1,
    boxes_flow=0.5,
    detect_vertical=True,
    all_texts=True,
):
    """Return a PDFMiner LTPage object and page dimension from a page of a PDF.

    To get the definitions of kwargs, see
    https://pdfminersix.rtfd.io/en/latest/reference/composable.html.

    Parameters
    ----------
    filename : string
        Path to pdf file.
    line_overlap : float
    char_margin : float
    line_margin : float
    word_margin : float
    boxes_flow : float
    detect_vertical : bool
    all_texts : bool

    Returns
    -------
    layout : object
        PDFMiner LTPage object.
    dim : tuple
        Dimension of pdf page in the form (width, height).

    """
    laparams = LAParams(
        line_overlap=line_overlap,
        char_margin=char_margin,
        line_margin=line_margin,
        word_margin=word_margin,
        boxes_flow=boxes_flow,
        detect_vertical=detect_vertical,
        all_texts=all_texts,
    )
    layout = pm.extract_page(page, laparams)
    width = layout.bbox[2]
    height = layout.bbox[3]
    dim = (width, height)
    return layout, dim


def get_char_objects(layout: LTContainer[Any]) -> list[LTChar]:
    """Get charachter objects from a pdf layout.

    Recursively parses pdf layout to get a list of PDFMiner LTChar

    Parameters
    ----------
    layout : object
        PDFMiner LTContainer object.

    Returns
    -------
    result : list
        List of LTChar text objects.

    """
    char = []
    try:
        for _object in layout:
            if isinstance(_object, LTChar):
                char.append(_object)
            elif isinstance(_object, LTContainer):
                child_char = get_char_objects(_object)
                char.extend(child_char)
    except AttributeError:
        pass
    return char


def get_image_char_and_text_objects(
    layout: LTContainer[LTItem],
) -> tuple[
    list[LTImage], list[LTChar], list[LTTextLineHorizontal], list[LTTextLineVertical]
]:
    """Parse a PDF layout to get objects.

    Recursively parses pdf layout to get a list of
    PDFMiner LTImage, LTTextLineHorizontal, LTTextLineVertical objects.

    Parameters
    ----------
    layout : object
        PDFMiner LTContainer object
            ( LTPage, LTTextLineHorizontal, LTTextLineVertical).

    Returns
    -------
    result : tuple
        Include List of LTImage objects, list of LTTextLineHorizontal objects
        and list of LTTextLineVertical objects

    """
    image = []
    char = []
    horizontal_text = []
    vertical_text = []

    try:
        for _object in layout:
            if isinstance(_object, LTImage):
                image.append(_object)
            elif isinstance(_object, LTTextLineHorizontal):
                horizontal_text.append(_object)
            elif isinstance(_object, LTTextLineVertical):
                vertical_text.append(_object)
            if isinstance(_object, LTChar):
                char.append(_object)
            elif isinstance(_object, LTContainer):
                child_image, child_char, child_horizontal_text, child_vertical_text = (
                    get_image_char_and_text_objects(_object)
                )
                image.extend(child_image)
                child_char = get_char_objects(_object)
                char.extend(child_char)
                horizontal_text.extend(child_horizontal_text)
                vertical_text.extend(child_vertical_text)
    except AttributeError:
        pass
    return image, char, horizontal_text, vertical_text

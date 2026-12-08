"""Control-image preprocessors behind one interface.

Every preprocessor takes a PIL image and returns a 3-channel RGB PIL image of the same size,
which is the format ControlNet pipelines expect. The FLUX ControlNet used here was trained on
Canny edges; ``sobel`` and ``grayscale`` are cheap alternatives for comparing control signals.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable

import cv2
import numpy as np
from PIL import Image

Preprocessor = Callable[..., Image.Image]
_PREPROCESSORS: dict[str, Preprocessor] = {}


def register(name: str) -> Callable[[Preprocessor], Preprocessor]:
    def deco(fn: Preprocessor) -> Preprocessor:
        _PREPROCESSORS[name] = fn
        return fn

    return deco


def available_preprocessors() -> list[str]:
    return sorted(_PREPROCESSORS)


def _to_rgb_image(channel: np.ndarray) -> Image.Image:
    return Image.fromarray(np.repeat(channel[:, :, None], 3, axis=2))


@register("canny")
def canny(image: Image.Image, low: int = 100, high: int = 200) -> Image.Image:
    """Canny edge map. Lower thresholds keep more edges."""
    if low < 0 or high < 0 or low > high:
        raise ValueError(f"need 0 <= low <= high, got low={low}, high={high}")
    edges = cv2.Canny(np.array(image.convert("RGB")), low, high)
    return _to_rgb_image(edges)


@register("sobel")
def sobel(image: Image.Image) -> Image.Image:
    """Soft edge map from the Sobel gradient magnitude, scaled to 0-255."""
    gray = np.array(image.convert("L"), dtype=np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(gx, gy)
    peak = float(magnitude.max())
    scaled = magnitude * (255.0 / peak) if peak > 0 else magnitude
    return _to_rgb_image(scaled.astype(np.uint8))


@register("grayscale")
def grayscale(image: Image.Image) -> Image.Image:
    """Plain grayscale copy (a baseline with no edge extraction)."""
    return _to_rgb_image(np.array(image.convert("L")))


def preprocess(image: Image.Image, name: str = "canny", **params) -> Image.Image:
    """Run the named preprocessor.

    Parameters a preprocessor does not take are ignored, so callers can pass one settings
    dict (for example ``low``/``high``) whatever the preprocessor.
    """
    try:
        fn = _PREPROCESSORS[name]
    except KeyError:
        raise ValueError(
            f"unknown preprocessor {name!r}; choose from {available_preprocessors()}"
        ) from None
    accepted = inspect.signature(fn).parameters
    return fn(image, **{k: v for k, v in params.items() if k in accepted})

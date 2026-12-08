import numpy as np
import pytest
from PIL import Image


@pytest.fixture
def square_image() -> Image.Image:
    """64x48 RGB image: black background with a white filled rectangle (clear edges)."""
    arr = np.zeros((48, 64, 3), dtype=np.uint8)
    arr[12:36, 16:48] = 255
    return Image.fromarray(arr)


@pytest.fixture
def two_contrast_image() -> Image.Image:
    """One strong edge (0 -> 255) and one weak edge (0 -> 30)."""
    arr = np.zeros((40, 80, 3), dtype=np.uint8)
    arr[10:30, 5:35] = 255
    arr[10:30, 45:75] = 30
    return Image.fromarray(arr)

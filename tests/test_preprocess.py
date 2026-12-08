import numpy as np
import pytest

from controlnet_basics.preprocess import available_preprocessors, canny, preprocess


def test_canny_shape_and_mode(square_image):
    out = canny(square_image)
    assert out.mode == "RGB"
    assert out.size == square_image.size
    arr = np.array(out)
    assert set(np.unique(arr)) <= {0, 255}
    assert (arr[..., 0] == arr[..., 1]).all() and (arr[..., 1] == arr[..., 2]).all()


def test_canny_finds_rectangle_edges(square_image):
    edges = np.array(canny(square_image))[..., 0]
    assert edges.any()
    assert not edges[0:8, 0:8].any()  # flat corner region has no edges


def test_lower_thresholds_keep_more_edges(two_contrast_image):
    strict = np.array(canny(two_contrast_image, 200, 400))[..., 0]
    loose = np.array(canny(two_contrast_image, 10, 50))[..., 0]
    assert strict[:, :40].any() and not strict[:, 40:].any()  # weak edge dropped
    assert loose[:, 40:].any()  # weak edge kept
    assert np.count_nonzero(loose) > np.count_nonzero(strict)


@pytest.mark.parametrize("low,high", [(-1, 100), (200, 100)])
def test_canny_rejects_bad_thresholds(square_image, low, high):
    with pytest.raises(ValueError):
        canny(square_image, low, high)


def test_canny_accepts_grayscale_input(square_image):
    assert canny(square_image.convert("L")).mode == "RGB"


@pytest.mark.parametrize("name", ["canny", "sobel", "grayscale"])
def test_every_preprocessor_returns_rgb_same_size(square_image, name):
    out = preprocess(square_image, name, low=100, high=200)  # extra params are ignored
    assert out.mode == "RGB" and out.size == square_image.size


def test_registry_lists_preprocessors():
    assert available_preprocessors() == ["canny", "grayscale", "sobel"]


def test_unknown_preprocessor(square_image):
    with pytest.raises(ValueError, match="unknown preprocessor"):
        preprocess(square_image, "depth")

import json
from datetime import datetime
from pathlib import Path

from PIL import Image

from controlnet_basics.io import load_image, make_grid, output_path, save_image, sidecar_path


def test_output_path_timestamped_with_seed():
    p = output_path(None, "outputs", "flux_canny", seed=42, now=datetime(2025, 3, 1, 9, 5, 7))
    assert p == Path("outputs/flux_canny_20250301-090507_seed42.png")


def test_output_path_explicit_and_batch_index():
    assert output_path("a/b.png", "outputs", "x") == Path("a/b.png")
    assert output_path("a/b.png", "outputs", "x", index=3) == Path("a/b_003.png")


def test_save_image_writes_sidecar(tmp_path, square_image):
    path = save_image(square_image, tmp_path / "sub" / "img.png", {"seed": 7, "prompt": "p"})
    assert path.exists()
    record = json.loads(sidecar_path(path).read_text())
    assert record["image"] == "img.png"
    assert record["settings"] == {"seed": 7, "prompt": "p"}
    assert "created" in record and "controlnet_basics_version" in record


def test_save_image_without_settings_has_no_sidecar(tmp_path, square_image):
    path = save_image(square_image, tmp_path / "img.png")
    assert not sidecar_path(path).exists()


def test_load_image_from_path_is_rgb(tmp_path, square_image):
    square_image.convert("L").save(tmp_path / "g.png")
    img = load_image(tmp_path / "g.png")
    assert img.mode == "RGB" and img.size == square_image.size


def test_make_grid_side_by_side(square_image):
    small = Image.new("RGB", (32, 24))
    grid = make_grid([square_image, small, square_image], height=48, gap=8)
    assert grid.size == (64 + 64 + 64 + 2 * 8, 48)

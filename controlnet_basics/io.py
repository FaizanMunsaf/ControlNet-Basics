"""Image loading and saving, with a JSON sidecar so every output can be reproduced."""

from __future__ import annotations

import json
import urllib.request
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from controlnet_basics import __version__


def load_image(source: str | Path, timeout: float = 30.0) -> Image.Image:
    """Open a local path or http(s) URL as an RGB image (EXIF rotation applied)."""
    source = str(source)
    if source.startswith(("http://", "https://")):
        with urllib.request.urlopen(source, timeout=timeout) as resp:  # noqa: S310
            image = Image.open(BytesIO(resp.read()))
    else:
        image = Image.open(source)
    image = ImageOps.exif_transpose(image)
    return image.convert("RGB")


def output_path(
    out: str | Path | None,
    out_dir: str | Path,
    stem: str,
    seed: int | None = None,
    index: int | None = None,
    now: datetime | None = None,
) -> Path:
    """Pick where to save.

    With ``out`` the given path is used (an index suffix is added for batches). Without it the
    name is ``<stem>_<YYYYmmdd-HHMMSS>[_seed<seed>][_<index>].png`` inside ``out_dir``.
    """
    if out is not None:
        path = Path(out)
        if index is not None:
            path = path.with_name(f"{path.stem}_{index:03d}{path.suffix or '.png'}")
        return path
    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    name = f"{stem}_{stamp}"
    if seed is not None:
        name += f"_seed{seed}"
    if index is not None:
        name += f"_{index:03d}"
    return Path(out_dir) / f"{name}.png"


def sidecar_path(image_path: str | Path) -> Path:
    return Path(image_path).with_suffix(".json")


def save_image(
    image: Image.Image, path: str | Path, settings: dict[str, Any] | None = None
) -> Path:
    """Save ``image`` and, if ``settings`` is given, a ``.json`` sidecar next to it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    if settings is not None:
        record = {
            "image": path.name,
            "created": datetime.now().isoformat(timespec="seconds"),
            "controlnet_basics_version": __version__,
            "settings": settings,
        }
        sidecar_path(path).write_text(json.dumps(record, indent=2, default=str) + "\n")
    return path


def make_grid(images: list[Image.Image], height: int = 512, gap: int = 8) -> Image.Image:
    """Place images side by side (e.g. input | control | output), scaled to one height."""
    if not images:
        raise ValueError("make_grid needs at least one image")
    scaled = [
        im.convert("RGB").resize((max(1, round(im.width * height / im.height)), height))
        for im in images
    ]
    width = sum(im.width for im in scaled) + gap * (len(scaled) - 1)
    grid = Image.new("RGB", (width, height), "white")
    x = 0
    for im in scaled:
        grid.paste(im, (x, 0))
        x += im.width + gap
    return grid

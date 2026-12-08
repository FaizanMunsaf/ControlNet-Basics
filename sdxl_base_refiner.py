"""Backward-compatible wrapper: same as ``controlnet-basics sdxl ...``.

SDXL base + refiner ("ensemble of experts"): the base model handles the first, high-noise
part of denoising and hands its latents to the refiner, which finishes the fine detail.
The pipeline code lives in ``controlnet_basics.pipelines``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # run without installing

from controlnet_basics.cli import main as cli_main  # noqa: E402


def main() -> None:
    sys.exit(cli_main(["sdxl", "--out", "output_image.png", *sys.argv[1:]]))


if __name__ == "__main__":
    main()

"""Backward-compatible wrapper: ``python canny_image.py ...`` == ``controlnet-basics canny ...``.

The logic lives in the ``controlnet_basics`` package; this file keeps the old command and the
``make_canny`` / ``DEFAULT_IMAGE`` imports working.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run without installing

from controlnet_basics.cli import main as cli_main  # noqa: E402
from controlnet_basics.config import DEFAULT_IMAGE  # noqa: E402,F401
from controlnet_basics.preprocess import canny as make_canny  # noqa: E402,F401


def main() -> None:
    # Old default output path first; a user-given --out later on the line wins.
    sys.exit(cli_main(["canny", "--out", "test-images/canny_image.png", *sys.argv[1:]]))


if __name__ == "__main__":
    main()

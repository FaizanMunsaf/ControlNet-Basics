"""Backward-compatible wrapper: same as ``controlnet-basics flux-canny ...``.

The pipeline code lives in ``controlnet_basics.pipelines``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run without installing

from controlnet_basics.cli import main as cli_main  # noqa: E402
from controlnet_basics.config import DEFAULT_FLUX_PROMPT as DEFAULT_PROMPT  # noqa: E402,F401


def main() -> None:
    sys.exit(cli_main(["flux-canny", "--out", "flux_canny_output.png", *sys.argv[1:]]))


if __name__ == "__main__":
    main()

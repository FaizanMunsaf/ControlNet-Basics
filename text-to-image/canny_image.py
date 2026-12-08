"""Turn any image into a Canny edge map (the control image ControlNet uses)."""
from __future__ import annotations

import argparse

import cv2
import numpy as np
from diffusers.utils import load_image
from PIL import Image

DEFAULT_IMAGE = (
    "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/"
    "diffusers/non-enhanced-prompt.png"
)


def make_canny(image: Image.Image, low: int = 100, high: int = 200) -> Image.Image:
    """Return a 3-channel Canny edge image. Lower thresholds keep more edges."""
    edges = cv2.Canny(np.array(image), low, high)[:, :, None]
    return Image.fromarray(np.concatenate([edges, edges, edges], axis=2))


def main() -> None:
    ap = argparse.ArgumentParser(description="Create a Canny edge map")
    ap.add_argument("--image", default=DEFAULT_IMAGE, help="Local path or URL")
    ap.add_argument("--low", type=int, default=100, help="Lower Canny threshold")
    ap.add_argument("--high", type=int, default=200, help="Upper Canny threshold")
    ap.add_argument("--out", default="test-images/canny_image.png")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    canny = make_canny(load_image(args.image), args.low, args.high)
    canny.save(args.out)
    print(f"Saved {args.out}")
    if args.show:
        canny.show()


if __name__ == "__main__":
    main()

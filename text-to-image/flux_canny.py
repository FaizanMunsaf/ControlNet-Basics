"""FLUX.1-dev + Canny ControlNet: generate an image that follows the edges of a reference image."""
from __future__ import annotations

import argparse

import torch
from diffusers import FluxControlNetModel, FluxControlNetPipeline
from diffusers.utils import load_image

from canny_image import DEFAULT_IMAGE, make_canny

DEFAULT_PROMPT = (
    "A photorealistic overhead image of a cat reclining sideways in a flamingo pool floatie "
    "holding a margarita. The cat is floating leisurely in the pool and completely relaxed and happy."
)


def main() -> None:
    ap = argparse.ArgumentParser(description="FLUX Canny ControlNet generation")
    ap.add_argument("--image", default=DEFAULT_IMAGE, help="Reference image (path or URL)")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--scale", type=float, default=0.5,
                    help="controlnet_conditioning_scale: how strictly to follow the edges (0-1)")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--guidance", type=float, default=3.5)
    ap.add_argument("--low", type=int, default=100)
    ap.add_argument("--high", type=int, default=200)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", default="flux_canny_output.png")
    ap.add_argument("--cpu-offload", action="store_true", help="Lower VRAM use (slower)")
    args = ap.parse_args()

    control_image = make_canny(load_image(args.image), args.low, args.high)

    controlnet = FluxControlNetModel.from_pretrained(
        "InstantX/FLUX.1-dev-Controlnet-Canny", torch_dtype=torch.bfloat16
    )
    pipe = FluxControlNetPipeline.from_pretrained(
        "black-forest-labs/FLUX.1-dev", controlnet=controlnet, torch_dtype=torch.bfloat16
    )
    if args.cpu_offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")

    generator = torch.Generator("cpu").manual_seed(args.seed) if args.seed is not None else None
    image = pipe(
        args.prompt,
        control_image=control_image,
        controlnet_conditioning_scale=args.scale,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        generator=generator,
    ).images[0]
    image.save(args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()

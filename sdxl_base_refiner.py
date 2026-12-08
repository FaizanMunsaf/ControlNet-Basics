"""SDXL text-to-image with the base + refiner "ensemble of experts" setup.

The base model handles the first part of denoising (high noise) and passes latents
to the refiner, which finishes the last steps and adds fine detail.
"""
from __future__ import annotations

import argparse

import torch
from diffusers import DiffusionPipeline


def main() -> None:
    ap = argparse.ArgumentParser(description="SDXL base + refiner generation")
    ap.add_argument("--prompt", default="A majestic lion jumping from a big stone at night")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--high-noise-frac", type=float, default=0.8,
                    help="Share of steps done by the base model before the refiner takes over")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", default="output_image.png")
    ap.add_argument("--xformers", action="store_true", help="Use xformers attention if installed")
    args = ap.parse_args()

    kw = dict(torch_dtype=torch.float16, variant="fp16", use_safetensors=True)
    base = DiffusionPipeline.from_pretrained("stabilityai/stable-diffusion-xl-base-1.0", **kw).to("cuda")
    refiner = DiffusionPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-refiner-1.0",
        text_encoder_2=base.text_encoder_2, vae=base.vae, **kw,
    ).to("cuda")
    for pipe in (base, refiner):
        pipe.enable_attention_slicing()
        if args.xformers:
            pipe.enable_xformers_memory_efficient_attention()

    generator = torch.Generator("cuda").manual_seed(args.seed) if args.seed is not None else None
    latents = base(prompt=args.prompt, num_inference_steps=args.steps,
                   denoising_end=args.high_noise_frac, output_type="latent",
                   generator=generator).images
    image = refiner(prompt=args.prompt, num_inference_steps=args.steps,
                    denoising_start=args.high_noise_frac, image=latents,
                    generator=generator).images[0]
    image.save(args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()

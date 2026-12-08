"""Pipeline registry: ``load_pipeline(name, runtime)`` returns an object with ``generate()``.

torch and diffusers are imported inside the loaders, so importing this module (and running
``--help`` or the tests) works on a machine without them.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

from PIL import Image

from controlnet_basics.config import FluxCannyConfig, GenerationConfig, RuntimeConfig, SDXLConfig

FLUX_BASE_MODEL = "black-forest-labs/FLUX.1-dev"
FLUX_CANNY_CONTROLNET = "InstantX/FLUX.1-dev-Controlnet-Canny"
SDXL_BASE_MODEL = "stabilityai/stable-diffusion-xl-base-1.0"
SDXL_REFINER_MODEL = "stabilityai/stable-diffusion-xl-refiner-1.0"


class Pipeline(Protocol):
    name: str

    def generate(
        self, cfg: GenerationConfig, control_image: Image.Image | None = None
    ) -> list[Image.Image]: ...


_REGISTRY: dict[str, Callable[[RuntimeConfig], Pipeline]] = {}


def register(name: str):
    def deco(factory):
        _REGISTRY[name] = factory
        factory.name = name
        return factory

    return deco


def available_pipelines() -> list[str]:
    return sorted(_REGISTRY)


def load_pipeline(name: str, runtime: RuntimeConfig | None = None) -> Pipeline:
    """Build the named pipeline (downloads weights on first use)."""
    try:
        factory = _REGISTRY[name]
    except KeyError:
        raise ValueError(
            f"unknown pipeline {name!r}; choose from {available_pipelines()}"
        ) from None
    return factory(runtime or RuntimeConfig())


# ---- device and memory helpers ------------------------------------------------------------


def resolve_device(preference: str = "auto") -> str:
    """'auto' picks cuda, then Apple mps, then cpu."""
    if preference != "auto":
        return preference
    import torch

    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def resolve_dtype(runtime: RuntimeConfig, device: str, default: str) -> Any:
    """Explicit dtype wins; otherwise the pipeline default, or float32 on CPU."""
    import torch

    name = runtime.dtype or ("float32" if device == "cpu" else default)
    return getattr(torch, name)


def apply_memory_options(pipe: Any, runtime: RuntimeConfig, device: str) -> Any:
    if runtime.cpu_offload:
        pipe.enable_model_cpu_offload()  # moves each sub-model to the GPU only while it runs
    else:
        pipe.to(device)
    if runtime.attention_slicing:
        pipe.enable_attention_slicing()
    if runtime.xformers:
        pipe.enable_xformers_memory_efficient_attention()
    return pipe


def make_generator(seed: int | None, device: str) -> Any:
    if seed is None:
        return None
    import torch

    return torch.Generator("cpu" if device == "mps" else device).manual_seed(seed)


def _size_kwargs(cfg: GenerationConfig) -> dict[str, int]:
    return {k: v for k, v in (("width", cfg.width), ("height", cfg.height)) if v is not None}


# ---- pipelines ----------------------------------------------------------------------------


@register("flux-canny")
class FluxCannyPipeline:
    """FLUX.1-dev guided by a Canny edge map through the InstantX ControlNet."""

    def __init__(self, runtime: RuntimeConfig) -> None:
        from diffusers import FluxControlNetModel, FluxControlNetPipeline

        self.runtime = runtime
        self.device = resolve_device(runtime.device)
        dtype = resolve_dtype(runtime, self.device, "bfloat16")
        controlnet = FluxControlNetModel.from_pretrained(FLUX_CANNY_CONTROLNET, torch_dtype=dtype)
        self.pipe = FluxControlNetPipeline.from_pretrained(
            FLUX_BASE_MODEL, controlnet=controlnet, torch_dtype=dtype
        )
        apply_memory_options(self.pipe, runtime, self.device)

    def generate(
        self, cfg: FluxCannyConfig, control_image: Image.Image | None = None
    ) -> list[Image.Image]:
        if control_image is None:
            raise ValueError("flux-canny needs a control_image")
        kwargs: dict[str, Any] = dict(
            prompt=cfg.prompt,
            control_image=control_image,
            controlnet_conditioning_scale=cfg.control_scale,
            num_inference_steps=cfg.steps,
            generator=make_generator(cfg.seed, "cpu"),
            **_size_kwargs(cfg),
        )
        if cfg.guidance is not None:
            kwargs["guidance_scale"] = cfg.guidance
        return list(self.pipe(**kwargs).images)


@register("sdxl-refiner")
class SDXLRefinerPipeline:
    """SDXL base denoises the noisy first part, the refiner finishes the fine detail."""

    def __init__(self, runtime: RuntimeConfig) -> None:
        import torch
        from diffusers import DiffusionPipeline

        self.runtime = runtime
        self.device = resolve_device(runtime.device)
        dtype = resolve_dtype(runtime, self.device, "float16")
        kw: dict[str, Any] = dict(torch_dtype=dtype, use_safetensors=True)
        if dtype is torch.float16:
            kw["variant"] = "fp16"
        self.base = DiffusionPipeline.from_pretrained(SDXL_BASE_MODEL, **kw)
        self.refiner = DiffusionPipeline.from_pretrained(
            SDXL_REFINER_MODEL,
            text_encoder_2=self.base.text_encoder_2,  # shared to save memory
            vae=self.base.vae,
            **kw,
        )
        for pipe in (self.base, self.refiner):
            apply_memory_options(pipe, runtime, self.device)

    def generate(
        self, cfg: SDXLConfig, control_image: Image.Image | None = None
    ) -> list[Image.Image]:
        common: dict[str, Any] = dict(
            prompt=cfg.prompt,
            num_inference_steps=cfg.steps,
            generator=make_generator(cfg.seed, self.device),
        )
        if cfg.negative_prompt:
            common["negative_prompt"] = cfg.negative_prompt
        if cfg.guidance is not None:
            common["guidance_scale"] = cfg.guidance
        latents = self.base(
            **common, **_size_kwargs(cfg), denoising_end=cfg.high_noise_frac, output_type="latent"
        ).images
        return list(
            self.refiner(**common, denoising_start=cfg.high_noise_frac, image=latents).images
        )

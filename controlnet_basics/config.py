"""Settings for each command, as plain dataclasses.

Precedence when the CLI builds a config: dataclass defaults < YAML file < command-line flags.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

DEFAULT_IMAGE = (
    "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/"
    "diffusers/non-enhanced-prompt.png"
)
DEFAULT_FLUX_PROMPT = (
    "A photorealistic overhead image of a cat reclining sideways in a flamingo pool floatie "
    "holding a margarita. The cat is floating leisurely in the pool and completely relaxed "
    "and happy."
)
DEFAULT_SDXL_PROMPT = "A majestic lion jumping from a big stone at night"

DTYPES = ("float32", "float16", "bfloat16")


@dataclass
class RuntimeConfig:
    """Where and how the model runs."""

    device: str = "auto"  # auto | cuda | mps | cpu
    dtype: str | None = None  # None = pipeline default (bf16 for FLUX, fp16 for SDXL; fp32 on CPU)
    cpu_offload: bool = False  # lower VRAM use, slower
    attention_slicing: bool = False
    xformers: bool = False  # needs the optional xformers package

    def __post_init__(self) -> None:
        if self.device not in ("auto", "cuda", "mps", "cpu") and not self.device.startswith(
            "cuda:"
        ):
            raise ValueError(f"unknown device {self.device!r}")
        if self.dtype is not None and self.dtype not in DTYPES:
            raise ValueError(f"dtype must be one of {DTYPES}, got {self.dtype!r}")


@dataclass
class CannyConfig:
    """Settings for turning an image into a control image."""

    image: str = DEFAULT_IMAGE
    preprocessor: str = "canny"
    low: int = 100  # lower Canny threshold: lower keeps more edges
    high: int = 200  # upper Canny threshold

    def __post_init__(self) -> None:
        if self.low < 0 or self.high < 0:
            raise ValueError("Canny thresholds must be >= 0")
        if self.low > self.high:
            raise ValueError(f"low threshold ({self.low}) must be <= high ({self.high})")


@dataclass
class GenerationConfig:
    """Settings shared by every text-to-image pipeline."""

    prompt: str = ""
    steps: int = 50
    guidance: float | None = None  # None = the pipeline's own default
    seed: int | None = None  # None = a random seed is picked and recorded in the sidecar
    width: int | None = None  # None = model default (1024 for FLUX.1-dev and SDXL)
    height: int | None = None
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)

    def __post_init__(self) -> None:
        if self.steps < 1:
            raise ValueError("steps must be >= 1")
        for name in ("width", "height"):
            value = getattr(self, name)
            if value is not None and (value <= 0 or value % 8):
                raise ValueError(f"{name} must be a positive multiple of 8, got {value}")


@dataclass
class FluxCannyConfig(CannyConfig, GenerationConfig):
    """FLUX.1-dev + Canny ControlNet."""

    prompt: str = DEFAULT_FLUX_PROMPT
    steps: int = 50
    guidance: float | None = 3.5
    control_scale: float = 0.5  # controlnet_conditioning_scale: how strictly edges are followed

    def __post_init__(self) -> None:
        GenerationConfig.__post_init__(self)
        CannyConfig.__post_init__(self)
        if self.control_scale < 0:
            raise ValueError("control_scale must be >= 0")


@dataclass
class SDXLConfig(GenerationConfig):
    """SDXL base + refiner ("ensemble of experts")."""

    prompt: str = DEFAULT_SDXL_PROMPT
    negative_prompt: str | None = None
    steps: int = 40
    high_noise_frac: float = 0.8  # share of steps done by the base before the refiner
    runtime: RuntimeConfig = field(default_factory=lambda: RuntimeConfig(attention_slicing=True))

    def __post_init__(self) -> None:
        super().__post_init__()
        if not 0.0 < self.high_noise_frac < 1.0:
            raise ValueError("high_noise_frac must be between 0 and 1")


C = TypeVar("C")
_RUNTIME_FIELDS = {f.name for f in dataclasses.fields(RuntimeConfig)}


def update_config(cfg: C, data: dict[str, Any]) -> C:
    """Return a copy of ``cfg`` with ``data`` applied.

    Runtime settings can be given nested (``{"runtime": {"cpu_offload": True}}``) or flat
    (``{"cpu_offload": True}``). Unknown keys raise ``ValueError`` so typos are not silent.
    """
    data = dict(data)
    runtime_updates = dict(data.pop("runtime", None) or {})
    for key in list(data):
        if key in _RUNTIME_FIELDS:
            runtime_updates[key] = data.pop(key)

    allowed = {f.name for f in dataclasses.fields(cfg)} - {"runtime"}
    unknown = set(data) - allowed
    bad_runtime = set(runtime_updates) - _RUNTIME_FIELDS
    if unknown or bad_runtime:
        raise ValueError(
            f"unknown setting(s) for {type(cfg).__name__}: {sorted(unknown | bad_runtime)}; "
            f"allowed: {sorted(allowed | _RUNTIME_FIELDS)}"
        )

    if runtime_updates and hasattr(cfg, "runtime"):
        data["runtime"] = dataclasses.replace(cfg.runtime, **runtime_updates)
    return dataclasses.replace(cfg, **data)


def build_config(cls: type[C], *layers: dict[str, Any] | None) -> C:
    """Start from ``cls()`` defaults and apply each layer in order (later wins)."""
    cfg = cls()
    for layer in layers:
        if layer:
            cfg = update_config(cfg, layer)
    return cfg


def load_config_file(path: str | Path) -> dict[str, Any]:
    """Read a YAML (or JSON, which is valid YAML) settings file into a dict."""
    import yaml

    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping of settings at the top level")
    return data


def to_dict(cfg: Any) -> dict[str, Any]:
    """Plain-dict view of a config (used for the JSON sidecar)."""
    return dataclasses.asdict(cfg)

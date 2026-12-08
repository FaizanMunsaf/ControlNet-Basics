"""Command-line entry point: ``controlnet-basics`` or ``python -m controlnet_basics``.

Flow per command: parse flags -> build config (defaults < --config YAML < flags) ->
load + preprocess the reference image -> load pipeline from the registry -> generate ->
save image + JSON sidecar (+ optional input | control | output grid).
"""

from __future__ import annotations

import argparse
import dataclasses
import secrets
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from controlnet_basics import __version__
from controlnet_basics.config import (
    DTYPES,
    CannyConfig,
    FluxCannyConfig,
    SDXLConfig,
    build_config,
    load_config_file,
    to_dict,
)
from controlnet_basics.io import load_image, make_grid, output_path, save_image
from controlnet_basics.pipelines import load_pipeline
from controlnet_basics.preprocess import available_preprocessors, preprocess

# Flags that control where files go; everything else maps onto a config field.
_OUTPUT_KEYS = ("out", "out_dir", "grid", "show", "prompts_file", "config")


def _default(cls: type, name: str) -> Any:
    return getattr(cls(), name)


def _add_image_args(p: argparse.ArgumentParser, cls: type) -> None:
    p.add_argument("--image", help="Reference image, local path or URL (default: a sample URL)")
    p.add_argument(
        "--preprocessor",
        choices=available_preprocessors(),
        help=f"Control image type (default: {_default(cls, 'preprocessor')})",
    )
    p.add_argument(
        "--low", type=int, help=f"Lower Canny threshold (default: {_default(cls, 'low')})"
    )
    p.add_argument(
        "--high", type=int, help=f"Upper Canny threshold (default: {_default(cls, 'high')})"
    )


def _add_generation_args(p: argparse.ArgumentParser, cls: type) -> None:
    p.add_argument("--config", help="YAML file with settings (flags override it)")
    p.add_argument("--prompt", help="Text prompt")
    p.add_argument("--prompts-file", help="Text file, one prompt per line (# comments skipped)")
    p.add_argument("--steps", type=int, help=f"Denoising steps (default: {_default(cls, 'steps')})")
    p.add_argument(
        "--guidance",
        type=float,
        help=f"Guidance scale (default: {_default(cls, 'guidance') or 'pipeline default'})",
    )
    p.add_argument("--seed", type=int, help="Random seed (default: random, saved in the sidecar)")
    p.add_argument("--width", type=int, help="Output width, multiple of 8 (default: model default)")
    p.add_argument(
        "--height", type=int, help="Output height, multiple of 8 (default: model default)"
    )
    p.add_argument("--out", help="Exact output path (default: timestamped name in --out-dir)")
    p.add_argument("--out-dir", help="Folder for timestamped outputs (default: outputs)")
    rt = p.add_argument_group("runtime")
    rt.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], help="default: auto")
    rt.add_argument("--dtype", choices=DTYPES, help="default: bfloat16 (FLUX) / float16 (SDXL)")
    rt.add_argument("--cpu-offload", action="store_true", help="Lower VRAM use (slower)")
    rt.add_argument("--xformers", action="store_true", help="Use xformers attention if installed")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="controlnet-basics",
        description="Canny ControlNet with FLUX.1-dev, and SDXL base + refiner.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    suppress = dict(argument_default=argparse.SUPPRESS)

    p = sub.add_parser("canny", help="Make a control image (Canny edge map by default)", **suppress)
    _add_image_args(p, CannyConfig)
    p.add_argument("--config", help="YAML file with settings (flags override it)")
    p.add_argument("--out", help="Output path (default: timestamped name in --out-dir)")
    p.add_argument("--out-dir", help="Folder for timestamped outputs (default: outputs)")
    p.add_argument("--show", action="store_true", help="Open the result in an image viewer")
    p.set_defaults(handler=run_canny)

    p = sub.add_parser("flux-canny", help="FLUX.1-dev + Canny ControlNet generation", **suppress)
    _add_image_args(p, FluxCannyConfig)
    _add_generation_args(p, FluxCannyConfig)
    p.add_argument(
        "--scale",
        dest="control_scale",
        type=float,
        help="controlnet_conditioning_scale: how strictly to follow the edges, 0-1 "
        f"(default: {_default(FluxCannyConfig, 'control_scale')})",
    )
    p.add_argument("--attention-slicing", action="store_true", help="Lower memory, a bit slower")
    p.add_argument("--grid", action="store_true", help="Also save an input | control | output grid")
    p.set_defaults(handler=run_flux_canny)

    p = sub.add_parser("sdxl", help="SDXL base + refiner text-to-image", **suppress)
    _add_generation_args(p, SDXLConfig)
    p.add_argument("--negative-prompt", help="What to keep out of the image")
    p.add_argument(
        "--high-noise-frac",
        type=float,
        help="Share of steps done by the base model before the refiner takes over "
        f"(default: {_default(SDXLConfig, 'high_noise_frac')})",
    )
    p.add_argument(
        "--no-attention-slicing",
        dest="attention_slicing",
        action="store_false",
        help="Turn off attention slicing (on by default for SDXL)",
    )
    p.set_defaults(handler=run_sdxl)
    return parser


def split_args(ns: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split parsed flags into (output options, config overrides)."""
    values = {k: v for k, v in vars(ns).items() if k not in ("command", "handler")}
    options = {k: values.pop(k) for k in _OUTPUT_KEYS if k in values}
    return options, values


def config_from_args(cls: type, ns: argparse.Namespace) -> tuple[Any, dict[str, Any]]:
    options, overrides = split_args(ns)
    file_data = load_config_file(options["config"]) if options.get("config") else None
    return build_config(cls, file_data, overrides), options


def read_prompts(path: str | Path) -> list[str]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    prompts = [ln.strip() for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]
    if not prompts:
        raise ValueError(f"{path}: no prompts found")
    return prompts


def _with_seed(cfg: Any) -> Any:
    """Fix a seed up front so the sidecar always records one."""
    return cfg if cfg.seed is not None else dataclasses.replace(cfg, seed=secrets.randbelow(2**31))


# ---- command handlers ---------------------------------------------------------------------


def run_canny(ns: argparse.Namespace) -> int:
    cfg, opts = config_from_args(CannyConfig, ns)
    control = preprocess(load_image(cfg.image), cfg.preprocessor, low=cfg.low, high=cfg.high)
    path = output_path(opts.get("out"), opts.get("out_dir", "outputs"), cfg.preprocessor)
    save_image(control, path, {"command": "canny", **to_dict(cfg)})
    print(f"Saved {path}")
    if opts.get("show"):
        control.show()
    return 0


def _generate_all(
    pipeline_name: str, stem: str, cfg: Any, opts: dict[str, Any], source=None, control=None
) -> list[Path]:
    prompts = read_prompts(opts["prompts_file"]) if opts.get("prompts_file") else [cfg.prompt]
    pipe = load_pipeline(pipeline_name, cfg.runtime)
    saved: list[Path] = []
    for i, prompt in enumerate(prompts):
        run_cfg = _with_seed(dataclasses.replace(cfg, prompt=prompt))
        images = pipe.generate(run_cfg, control_image=control)
        for j, image in enumerate(images):
            index = i * len(images) + j if len(prompts) * len(images) > 1 else None
            path = output_path(
                opts.get("out"), opts.get("out_dir", "outputs"), stem, run_cfg.seed, index
            )
            save_image(image, path, {"command": pipeline_name, **to_dict(run_cfg)})
            print(f"Saved {path}")
            saved.append(path)
            if opts.get("grid") and source is not None and control is not None:
                grid_path = path.with_name(f"{path.stem}_grid.png")
                make_grid([source, control, image]).save(grid_path)
                print(f"Saved {grid_path}")
    return saved


def run_flux_canny(ns: argparse.Namespace) -> int:
    cfg, opts = config_from_args(FluxCannyConfig, ns)
    source = load_image(cfg.image)
    control = preprocess(source, cfg.preprocessor, low=cfg.low, high=cfg.high)
    _generate_all("flux-canny", "flux_canny", cfg, opts, source=source, control=control)
    return 0


def run_sdxl(ns: argparse.Namespace) -> int:
    cfg, opts = config_from_args(SDXLConfig, ns)
    _generate_all("sdxl-refiner", "sdxl", cfg, opts)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    ns = parser.parse_args(argv)
    try:
        return ns.handler(ns)
    except (ValueError, FileNotFoundError) as exc:
        parser.exit(2, f"controlnet-basics: error: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())

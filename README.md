# ControlNet Basics: SDXL and FLUX Canny ControlNet

A small, readable Python package (with a CLI) for learning how **ControlNet** steers diffusion models: turn a reference image into a Canny edge map, then generate a new image that keeps those edges with **FLUX.1-dev + Canny ControlNet**. Also includes **SDXL base + refiner** text-to-image.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Diffusers](https://img.shields.io/badge/🤗_Diffusers-FFD21E)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)

## How it works

```mermaid
flowchart LR
    A[Reference image] --> B[Canny edge map<br/>OpenCV]
    B --> C[FLUX Canny ControlNet]
    P[Text prompt] --> D[FLUX.1-dev]
    C --> D
    D --> E[New image that follows the edges]
```

ControlNet adds a second input to the diffusion model. Here that input is an edge map, so the layout and outlines come from the reference image while the prompt decides style and content. `--scale` sets how strictly the edges are followed.

| Edge map produced by the `canny` command |
|---|
| <img src="text-to-image/test-images/canny_image.png" width="420"> |

Canny vs segmentation as a control signal (study note):

<img src="text-to-image/read_material/canny_image%20vs%20segmentation_image.png" width="640">

## Code flow

```mermaid
flowchart LR
    CLI["cli.py<br/>controlnet-basics COMMAND"] --> CFG["config.py<br/>defaults, then YAML, then flags"]
    CFG --> IMG["io.load_image<br/>path or URL"]
    IMG --> PRE["preprocess.py<br/>canny / sobel / grayscale"]
    CFG --> REG["pipelines.py registry<br/>load_pipeline(name)"]
    REG --> FLUX["flux-canny<br/>FLUX.1-dev + Canny ControlNet"]
    REG --> SDXL["sdxl-refiner<br/>SDXL base + refiner"]
    PRE --> FLUX
    FLUX --> GEN["generate()"]
    SDXL --> GEN
    GEN --> OUT["io.save_image<br/>PNG + JSON sidecar"]
    GEN --> GRID["optional grid<br/>input | control | output"]
```

1. **CLI** (`cli.py`) parses the subcommand. Only flags you actually pass override the config.
2. **Config** (`config.py`) is a dataclass per command. Settings come from the defaults, then an optional `--config` YAML file, then flags. Unknown keys and bad values (for example `low > high`) fail early with a clear message.
3. **Preprocess** (`preprocess.py`) turns the reference image into a 3-channel control image. All preprocessors share one interface: `preprocess(image, name, **params)`.
4. **Pipeline registry** (`pipelines.py`) maps a name to a loader. It picks the device (CUDA, then Apple MPS, then CPU) and dtype, and applies memory options (CPU offload, attention slicing, xformers). torch and diffusers are imported only here, when a model is loaded, so `--help` and the tests run without them.
5. **Outputs** (`io.py`) are saved with a timestamped, seeded file name and a `.json` sidecar holding every setting used, so a result can be reproduced. A seed is always picked and recorded, even when you do not pass `--seed`.

## Project structure

```text
ControlNet-Basics/
├── controlnet_basics/
│   ├── cli.py            # entry point and subcommands
│   ├── config.py         # settings dataclasses, YAML loading, overrides
│   ├── preprocess.py     # control-image preprocessors (canny, sobel, grayscale)
│   ├── pipelines.py      # pipeline registry, device/dtype/memory options, generate()
│   ├── io.py             # load image (path/URL), save + JSON sidecar, grid
│   └── __main__.py       # python -m controlnet_basics
├── examples/             # sample YAML configs and a prompts file
├── tests/                # pytest, CPU only, diffusers/torch mocked
├── text-to-image/
│   ├── canny_image.py    # old command, now a thin wrapper over the package
│   ├── flux_canny.py     # old command, now a thin wrapper over the package
│   ├── test-images/
│   └── read_material/
├── sdxl_base_refiner.py  # old command, now a thin wrapper over the package
├── pyproject.toml
└── requirements.txt
```

| Command | What it does |
|---|---|
| `controlnet-basics canny` | Image (path or URL) to a 3-channel control image; Canny by default with tunable thresholds, or `--preprocessor sobel / grayscale` for comparison |
| `controlnet-basics flux-canny` | FLUX.1-dev + `InstantX/FLUX.1-dev-Controlnet-Canny`: prompt + edge map to image |
| `controlnet-basics sdxl` | SDXL base + refiner ("ensemble of experts"): base denoises the first 80% of steps, the refiner finishes the detail |

The FLUX ControlNet used here was trained on Canny edges; the other preprocessors are there to compare control signals, not tuned for it.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[gen]"      # package + torch/diffusers (or: pip install -r requirements.txt)
huggingface-cli login        # FLUX.1-dev is a gated model: accept its license on Hugging Face first
```

A CUDA GPU is needed for generation. FLUX.1-dev is large; use `--cpu-offload` on smaller GPUs. `pip install -e ".[dev]"` alone is enough for the `canny` command and the tests.

## Usage

```bash
# control image only (no GPU needed)
controlnet-basics canny --image my_photo.jpg --low 100 --high 200 --out edges.png

# FLUX + Canny ControlNet, plus an input | control | output grid
controlnet-basics flux-canny --image my_photo.jpg --prompt "a watercolor city street at dusk" \
    --scale 0.6 --seed 42 --grid

# same, settings from a file (flags still override it), one run per prompt in the text file
controlnet-basics flux-canny --config examples/flux_canny.yaml --prompts-file examples/prompts.txt

# SDXL base + refiner
controlnet-basics sdxl --prompt "A majestic lion jumping from a big stone at night" --steps 40 --seed 42
```

`python -m controlnet_basics ...` works the same way. Without `--out`, files go to `outputs/` as `<command>_<date-time>_seed<seed>.png` with a matching `.json` sidecar.

Key options: `--scale` (edge strength, 0 to 1), `--steps`, `--guidance`, `--seed` (reproducible output), `--low/--high` (Canny thresholds), `--width/--height`, `--negative-prompt` (SDXL), `--device`, `--dtype`, `--cpu-offload`, `--xformers`. Run `controlnet-basics <command> --help` for all of them.

The original script commands still work and call the package:

```bash
cd text-to-image
python canny_image.py --image my_photo.jpg --low 100 --high 200 --out test-images/canny_image.png
python flux_canny.py --image my_photo.jpg --prompt "a watercolor city street at dusk" --scale 0.6 --seed 42
cd ..
python sdxl_base_refiner.py --prompt "A majestic lion jumping from a big stone at night" --steps 40 --seed 42
```

## Tests

```bash
pip install -e ".[dev]"
ruff check . && pytest
```

The tests run on CPU and never download a model: torch and diffusers are replaced with mocks, so they check the code flow (config, preprocessing, CLI, sidecars, registry wiring), not image quality. CI runs the same on every push.

## Status

Personal learning project (2025) for understanding ControlNet conditioning. Model licenses apply: FLUX.1-dev (non-commercial license), SDXL (CreativeML Open RAIL++-M).

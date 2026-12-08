# ControlNet Basics: SDXL and FLUX Canny ControlNet

Small, readable scripts for learning how **ControlNet** steers diffusion models: turn a reference image into a Canny edge map, then generate a new image that keeps those edges with **FLUX.1-dev + Canny ControlNet**. Also includes **SDXL base + refiner** text-to-image.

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

| Edge map produced by `canny_image.py` |
|---|
| <img src="text-to-image/test-images/canny_image.png" width="420"> |

Canny vs segmentation as a control signal (study note):

<img src="text-to-image/read_material/canny_image%20vs%20segmentation_image.png" width="640">

## Scripts

| Script | What it does |
|---|---|
| `text-to-image/canny_image.py` | Image (path or URL) to a 3-channel Canny edge map; tunable thresholds |
| `text-to-image/flux_canny.py` | FLUX.1-dev + `InstantX/FLUX.1-dev-Controlnet-Canny`: prompt + edge map to image |
| `sdxl_base_refiner.py` | SDXL base + refiner ("ensemble of experts"): base denoises the first 80% of steps, the refiner finishes the detail |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
huggingface-cli login   # FLUX.1-dev is a gated model: accept its license on Hugging Face first
```

A CUDA GPU is needed for generation. FLUX.1-dev is large; use `--cpu-offload` on smaller GPUs.

## Usage

```bash
cd text-to-image
python canny_image.py --image my_photo.jpg --low 100 --high 200 --out test-images/canny_image.png
python flux_canny.py --image my_photo.jpg --prompt "a watercolor city street at dusk" --scale 0.6 --seed 42
cd ..
python sdxl_base_refiner.py --prompt "A majestic lion jumping from a big stone at night" --steps 40 --seed 42
```

Key options: `--scale` (edge strength, 0 to 1), `--steps`, `--guidance`, `--seed` (reproducible output), `--low/--high` (Canny thresholds).

## Status

Personal learning project (2025) for understanding ControlNet conditioning. Model licenses apply: FLUX.1-dev (non-commercial license), SDXL (CreativeML Open RAIL++-M).

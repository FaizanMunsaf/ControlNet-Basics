"""ControlNet Basics: Canny-conditioned FLUX and SDXL base + refiner, as a small package.

Code flow: CLI -> config -> preprocess -> pipeline registry -> generate -> outputs.
Heavy libraries (torch, diffusers) are imported only when a pipeline is loaded.
"""

__version__ = "0.2.0"

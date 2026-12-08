"""Registry tests with torch and diffusers replaced by fakes: no GPU, no downloads."""

import sys
import types
from unittest import mock

import pytest
from PIL import Image

from controlnet_basics import pipelines
from controlnet_basics.config import FluxCannyConfig, RuntimeConfig, SDXLConfig


@pytest.fixture
def fake_libs(monkeypatch):
    torch = types.ModuleType("torch")
    torch.float32, torch.float16, torch.bfloat16 = "float32", "float16", "bfloat16"
    torch.cuda = mock.Mock(is_available=mock.Mock(return_value=False))
    torch.backends = types.SimpleNamespace(
        mps=mock.Mock(is_available=mock.Mock(return_value=False))
    )
    torch.Generator = mock.Mock(name="Generator")

    result = types.SimpleNamespace(images=[Image.new("RGB", (8, 8))])
    diffusers = types.ModuleType("diffusers")
    diffusers.FluxControlNetModel = mock.Mock()
    diffusers.FluxControlNetPipeline = mock.Mock()
    diffusers.FluxControlNetPipeline.from_pretrained.return_value.return_value = result
    diffusers.DiffusionPipeline = mock.Mock()
    diffusers.DiffusionPipeline.from_pretrained.return_value.return_value = result

    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "diffusers", diffusers)
    return types.SimpleNamespace(torch=torch, diffusers=diffusers)


def test_registry_names():
    assert pipelines.available_pipelines() == ["flux-canny", "sdxl-refiner"]


def test_unknown_pipeline():
    with pytest.raises(ValueError, match="unknown pipeline"):
        pipelines.load_pipeline("sd15-depth")


def test_resolve_device_and_dtype(fake_libs):
    assert pipelines.resolve_device("auto") == "cpu"
    fake_libs.torch.cuda.is_available.return_value = True
    assert pipelines.resolve_device("auto") == "cuda"
    assert pipelines.resolve_device("mps") == "mps"
    assert pipelines.resolve_dtype(RuntimeConfig(), "cuda", "bfloat16") == "bfloat16"
    assert pipelines.resolve_dtype(RuntimeConfig(), "cpu", "bfloat16") == "float32"
    assert pipelines.resolve_dtype(RuntimeConfig(dtype="float16"), "cpu", "bfloat16") == "float16"


def test_flux_canny_loads_models_and_generates(fake_libs):
    d = fake_libs.diffusers
    pipe = pipelines.load_pipeline("flux-canny", RuntimeConfig(device="cuda", cpu_offload=True))
    d.FluxControlNetModel.from_pretrained.assert_called_once_with(
        pipelines.FLUX_CANNY_CONTROLNET, torch_dtype="bfloat16"
    )
    inner = d.FluxControlNetPipeline.from_pretrained.return_value
    inner.enable_model_cpu_offload.assert_called_once()
    inner.to.assert_not_called()

    control = Image.new("RGB", (8, 8))
    images = pipe.generate(FluxCannyConfig(seed=3, width=512, height=512), control_image=control)
    assert len(images) == 1 and isinstance(images[0], Image.Image)
    kwargs = inner.call_args.kwargs
    assert kwargs["control_image"] is control
    assert kwargs["controlnet_conditioning_scale"] == 0.5
    assert kwargs["num_inference_steps"] == 50 and kwargs["guidance_scale"] == 3.5
    assert (kwargs["width"], kwargs["height"]) == (512, 512)
    fake_libs.torch.Generator.assert_called_with("cpu")


def test_flux_canny_needs_control_image(fake_libs):
    pipe = pipelines.load_pipeline("flux-canny", RuntimeConfig(device="cuda"))
    with pytest.raises(ValueError, match="control_image"):
        pipe.generate(FluxCannyConfig())


def test_sdxl_refiner_hands_latents_to_refiner(fake_libs):
    d = fake_libs.diffusers
    cfg = SDXLConfig(negative_prompt="blurry")
    pipe = pipelines.load_pipeline(
        "sdxl-refiner", RuntimeConfig(device="cuda", attention_slicing=True)
    )
    first = d.DiffusionPipeline.from_pretrained.call_args_list[0]
    assert first.args[0] == pipelines.SDXL_BASE_MODEL
    assert first.kwargs["variant"] == "fp16"
    inner = d.DiffusionPipeline.from_pretrained.return_value  # same mock for base and refiner
    inner.to.assert_called_with("cuda")
    assert inner.enable_attention_slicing.call_count == 2

    images = pipe.generate(cfg)
    assert len(images) == 1
    base_call, refiner_call = inner.call_args_list
    assert base_call.kwargs["denoising_end"] == 0.8 and base_call.kwargs["output_type"] == "latent"
    assert refiner_call.kwargs["denoising_start"] == 0.8
    assert refiner_call.kwargs["negative_prompt"] == "blurry"
    assert "guidance_scale" not in refiner_call.kwargs  # None keeps the diffusers default

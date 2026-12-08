import pytest

from controlnet_basics.config import (
    DEFAULT_IMAGE,
    CannyConfig,
    FluxCannyConfig,
    RuntimeConfig,
    SDXLConfig,
    build_config,
    load_config_file,
    to_dict,
    update_config,
)


def test_flux_defaults_match_original_script():
    cfg = FluxCannyConfig()
    assert (cfg.steps, cfg.guidance, cfg.control_scale) == (50, 3.5, 0.5)
    assert (cfg.low, cfg.high, cfg.preprocessor) == (100, 200, "canny")
    assert cfg.image == DEFAULT_IMAGE
    assert cfg.seed is None and cfg.width is None
    assert cfg.runtime == RuntimeConfig()


def test_sdxl_defaults_match_original_script():
    cfg = SDXLConfig()
    assert (cfg.steps, cfg.high_noise_frac) == (40, 0.8)
    assert cfg.prompt.startswith("A majestic lion")
    assert cfg.runtime.attention_slicing is True and cfg.runtime.xformers is False


def test_canny_defaults():
    assert (CannyConfig().low, CannyConfig().high) == (100, 200)


def test_overrides_flat_and_nested_runtime():
    cfg = update_config(SDXLConfig(), {"steps": 20, "cpu_offload": True})
    assert cfg.steps == 20 and cfg.runtime.cpu_offload is True
    assert cfg.runtime.attention_slicing is True  # untouched runtime fields are kept
    cfg = update_config(cfg, {"runtime": {"device": "cpu"}})
    assert cfg.runtime.device == "cpu" and cfg.runtime.cpu_offload is True


def test_build_config_later_layers_win():
    cfg = build_config(FluxCannyConfig, {"steps": 10, "seed": 1}, None, {"steps": 30})
    assert (cfg.steps, cfg.seed) == (30, 1)


def test_unknown_key_is_an_error():
    with pytest.raises(ValueError, match="unknown setting"):
        update_config(FluxCannyConfig(), {"stepz": 5})
    with pytest.raises(ValueError, match="unknown setting"):
        update_config(CannyConfig(), {"prompt": "no prompt for canny"})


@pytest.mark.parametrize(
    "cls,data",
    [
        (FluxCannyConfig, {"steps": 0}),
        (FluxCannyConfig, {"width": 1001}),
        (FluxCannyConfig, {"low": 300}),
        (SDXLConfig, {"high_noise_frac": 1.5}),
        (SDXLConfig, {"dtype": "int8"}),
        (SDXLConfig, {"device": "tpu"}),
    ],
)
def test_validation(cls, data):
    with pytest.raises(ValueError):
        build_config(cls, data)


def test_load_yaml_file(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("steps: 12\nruntime:\n  cpu_offload: true\n")
    cfg = build_config(FluxCannyConfig, load_config_file(path))
    assert cfg.steps == 12 and cfg.runtime.cpu_offload


def test_example_configs_are_valid():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "examples"
    assert build_config(FluxCannyConfig, load_config_file(root / "flux_canny.yaml")).seed == 42
    assert build_config(SDXLConfig, load_config_file(root / "sdxl.yaml")).negative_prompt


def test_to_dict_is_json_friendly():
    import json

    data = to_dict(SDXLConfig())
    assert data["runtime"]["attention_slicing"] is True
    json.dumps(data)

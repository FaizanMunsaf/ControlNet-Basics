import json
import sys

import pytest
from PIL import Image

from controlnet_basics import cli


@pytest.mark.parametrize("command", ["canny", "flux-canny", "sdxl"])
def test_help_for_each_subcommand(command, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main([command, "--help"])
    assert exc.value.code == 0
    assert "usage: controlnet-basics " + command in capsys.readouterr().out


def test_top_level_help_lists_commands(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    out = capsys.readouterr().out
    for command in ("canny", "flux-canny", "sdxl"):
        assert command in out


def test_help_does_not_import_torch():
    assert "torch" not in sys.modules and "diffusers" not in sys.modules


def test_only_given_flags_become_overrides():
    ns = cli.build_parser().parse_args(["flux-canny", "--scale", "0.7", "--cpu-offload", "--grid"])
    opts, overrides = cli.split_args(ns)
    assert overrides == {"control_scale": 0.7, "cpu_offload": True}
    assert opts == {"grid": True}


def test_sdxl_flags_map_to_config():
    ns = cli.build_parser().parse_args(
        ["sdxl", "--high-noise-frac", "0.7", "--no-attention-slicing", "--negative-prompt", "x"]
    )
    cfg, _ = cli.config_from_args(cli.SDXLConfig, ns)
    assert cfg.high_noise_frac == 0.7 and cfg.negative_prompt == "x"
    assert cfg.runtime.attention_slicing is False


def test_flags_override_yaml(tmp_path):
    conf = tmp_path / "c.yaml"
    conf.write_text("steps: 12\nseed: 5\n")
    ns = cli.build_parser().parse_args(["flux-canny", "--config", str(conf), "--steps", "20"])
    cfg, _ = cli.config_from_args(cli.FluxCannyConfig, ns)
    assert (cfg.steps, cfg.seed) == (20, 5)


def test_canny_command_end_to_end(tmp_path, square_image, capsys):
    src = tmp_path / "in.png"
    square_image.save(src)
    out = tmp_path / "edges.png"
    assert cli.main(["canny", "--image", str(src), "--low", "50", "--out", str(out)]) == 0
    assert Image.open(out).mode == "RGB"
    settings = json.loads(out.with_suffix(".json").read_text())["settings"]
    assert settings["low"] == 50 and settings["preprocessor"] == "canny"


def test_bad_value_is_a_clean_cli_error(tmp_path, square_image, capsys):
    src = tmp_path / "in.png"
    square_image.save(src)
    with pytest.raises(SystemExit) as exc:
        cli.main(["canny", "--image", str(src), "--low", "300"])
    assert exc.value.code == 2
    assert "low threshold" in capsys.readouterr().err


class FakePipeline:
    def __init__(self):
        self.calls = []

    def generate(self, cfg, control_image=None):
        self.calls.append((cfg, control_image))
        return [Image.new("RGB", (16, 16), "red")]


def test_flux_canny_batch_with_sidecars_and_grid(tmp_path, square_image, monkeypatch):
    src = tmp_path / "in.png"
    square_image.save(src)
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("# comment\nfirst prompt\n\nsecond prompt\n")
    fake = FakePipeline()
    loaded = {}

    def fake_load(name, runtime):
        loaded["name"], loaded["runtime"] = name, runtime
        return fake

    monkeypatch.setattr(cli, "load_pipeline", fake_load)
    argv = [
        "flux-canny",
        "--image",
        str(src),
        "--prompts-file",
        str(prompts),
        "--out-dir",
        str(tmp_path / "outs"),
        "--grid",
        "--cpu-offload",
    ]
    assert cli.main(argv) == 0

    assert loaded["name"] == "flux-canny" and loaded["runtime"].cpu_offload
    assert [c[0].prompt for c in fake.calls] == ["first prompt", "second prompt"]
    assert all(c[0].seed is not None for c in fake.calls)  # a seed is always recorded
    pngs = sorted(p.name for p in (tmp_path / "outs").glob("*.png"))
    assert len(pngs) == 4 and sum(n.endswith("_grid.png") for n in pngs) == 2
    sidecars = list((tmp_path / "outs").glob("*.json"))
    assert len(sidecars) == 2
    record = json.loads(sidecars[0].read_text())
    assert record["settings"]["command"] == "flux-canny"
    assert record["settings"]["control_scale"] == 0.5


def test_sdxl_command_uses_registry(tmp_path, monkeypatch):
    fake = FakePipeline()
    monkeypatch.setattr(cli, "load_pipeline", lambda name, runtime: fake)
    out = tmp_path / "lion.png"
    assert cli.main(["sdxl", "--seed", "1", "--steps", "10", "--out", str(out)]) == 0
    cfg, control = fake.calls[0]
    assert (cfg.seed, cfg.steps, control) == (1, 10, None)
    assert json.loads(out.with_suffix(".json").read_text())["settings"]["command"] == "sdxl-refiner"

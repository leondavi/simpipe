"""Tests of the architecture figures from Python (requires the extension:
`maturin develop`)."""

import json

import pytest

from simpipe import _core
from simpipe.arch import Figure
from simpipe.config import Config, GpuConfig


def test_cpu_figure_is_an_inline_svg():
    fig = Config.preset("ooo-medium").figure()
    assert isinstance(fig, Figure)
    assert fig.svg.startswith('<svg xmlns="http://www.w3.org/2000/svg"')
    assert fig._repr_svg_() == fig.svg
    assert "ooo-medium" in fig.svg and "Core 0" in fig.svg
    # Deterministic.
    assert Config.preset("ooo-medium").figure().svg == fig.svg


def test_options_reach_the_figure():
    cfg = Config.preset("ooo-small")
    cfg["cores"] = 16
    cfg["mem.noc.topology"] = "mesh"
    dark = cfg.figure(theme="dark", width=900)
    assert "#0d1117" in dark.svg and 'width="900"' in dark.svg
    assert "C15" in dark.svg  # the mesh tiles
    chip = cfg.figure(detail="chip")
    assert "Core 0" not in chip.svg
    core = cfg.figure(detail="core")
    assert "Core 0 (of 16)" in core.svg


def test_gpu_figure():
    g = GpuConfig.preset("research-medium")
    fig = g.figure(detail="core")
    assert "CU 0 (of 16)" in fig.svg and "Local memory" in fig.svg
    assert "CU 15" in g.figure().svg


def test_partial_configurations_merge_over_their_preset():
    svg = _core.arch_figure(json.dumps({"preset": "ooo-small", "cores": 4}), "cpu")
    assert "Core 3" in svg and "2-wide out-of-order" in svg
    full = GpuConfig.preset("edu-tiny")
    assert "1 CU" in _core.arch_figure(full.to_json(), "gpu")


@pytest.mark.parametrize(
    "kw, msg",
    [({"theme": "blue"}, "theme"), ({"detail": "all"}, "detail"), ({"kind": "tpu"}, "kind")],
)
def test_bad_options_raise(kw, msg):
    args = dict(config_json=Config.preset("ooo-medium").to_json(), kind="cpu", theme="light", detail="auto")
    args.update(kw)
    with pytest.raises(ValueError, match=msg):
        _core.arch_figure(**args)


def test_bad_configuration_raises():
    with pytest.raises(ValueError):
        _core.arch_figure("{not json", "cpu")
    with pytest.raises(ValueError):
        _core.arch_figure(json.dumps({"cores": "many"}), "cpu")

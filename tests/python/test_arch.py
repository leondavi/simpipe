"""Tests of the Python architecture builder, `simpipe.arch`."""

import copy
import dataclasses
import json
import os
import re
from pathlib import Path

import pytest

import simpipe as sp
from simpipe import _core
from simpipe.arch import (
    ArchError,
    Cache,
    CpuArch,
    CustomUnit,
    Dram,
    FuOp,
    FuPool,
    GpuArch,
    GpuCustomUnit,
    InOrderCore,
    Memory,
    Noc,
    OooCore,
    Pipe,
    Prefetcher,
)
from simpipe.arch import units
from simpipe.arch._fields import FrozenMap, Node, specs
from simpipe.arch.gpu import GPU_KEYS, GPU_RUN_KEYS

GPU_PRESETS = list(sp.gpu_presets())


def strip_run_controls(tree, gpu=False):
    t = copy.deepcopy(tree)
    for k in GPU_RUN_KEYS if gpu else ("sim",):
        t.pop(k, None)
    return t


# ---------------------------------------------------------------- schema parity
@pytest.mark.parametrize("preset", ["ooo-medium", "inorder-scalar", "inorder-dual", "simpipe-mt", "ooo-large", "ideal"])
def test_cpu_schema_parity(preset):
    """Every engine key has a field and every field maps back to a key: the
    engine tree goes through the builder unchanged (sim.* excluded)."""
    tree = json.loads(_core.preset_config(preset))
    a = CpuArch.from_config(tree)
    assert a.preset == preset
    out = a.to_config().to_dict()
    assert strip_run_controls(out) == strip_run_controls(tree)


@pytest.mark.parametrize("preset", GPU_PRESETS)
def test_gpu_schema_parity(preset):
    tree = json.loads(_core.gpu_preset_config(preset))
    g = GpuArch.from_config(sp.GpuConfig(tree))
    assert g.preset == preset
    assert strip_run_controls(g.to_config().to_dict(), True) == strip_run_controls(tree, True)


def test_gpu_neutral_names_table():
    """The neutral-name table holds in both directions: each GpuArch field
    names a config key, each renamed key has exactly one field, and no
    field is named with the config's vendor-style key."""
    tree = json.loads(_core.gpu_preset_config("edu-small"))
    by_name = {s.name: s.key for s in specs(GpuArch)}
    for field, key in GPU_KEYS.items():
        assert by_name[field] == key
        assert key in tree
        assert key not in by_name  # the config name is not a field
    keys = [s.key for s in specs(GpuArch)]
    assert len(keys) == len(set(keys))
    mimd = {s.name: s.key for s in specs(type(GpuArch().mimd))}
    assert mimd["cores_per_cu"] == "cores_per_sm"
    arch_fields = set(by_name) - {"description", "preset"}
    assert {by_name[f] for f in arch_fields} | set(GPU_RUN_KEYS) == set(tree) | {"custom_units"}


def _choice_fields(cls, path, key_of_core):
    """(config path, spec) of every field with choices under ``cls``."""
    for s in specs(cls):
        p = f"{path}.{s.key}" if path else s.key
        if s.meta.get("choices"):
            yield p, s
        default = s.default
        if isinstance(default, Node):
            yield from _choice_fields(type(default), p, key_of_core)
        elif isinstance(default, tuple) and default and isinstance(default[0], Node):
            yield from _choice_fields(type(default[0]), f"{p}.0", key_of_core)


def _set_path(tree, path, value):
    node = tree
    parts = path.split(".")
    for p in parts[:-1]:
        node = node[int(p)] if isinstance(node, list) else node[p]
    node[parts[-1]] = value


def test_cpu_choices_match_engine():
    """Each field's choices are exactly the engine's variants."""
    base = json.loads(_core.preset_config("ooo-medium"))
    seen = 0
    roots = [(OooCore, "ooo"), (InOrderCore, "inorder"), (Memory, "mem"), (type(CpuArch().bpred), "bpred")]
    for cls, root in roots:
        for path, s in _choice_fields(cls, root, None):
            t = copy.deepcopy(base)
            _set_path(t, path, "not_a_variant")
            with pytest.raises(ValueError) as e:
                _core.normalize_config(json.dumps(t))
            variants = re.findall(r"`([a-z0-9_]+)`", str(e.value).split("expected", 1)[1])
            assert set(variants) == set(s.meta["choices"]), path
            seen += 1
    assert seen >= 15


def test_gpu_choices_match_engine():
    base = json.loads(_core.gpu_preset_config("edu-small"))
    seen = 0
    for path, s in _choice_fields(GpuArch, "", None):
        if path.startswith(("l1.", "l2.", "dram.")) and path.endswith(("inclusion", "write_miss", "mapping",
                                                                       "scheduler", "page_policy")):
            pass
        t = copy.deepcopy(base)
        _set_path(t, path, "not_a_variant")
        with pytest.raises(ValueError) as e:
            _core.Gpu(json.dumps(t))
        variants = re.findall(r"`([a-z0-9_]+)`", str(e.value).split("expected", 1)[1])
        assert set(variants) == set(s.meta["choices"]), path
        seen += 1
    assert seen >= 8


# --------------------------------------------------------------- round trips
def _sample_cpu():
    return CpuArch(
        name="edge-quad",
        description="Four small out-of-order cores",
        cores=4,
        freq_ghz="2GHz",
        core=OooCore.preset("ooo-small").evolve(rob_size=96),
        mem=Memory(
            l2=Cache(size_kb="512KiB", assoc=8, hit_latency=12, prefetcher=Prefetcher.stream(degree=2)),
            dram=Dram.preset("lpddr5-6400", channels=2),
            noc=Noc(topology="ring", hop_latency=2),
        ),
    )


def _sample_gpu():
    return GpuArch.preset("research-medium", name="wide-cu", cus=8, alu=Pipe(units=4, lanes=32, latency=4),
                          dram=Dram.preset("hbm2e"), local_mem_per_cu="64KiB")


@pytest.mark.parametrize("make", [_sample_cpu, _sample_gpu, lambda: CpuArch(), lambda: GpuArch(),
                                  lambda: CpuArch.preset("inorder-dual", name="edge", cores=2, mem__l3=None)])
def test_round_trips(make, tmp_path):
    a = make()
    cls = type(a)
    assert cls.from_config(a.to_config()) == a
    assert cls.from_config(a.to_dict()) == a
    assert cls.from_config(json.loads(a.to_json())) == a
    for suffix in (".toml", ".json"):
        p = a.save(tmp_path / f"a{suffix}")
        b = cls.load(p)
        assert b == a, b.diff(a)
        assert b.description == a.description and b.name == a.name
        assert b.to_config() == a.to_config()
    full = a.to_dict(partial=False)  # no metadata: the description is not part of a configuration
    assert cls.from_config(full, preset=a.preset) == dataclasses.replace(a, description="")
    assert hash(cls.load(tmp_path / "a.toml")) == hash(a)


def test_partial_file_lists_only_changes():
    a = CpuArch.preset("ooo-small", name="little", core__rob_size=96)
    d = a.to_dict()
    assert d["preset"] == "ooo-small"
    assert d["arch"] == {"name": "little", "kind": "cpu"}
    assert d["ooo"] == {"rob_size": 96}
    assert set(d) == {"arch", "preset", "name", "ooo"}
    t = a.to_toml()
    assert "rob_size = 96" in t and "[arch]" in t
    # Top-level keys come before the first table.
    assert t.index('preset = "ooo-small"') < t.index("[arch]")


def test_partial_toml_removed_level_and_dram_preset():
    a = CpuArch(name="x", mem=Memory(l3=None, dram=Dram.preset("ddr5-4800", channels=4)))
    d = a.to_dict()
    assert d["mem"]["l3"] is None
    assert d["mem"]["dram"] == {"preset": "ddr5-4800", "channels": 4}
    assert "l3 = false" in a.to_toml()


def test_config_round_trip_through_engine_loader():
    """The partial file merged by the engine gives the same configuration
    as to_config (what `simpipe config -c` prints)."""
    for a in (_sample_cpu(), CpuArch.preset("simpipe-mt", name="mt")):
        d = a.to_dict()
        d.pop("arch")
        full = json.loads(_core.normalize_config(json.dumps(d)))
        assert strip_run_controls(full) == strip_run_controls(a.to_config().to_dict())


def test_from_config_infers_preset():
    assert CpuArch.from_config(sp.Config.preset("ooo-large")).preset == "ooo-large"
    cfg = sp.Config.preset("ooo-large")
    cfg["name"] = "big"
    cfg["ooo.rob_size"] = 400
    a = CpuArch.from_config(cfg)
    assert a.preset == "ooo-large" and a.name == "big"
    assert CpuArch.from_config(sp.Config.preset("inorder-dual")).core == InOrderCore.preset("inorder-dual")


def test_from_config_unknown_keys():
    with pytest.raises(ArchError, match="rob_sz"):
        CpuArch.from_config({"ooo": {"rob_sz": 3}})
    tree = json.loads(_core.preset_config("ooo-medium"))
    tree["ooo"]["new_engine_key"] = 1
    with pytest.raises(ArchError, match="new_engine_key.*update simpipe"):
        CpuArch.from_config(sp.Config(tree))
    with pytest.raises(ArchError, match="GPU architecture"):
        CpuArch.from_config({"arch": {"kind": "gpu"}, "preset": "edu-small"})


def test_sim_keys_are_not_architecture():
    cfg = sp.Config.preset("ooo-medium")
    cfg["sim.max_insts"] = 1234
    a = CpuArch.from_config(cfg)
    assert a.to_config()["sim.max_insts"] == 0
    assert "sim" not in a.to_dict()


# --------------------------------------------------------------- coercion
def test_size_and_frequency_coercion():
    assert Cache(size_kb="1MiB").size_kb == 1024
    assert Cache(size_kb="1 MB").size_kb == 1024
    assert Cache(size_kb=2 * units.MiB).size_kb == 2048
    assert Cache(size_kb="64").size_kb == 64
    assert Cache(line_bytes="128B").line_bytes == 128
    assert GpuArch(local_mem_per_cu="48KiB").local_mem_per_cu == 49152
    assert GpuArch(local_mem_per_cu=64 * units.KiB).local_mem_per_cu == 65536
    assert CpuArch(freq_ghz="3.2GHz").freq_ghz == 3.2
    assert CpuArch(freq_ghz="800MHz").freq_ghz == pytest.approx(0.8)
    assert CpuArch(freq_ghz=1500 * units.MHz).freq_ghz == pytest.approx(1.5)
    assert CpuArch(freq_ghz=3).freq_ghz == 3.0 and isinstance(CpuArch(freq_ghz=3).freq_ghz, float)
    assert str(2 * units.MiB) == "2MiB" and str(units.GHz * 1.5) == "1500MHz"
    with pytest.raises(ArchError, match="whole number of KiB"):
        Cache(size_kb="1000B")
    with pytest.raises(ArchError, match="cannot read the size"):
        Cache(size_kb="big")
    with pytest.raises(ArchError, match="expected a frequency"):
        CpuArch(freq_ghz=units.MiB)
    with pytest.raises(ArchError, match="must be an integer"):
        Cache(assoc=True)
    with pytest.raises(ArchError, match="must be true or false"):
        Cache(prefetch_throttle=1)


def test_collections_are_tuples_and_hashable():
    pool = FuPool("alu", 2, [FuOp("int_alu", 1), {"cls": "branch", "latency": 1}])
    assert isinstance(pool.ops, tuple) and pool.ops[1] == FuOp("branch", 1)
    u = CustomUnit.builtin("mac_array", name="mac", m=4, n=4, k=16, tiles=[1, 2])
    assert isinstance(u.params, FrozenMap) and u.params["tiles"] == (1, 2)
    assert u._to_tree()["params"] == {"k": 16, "m": 4, "n": 4, "tiles": [1, 2]}
    assert len({_sample_cpu(), _sample_cpu(), CpuArch()}) == 2
    with pytest.raises(dataclasses.FrozenInstanceError):
        CpuArch().cores = 3  # type: ignore[misc]


# --------------------------------------------------------------- validation
def test_python_side_validation_messages():
    with pytest.raises(ArchError, match=r"^OooCore\.rob_size must be >= 1 \(got 0\)$"):
        OooCore(rob_size=0)
    with pytest.raises(ArchError, match=r"^core\.rob_size must be >= 1 \(got 0\)$"):
        CpuArch().evolve(core__rob_size=0)
    with pytest.raises(ArchError, match=r"^mem\.l2\.write_miss must be one of 'fetch', 'validate', 'no_allocate'"):
        CpuArch().evolve(mem__l2__write_miss="nope")
    with pytest.raises(ArchError, match=r"^mem\.l2\.line_bytes must be a power of two"):
        CpuArch().evolve(mem__l2__line_bytes=48)
    with pytest.raises(ArchError, match=r"core has no field `robsize`; did you mean `rob_size`\?"):
        CpuArch().evolve(core__robsize=3)
    with pytest.raises(ArchError, match="unknown CPU preset `ooo-huge`"):
        CpuArch.preset("ooo-huge")
    with pytest.raises(ArchError, match=r"mem\.l3 is None"):
        CpuArch(mem=Memory(l3=None)).evolve(mem__l3__size_kb=1024)
    with pytest.raises(ArchError, match="duplicate unit slots"):
        CpuArch(custom_units=(CustomUnit.builtin("mac_array", name="a"), CustomUnit.builtin("dot", name="b")))
    with pytest.raises(ArchError, match="unknown built-in `nope`"):
        CustomUnit(name="x", impl="builtin:nope")
    with pytest.raises(ArchError, match="name must be 1 to 16"):
        CustomUnit(name="Bad Name", impl="builtin:dot")
    with pytest.raises(ArchError, match="impl must be 'builtin"):
        CustomUnit(name="x", impl="nope")


def test_engine_validation_reports_every_problem():
    bad = CpuArch(core=OooCore(fetch_width=64)).evolve(mem__l1d__assoc=4096)
    with pytest.raises(ArchError) as e:
        bad.validate()
    msgs = e.value.messages
    assert len(msgs) >= 2
    assert any(m.startswith("core.fetch_buffer") for m in msgs), msgs
    assert any(m.startswith("mem.l1d") for m in msgs), msgs
    assert CpuArch().validate() == CpuArch()
    with pytest.raises(ArchError, match=r"^sg_size must be in 1\.\.=64$"):
        GpuArch(sg_size=128).validate()


# --------------------------------------------------------------- evolve, diff, repr
def test_evolve():
    a = CpuArch()
    b = a.evolve(cores=4, core__rob_size=96, mem__l3=None, mem__l2__size_kb="1MiB", core__fus__0__count=6)
    assert (b.cores, b.core.rob_size, b.mem.l3, b.mem.l2.size_kb, b.core.fus[0].count) == (4, 96, None, 1024, 6)
    assert a == CpuArch()  # unchanged
    assert b.mem.l2.name == "l2"
    c = b.evolve(mem__l3=Cache(size_kb="8MiB", assoc=16, hit_latency=40))
    assert c.mem.l3.name == "l3"
    g = GpuArch().evolve(cus=16, alu__lanes=32)
    assert g.to_config()["num_sms"] == 16 and g.to_config()["alu.lanes"] == 32


def test_dram_preset_resolves_at_the_clock_and_keeps_overrides():
    a = CpuArch(freq_ghz=2.0, mem=Memory(dram=Dram.preset("ddr5-4800", channels=2)))
    ref = json.loads(_core.apply_dram_preset(json.dumps(CpuArch().mem.dram._to_tree()), "ddr5-4800", 2.0))
    ref["channels"] = 2
    assert a.mem.dram._to_tree() == ref
    b = a.evolve(freq_ghz=4.0, mem__dram__banks=8)
    ref4 = json.loads(_core.apply_dram_preset(json.dumps(CpuArch().mem.dram._to_tree()), "ddr5-4800", 4.0))
    ref4.update(channels=2, banks=8)
    assert b.mem.dram._to_tree() == ref4
    assert b.evolve(freq_ghz=2.0).mem.dram.banks == 8
    # A full config with a DRAM technology records its overrides too.
    c = CpuArch.from_config(a.to_config())
    assert c.evolve(freq_ghz=4.0).mem.dram.channels == 2


def test_diff():
    a, b = CpuArch(), CpuArch(cores=2).evolve(core__rob_size=100)
    assert a.diff(b) == {"cores": (1, 2), "ooo.rob_size": (192, 100)}
    assert a.diff(a) == {}


def test_repr():
    assert repr(CpuArch()) == "CpuArch()"
    assert repr(CpuArch(name="edge", cores=2, core=InOrderCore(issue_width=2))) == (
        "CpuArch(name='edge', cores=2, core=InOrderCore(issue_width=2))"
    )
    r = repr(CpuArch.preset("ooo-small", name="little", core__rob_size=96))
    assert r == "CpuArch.preset('ooo-small', name='little', core__rob_size=96)"
    assert eval(r, {"CpuArch": CpuArch}) == CpuArch.preset("ooo-small", name="little", core__rob_size=96)
    assert repr(GpuArch.preset("research-medium", cus=32)) == "GpuArch.preset('research-medium', cus=32)"
    assert repr(Cache(size_kb=64)) == "Cache(size_kb=64)"
    assert repr(Prefetcher.stride(degree=4)) == "Prefetcher(kind='stride', params={'degree': 4, 'table': 64})"
    assert "Python components" not in CpuArch()._repr_html_()


# --------------------------------------------------------------- run and sweep
def _same_stats(a, b):
    a, b = json.loads(json.dumps(a)), json.loads(json.dumps(b))
    for d in (a, b):
        d.pop("host_seconds", None)
        d.pop("kips", None)
    return a == b


def test_run_equals_sp_run():
    a = CpuArch.preset("inorder-dual", name="edge")
    st = a.run("coremark", max_insts=100_000)
    cfg = a.to_config()
    cfg["sim.max_insts"] = 100_000
    assert _same_stats(st, sp.run("coremark", cfg))
    sim = a.simulator("coremark", max_insts=50_000)
    assert sim.config["sim.max_insts"] == 50_000


def test_sweep_paths():
    a = CpuArch.preset("inorder-dual", name="edge")
    rows = a.sweep("coremark", {"core.issue_width": [1, 2], "mem.l1d.size_kb": ["16KiB"]}, max_insts=50_000, jobs=2)
    assert [r["core.issue_width"] for r in rows] == [1, 2]
    assert all(r["error"] is None for r in rows)
    assert rows[0]["mem.l1d.size_kb"] == "16KiB"
    one = a.evolve(core__issue_width=2, mem__l1d__size_kb=16).run("coremark", max_insts=50_000)
    assert rows[1]["ipc"] == one.ipc
    bad = a.sweep("coremark", {"core.issue_width": [0]}, max_insts=1000)
    assert "core.issue_width must be >= 1" in bad[0]["error"]
    # simpipe.sweep accepts an architecture, with config paths for the rest.
    rows2 = sp.sweep("coremark", a, {"core.issue_width": [2], "sim.max_insts": [50_000]})
    assert rows2[0]["ipc"] == rows[1]["ipc"] or rows2[0]["error"] is None
    # Config-path keywords apply to every point, as in run().
    mt = a.evolve(cores=2).sweep("mt-psum", {"core.issue_width": [2]}, args=["2", "4096"], max_insts=200_000,
                                 sim__multithreaded=True, keep_stats=True)
    assert mt[0]["error"] is None and "threading" in mt[0]["stats"]  # multithreaded statistics
    with pytest.raises(TypeError, match="unexpected keyword argument 'bogus'"):
        a.sweep("coremark", {"core.issue_width": [2]}, bogus=1)


def test_compare_and_sweep_cores_accept_arch():
    a = CpuArch.preset("inorder-scalar", name="tiny")
    res = sp.compare("coremark", {"tiny": a.evolve(), "ooo": CpuArch()}, args=["coremark"])  # noqa: F841
    assert {r["config"] for r in res} == {"tiny", "ooo"}


def test_lazy_import():
    import subprocess
    import sys

    code = "import simpipe, sys; assert 'simpipe.arch' not in sys.modules; simpipe.arch.CpuArch; print('ok')"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert out.stdout.strip() == "ok", out.stderr


# --------------------------------------------------------------- custom units
def test_custom_unit_constructors():
    u = CustomUnit.builtin("mac_array", name="mac", latency=4, m=4, n=4, k=16)
    assert u.impl == "builtin:mac_array" and dict(u.params) == {"m": 4, "n": 4, "k": 16} and u.latency == 4
    g = GpuCustomUnit.builtin("tile_mma")
    assert g.name == "tile_mma" and g.latency == 8

    class MacArray:  # stands in for an hw.Accelerator subclass
        latency = 6
        interval = 2

    p = CustomUnit.python(MacArray, slot=1, m=8)
    assert p.name == "mac_array" and p.latency == 6 and p.interval == 2 and p.is_python
    assert p.impl_name == f"python:{__name__}:MacArray"  # a class inside a function runs from memory
    with pytest.raises(ArchError, match="inside a function"):
        CpuArch(custom_units=(p,)).to_toml() and CpuArch(custom_units=(p,)).save("unused.toml")
    s = CustomUnit.python("python:pkg.mod:Unit", latency=3)
    assert (s.name, s.impl, s.latency) == ("unit", "python:pkg.mod:Unit", 3)


def test_saving_a_main_class_is_refused(tmp_path):
    Main = type("MacArray", (), {"__module__": "__main__", "latency": 2})
    a = CpuArch(name="soc", custom_units=(CustomUnit.python(Main, name="mac"),))
    assert a.needs_python and a.python_components() == {"mac": "python:__main__:MacArray"}
    with pytest.raises(ArchError, match="defined in the notebook or script.*move it to a .py file"):
        a.save(tmp_path / "soc.toml")
    with pytest.raises(ArchError, match="python_components=True"):
        a.run("coremark", max_insts=1000)


# --------------------------------------------------------------- library
from simpipe.arch import library  # noqa: E402

LIBRARY = ["teaching-5stage", "edge-dual", "smt4-barrel", "mobile-octa", "server-16c-mesh", "mac-soc", "mac-soc-py",
           "edu-matrix-gpu", "wide-cu-gpu", "tile-mma-gpu", "tile-mma-gpu-py"]


@pytest.fixture
def home(tmp_path, monkeypatch):
    """An empty simpipe home and no extra architecture directories."""
    monkeypatch.setenv("SIMPIPE_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("SIMPIPE_ARCH_PATH", raising=False)
    return tmp_path / "home"


def _not_implemented(e):
    return "not implemented" in str(e).lower()


def test_library_names_describe_and_entries(home):
    assert set(library.names()) == set(LIBRARY)
    assert "wide-cu-gpu" in library.names("gpu") and "edge-dual" not in library.names("gpu")
    d = library.describe("mac-soc-py")
    assert d["kind"] == "cpu" and d["source"] == "library" and d["needs_python"] == ["mac (python:simpipe.hw.examples:MacArray)"]
    assert d["tags"] == ["accelerator", "teaching", "python"]
    assert all(e.error is None for e in library.discover()), [e for e in library.discover() if e.error]
    assert [e.name for e in library.library_entries()] == LIBRARY
    assert library.user_dir() == home / "architectures"
    with pytest.raises(ArchError, match="did you mean `edge-dual`"):
        library.load("edge-dua")


@pytest.mark.parametrize("name", LIBRARY)
def test_every_library_entry_loads_validates_and_runs(name):
    a = library.load(name)
    assert a.name == name and a.description
    a.validate()
    assert type(a).from_config(a.to_config()) == a
    if a.needs_python:
        pytest.importorskip("numpy")
        kw = {"python_components": True}
    else:
        kw = {}
    if isinstance(a, CpuArch):
        st = a.evolve(cores=1).run("coremark", max_insts=20_000, **kw)
        assert st.insts >= 20_000
    else:
        dev = a.device(**kw)
        x = dev.array([1.0, 2.0, 3.0, 4.0], "f32")
        y = dev.zeros(4, "f32")
        k = sp.gpu.Kernel((Path(__file__).resolve().parents[2] / "examples/gpu/saxpy.simt").read_text())
        st = dev.launch(k, grid=1, block=32, args=[x, y, 4, 2.0])
        assert [float(v) for v in y.read()] == [2.0, 4.0, 6.0, 8.0]
        assert st.cycles > 0


def test_from_library_checks_the_kind():
    assert CpuArch.from_library("edge-dual").cores == 2
    assert GpuArch.from_library("wide-cu-gpu").alu.lanes == 64
    with pytest.raises(ArchError, match="GPU architecture; use GpuArch.from_library"):
        CpuArch.from_library("wide-cu-gpu")


def test_install_and_discover(home):
    a = CpuArch.preset("inorder-dual", name="my-edge", description="two small cores", cores=2)
    p = a.install()
    assert p == home / "architectures" / "my-edge.toml" and p.is_file()
    assert "my-edge" in library.names()
    e = [e for e in library.discover() if e.name == "my-edge"][0]
    assert (e.source, e.kind, e.path, e.description) == ("user", "cpu", p, "two small cores")
    assert library.load("my-edge") == a
    assert CpuArch.from_library("my-edge") == a
    with pytest.raises(ArchError, match="already installed.*--force"):
        a.install()
    b = a.evolve(cores=4)
    b.install(overwrite=True)
    assert library.load("my-edge").cores == 4
    # A user architecture hides the library's of the same name.
    a.install(name="edge-dual")
    shadow = [e for e in library.discover() if e.name == "edge-dual" and e.source == "user"][0]
    assert shadow.shadows
    assert library.load("edge-dual").cores == 2 and library.load("edge-dual").preset == "inorder-dual"
    # $SIMPIPE_ARCH_PATH directories are searched after the user directory.
    g = GpuArch(name="tiny-gpu", cus=2)
    extra = home.parent / "extra"
    extra.mkdir()
    g.save(extra / "tiny.toml")
    (extra / "broken.toml").write_text("not = = toml")
    os.environ["SIMPIPE_ARCH_PATH"] = str(extra)
    try:
        assert library.load("tiny-gpu") == dataclasses.replace(g, _source_dir=str(extra))
        broken = [e for e in library.discover() if e.name == "broken"][0]
        assert broken.error and broken.source == "user"
        assert "broken" not in library.names()
        assert library.user_dirs() == [home / "architectures", extra]
    finally:
        del os.environ["SIMPIPE_ARCH_PATH"]


def test_install_copies_component_packages(home, tmp_path):
    pkg = tmp_path / "proj" / "accel"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "mac.py").write_text("class Mac:\n    latency = 3\n")
    import sys

    sys.path.insert(0, str(tmp_path / "proj"))
    try:
        from accel.mac import Mac  # type: ignore[import-not-found]

        a = CpuArch(name="py-soc", custom_units=(CustomUnit.python(Mac, name="mac"),))
        assert a.custom_units[0].latency == 3
        p = a.install()
    finally:
        sys.path.remove(str(tmp_path / "proj"))
        for m in [m for m in sys.modules if m == "accel" or m.startswith("accel.")]:
            del sys.modules[m]
    copied = home / "architectures" / "components" / "py-soc" / "proj" / "accel" / "mac.py"
    assert copied.is_file()
    text = p.read_text()
    assert 'impl = "python:accel.mac:Mac"' in text and 'path = "components/py-soc/proj"' in text
    b = CpuArch.load(p)
    assert b.custom_units[0].path == "components/py-soc/proj"
    tree = b.to_config().to_dict()
    assert tree["custom"]["units"][0]["path"] == str(home / "architectures" / "components" / "py-soc" / "proj")
    assert library.describe("py-soc")["needs_python"][0].startswith("mac (python:accel.mac:Mac) from ")


def test_toml_reader_handles_removed_levels():
    t = json.loads(_core.toml_to_json('preset = "ooo-small"\n[mem]\nl3 = false\n'))
    assert t == {"preset": "ooo-small", "mem": {"l3": None}}
    with pytest.raises(ValueError):
        _core.toml_to_json("x = = 1")


def test_heterogeneous_gpu_round_trip(tmp_path):
    g = GpuArch.preset("edu-tiny", name="side-gpu", cus=2, l1__hit_latency=31, l1__prefetcher=Prefetcher.next_line())
    a = CpuArch(name="hetero", gpu=g)
    cfg = a.to_config()
    assert cfg["gpu.preset"] == "edu-tiny"
    sets = cfg["gpu.set"]
    assert "num_sms=2" in sets and "l1.hit_latency=31" in sets and 'name="side-gpu"' in sets
    assert any(s.startswith("l1.prefetcher=") for s in sets)
    b = CpuArch.from_config(cfg)
    assert b == a and b.gpu == g
    assert CpuArch.load(a.save(tmp_path / "h.toml")) == a
    # The engine applies the same overrides.
    full = json.loads(_core.normalize_config(json.dumps(a.to_dict(partial=False))))
    assert full["gpu"] == cfg["gpu"]
    assert a.python_components() == {}
    assert "GPU" in a._repr_html_()


def test_heterogeneous_gpu_set_applies_prefetcher_kind_first():
    # A kind change resets the prefetcher to the new kind's defaults, so the
    # engine applies kind overrides first; from_hetero must give the same GPU
    # whatever order the list has.
    want = GpuArch.preset("edu-tiny", l1__prefetcher=Prefetcher.stride(degree=4))
    for sets in (
        ['l1.prefetcher.kind="stride"', "l1.prefetcher.degree=4"],
        ["l1.prefetcher.degree=4", 'l1.prefetcher.kind="stride"'],
    ):
        g = GpuArch.from_hetero("edu-tiny", sets)
        assert g.l1.prefetcher == Prefetcher.stride(degree=4)
        assert g == want
    # A whole prefetcher also goes first; a parameter the kind lacks is named.
    g = GpuArch.from_hetero("edu-tiny", ["l1.prefetcher.degree=3", 'l1.prefetcher={"kind": "next_line", "degree": 1}'])
    assert g.l1.prefetcher == Prefetcher.next_line(degree=3)
    with pytest.raises(ArchError, match=r"the `next_line` prefetcher has no parameter `table` \(its parameters: degree\)"):
        GpuArch.from_hetero("edu-tiny", ["l1.prefetcher.table=8", 'l1.prefetcher.kind="next_line"'])
    # Setting the same kind keeps the parameters.
    g = GpuArch.from_hetero("edu-tiny", ['l1.prefetcher.kind="stride"', "l1.prefetcher.degree=4", 'l1.prefetcher.kind="stride"'])
    assert g.l1.prefetcher == Prefetcher.stride(degree=4)


def test_component_units_in_gpu_architectures():
    class TileUnit:  # stands in for an hw.GpuUnit subclass
        name = "tile"
        latency = 12
        busy = 4

    u = GpuCustomUnit.python(TileUnit, m=16)
    assert (u.name, u.latency, u.interval, dict(u.params)) == ("tile", 12, 4, {"m": 16})
    g = GpuArch(custom_units=(u, GpuCustomUnit.builtin("tile_mma", name="mma")))
    assert g.python_components() == {"tile": u.impl_name}
    assert g.to_config()["custom_units"][1]["impl"] == "builtin:tile_mma"
    with pytest.raises(ArchError, match="duplicate unit names"):
        GpuArch(custom_units=(GpuCustomUnit.builtin("tile_mma", name="a"), GpuCustomUnit.builtin("sg_dot", name="a")))


def test_figure(tmp_path):
    from simpipe.arch import Figure

    with pytest.raises(ArchError, match="theme must be"):
        CpuArch().figure(theme="blue")
    fig = CpuArch.from_library("mobile-octa").figure(theme="dark", detail="chip", width=900)
    assert isinstance(fig, Figure) and "<svg" in fig.svg and fig._repr_svg_() == fig.svg
    assert fig.save(tmp_path / "f.svg").read_text() == fig.svg
    with pytest.raises(ValueError, match="SVG only.*rsvg-convert"):
        fig.save(tmp_path / "f.png")
    assert not (tmp_path / "f.png").exists()
    assert "<svg" in GpuArch(cus=8).figure().svg


@pytest.mark.parametrize("bad", ["../x", "/abs/x", "a/b", "a b", ".hidden", "-x", "x" * 65, "é"])
def test_architecture_names_follow_the_install_rules(bad, home, tmp_path):
    with pytest.raises(ArchError, match="valid architecture name"):
        CpuArch(name=bad)
    with pytest.raises(ArchError, match="valid architecture name"):
        GpuArch(name=bad)
    with pytest.raises(ArchError, match="valid architecture name"):
        CpuArch(name="ok").evolve(name=bad)
    # A file's [arch].name is checked when it loads.
    (tmp_path / "f.toml").write_text(f'preset = "inorder-dual"\n[arch]\nname = {json.dumps(bad)}\n')
    with pytest.raises(ArchError, match="valid architecture name"):
        CpuArch.load(tmp_path / "f.toml")
    assert CpuArch(name="ok.name-1_").name == "ok.name-1_"


def test_install_validates_the_name_before_writing_anything(home, monkeypatch, tmp_path):
    import tempfile

    tmp = tmp_path / "tmp"
    tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp))
    a = CpuArch.preset("inorder-dual", name="edge")
    for bad in ("../../escape", str(tmp_path / "abs"), ""):
        with pytest.raises(ArchError, match="valid architecture name|must not be empty"):
            a.install(name=bad)
    assert sorted(p.name for p in tmp_path.rglob("*") if p.suffix == ".toml") == []
    assert not (home / "architectures").exists()
    assert a.install(name="edge-2") == home / "architectures" / "edge-2.toml"


def test_reinstalling_an_installed_architecture_keeps_its_components(home, tmp_path):
    proj = tmp_path / "proj"
    (proj / "comp" / "pkg").mkdir(parents=True)
    (proj / "comp" / "pkg" / "__init__.py").write_text("")
    (proj / "comp" / "pkg" / "mac.py").write_text("class Mac:\n    pass\n")
    (proj / "soc.toml").write_text(
        'preset = "inorder-dual"\n[arch]\nname = "soc1"\n[[custom.units]]\nname = "mac"\nslot = 0\n'
        'impl = "python:pkg.mac:Mac"\npath = "comp"\n'
    )
    _core.arch_install(str(proj / "soc.toml"), None, False)
    copied = home / "architectures" / "components" / "soc1" / "comp" / "pkg" / "mac.py"
    assert copied.is_file()
    a = library.load("soc1")
    a.evolve(description="tweaked").install(overwrite=True)
    assert copied.is_file(), "the components survive"
    b = library.load("soc1")
    assert b.description == "tweaked"
    assert Path(b.to_config().to_dict()["custom"]["units"][0]["path"]).is_dir()
    assert sorted(p.name for p in (home / "architectures" / "components").iterdir()) == ["soc1"]


def test_compare_keeps_component_classes_defined_in_memory():
    pytest.importorskip("numpy")
    from simpipe import hw

    def make():
        class Local(hw.Accelerator):
            @hw.op(0)
            def f(self, ctx):
                return 1

        return Local

    a = CpuArch.from_preset("inorder-dual", name="x", custom_units=(CustomUnit.python(make(), slot=0),))
    prog = Path(__file__).resolve().parents[2] / "examples" / "riscv" / "hello.s"
    (row,) = sp.compare(prog, {"a": a}, python_components=True)
    assert row["config"] == "a" and row["cycles"] == a.run(prog, python_components=True)["cycles"]


def test_deeply_nested_files_raise_arch_error(tmp_path):
    # Deeper than Python's recursion limit, and merely deeper than any
    # architecture: both are ArchError, never RecursionError.
    for depth in (100_000, 200):
        p = tmp_path / f"deep{depth}.json"
        p.write_text('{"a": ' * depth + "1" + "}" * depth)
        for cls in (CpuArch, GpuArch):
            with pytest.raises(ArchError, match="nested"):
                cls.load(p)


def test_architecture_files_must_be_regular_files(tmp_path):
    with pytest.raises(ArchError, match="is a directory"):
        CpuArch.load(tmp_path)
    if os.path.exists("/dev/zero"):
        with pytest.raises(ArchError, match="not a regular file"):
            CpuArch.load("/dev/zero")

"""Inputs of the Python API: GPU buffers take arrays and buffers whole and
give the values of the list path; bad inputs raise instead of being
converted; names of library architectures work as configurations; the
Python command line passes program arguments and reports failed sweeps;
sampled runs with too few units have no estimate; JSON results carry their
schema version."""

from __future__ import annotations

import array
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any, List

import pytest

import simpipe
from simpipe import gpu
from simpipe.stats import Record, Stats

ROOT = Path(__file__).resolve().parents[2]
EXIT0 = ".text\n_start:\n  li a0, 0\n  li a7, 93\n  ecall\n"
# Exits with argc.
ARGC = ".text\n_start:\n  ld a0, 0(sp)\n  li a7, 93\n  ecall\n"

np: Any
try:
    import numpy as np
except ModuleNotFoundError:  # pragma: no cover - the no-NumPy run
    np = None

NUMPY = pytest.mark.skipif(np is None, reason="needs NumPy")


def _list_path(dev: gpu.Device, values: List[Any], dtype: str) -> List[Any]:
    """What the element-by-element path writes."""
    b = dev.alloc(len(values), dtype)
    b.write(list(values))
    return b.read(numpy=False)


@NUMPY
@pytest.mark.parametrize("dtype", ["f32", "u32", "i32"])
def test_numpy_arrays_write_what_lists_write(dtype: str) -> None:
    dev = gpu.Device("edu-tiny")
    sources = [
        np.array([0.5, -1.25, 3.0e38, 1e-40, -0.0, 7.0], dtype=np.float64),
        np.array([0.5, -2.5, 3.25], dtype=np.float32),
        np.array([0, 1, -1, 2**31 - 1, -(2**31)], dtype=np.int64),
        np.array([0, 1, 2**32 - 1, 2**31], dtype=np.uint32),
        np.array([1, 2, 3], dtype=np.int8),
        np.array([True, False, True]),
        np.arange(12, dtype=np.int32).reshape(3, 4),
    ]
    for a in sources:
        flat = a.reshape(-1)
        try:
            want = _list_path(dev, flat.tolist(), dtype)
        except (OverflowError, ValueError, TypeError) as e:
            with pytest.raises(type(e)):
                dev.alloc(flat.size, dtype).write(a)
            continue
        got = dev.alloc(flat.size, dtype)
        got.write(a)
        assert got.read(numpy=False) == want, (a.dtype, dtype)
        assert dev.array(a, dtype).read(numpy=False) == want
    # Values out of the i32 range raise as with a list.
    with pytest.raises((OverflowError, ValueError)):
        dev.alloc(1, "i32").write(np.array([2**31], dtype=np.int64))
    with pytest.raises(ValueError, match="do not fit"):
        dev.alloc(2, dtype).write(np.zeros(3))


def test_buffer_protocol_objects_and_reads() -> None:
    dev = gpu.Device("edu-tiny")
    b = dev.alloc(4, "f32")
    b.write(array.array("f", [1.5, 2.5, -3.0, 4.0]))
    assert b.read(numpy=False) == [1.5, 2.5, -3.0, 4.0]
    raw = array.array("f", [9.0, 8.0]).tobytes()
    b.write(memoryview(raw).cast("f"))
    assert b.read(numpy=False)[:2] == [9.0, 8.0]
    # bytes give one value per byte, as before.
    u = dev.alloc(3, "u32").write(b"\x01\x02\xff")
    assert u.read(numpy=False) == [1, 2, 255]
    assert dev.array(array.array("i", [5, -6])).dtype == "i32"
    assert dev.array(array.array("d", [0.5])).dtype == "f32"
    r = b.read()
    if np is not None:
        assert isinstance(r, np.ndarray) and r.dtype == np.float32 and r.flags.writeable
    else:
        assert isinstance(r, list)
    # Plans upload buffers and arrays too; downloads stay lists.
    plan = gpu.Plan()
    dst = dev.alloc(4, "i32")
    plan.upload(dst, array.array("i", [1, -2, 3, -4]))
    plan.download(dst)
    assert dev.run_plan(plan).downloads[0] == [1, -2, 3, -4]


def test_bad_inputs_are_refused() -> None:
    with pytest.raises(TypeError, match="args must be a list"):
        simpipe.Simulator(EXIT0, "inorder-scalar", args="abc")
    with pytest.raises(TypeError, match="args must be strings"):
        simpipe.Simulator(EXIT0, "inorder-scalar", args=["prog", 5])  # type: ignore[list-item]
    with pytest.raises(TypeError, match="stdin must be bytes or str"):
        simpipe.Simulator(EXIT0, "inorder-scalar", stdin=5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="KEY=VALUE"):
        simpipe.Simulator(EXIT0, "inorder-scalar", env=["NOEQUALS"])
    with pytest.raises(ValueError, match="variable name"):
        simpipe.Simulator(EXIT0, "inorder-scalar", env={"A=B": "1"})
    with pytest.raises(TypeError, match="args must be a list"):
        simpipe.execute(EXIT0, args="abc")
    with pytest.raises(ValueError, match="chunk"):
        simpipe.Simulator(EXIT0, "inorder-scalar").run_until(10, chunk=0)
    with pytest.raises(TypeError, match="must be a list"):
        simpipe.sweep(EXIT0, "inorder-scalar", {"ooo.rob_size": "64"})
    dev = gpu.Device("edu-tiny")
    k = gpu.Kernel((ROOT / "examples/gpu/vector_add.simt").read_text())
    with pytest.raises(ValueError, match="1 to 3 dimensions"):
        dev.launch(k, grid=(1, 1, 1, 1), block=32)
    with pytest.raises(ValueError, match="checkpoint"):
        simpipe.execute(simpipe.Program.checkpoint(b"SIMPCKPT"))
    # What was accepted before still works.
    st = simpipe.run(ARGC, "inorder-scalar", args=("p", "a"), stdin="x", env={"K": 1})  # type: ignore[dict-item]
    assert st.exit_code == 2


def test_library_architecture_names_are_configurations() -> None:
    s = simpipe.Simulator(EXIT0, "edge-dual")
    assert s.config["cores"] == simpipe.arch.library.load("edge-dual").to_config()["cores"]
    assert s.run().exit_code == 0
    with pytest.raises(ValueError, match=r"simpipe\.arch\.library") as e:
        simpipe.Simulator(EXIT0, "no-such-machine")
    assert "ooo-medium" in str(e.value)
    gpus = simpipe.arch.library.names("gpu")
    if gpus:
        assert gpu.Device(gpus[0]).config.to_dict()
    with pytest.raises(ValueError, match="GPU preset or architecture"):
        gpu.Device("no-such-gpu")
    rows = simpipe.sweep(EXIT0, "edge-dual", [{"sim.max_insts": 0}], jobs=1)
    assert rows[0]["error"] is None


def test_compare_runs_at_most_one_configuration_per_cpu(monkeypatch) -> None:
    import importlib

    from simpipe import _pool

    sweep_mod = importlib.import_module("simpipe.sweep")

    seen = []
    real = _pool.pool_map

    def spy(fn, items, jobs, runs):  # type: ignore[no-untyped-def]
        seen.append(jobs)
        return real(fn, items, jobs, runs)

    monkeypatch.setattr(sweep_mod, "pool_map", spy)
    monkeypatch.setattr(os, "cpu_count", lambda: 2)
    rows = sweep_mod.compare(EXIT0, {f"c{i}": "inorder-scalar" for i in range(5)})
    assert seen == [2] and len(rows) == 5
    sweep_mod.compare(EXIT0, {"a": "inorder-scalar"}, jobs=3)
    assert seen[-1] == 3


def _cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "simpipe", *args], capture_output=True, text=True, timeout=120)


def test_python_cli_exec_passes_arguments_and_sweep_failures_fail(tmp_path: Path) -> None:
    prog = tmp_path / "argc.s"
    prog.write_text(ARGC)
    assert _cli("exec", str(prog), "--", "a", "b", "c").returncode == 4
    assert _cli("exec", str(prog)).returncode == 1
    ok = _cli("sweep", str(prog), "-p", "inorder-scalar", "--param", "sim.max_insts=0", "--", "x")
    assert ok.returncode == 0, ok.stderr
    bad = _cli("sweep", str(prog), "-p", "ooo-small", "--param", "ooo.rob_size=64,0")
    assert bad.returncode == 2, bad.stdout + bad.stderr
    assert "1 of 2 runs failed" in bad.stderr


def test_sampling_with_too_few_units_has_no_estimate() -> None:
    s = simpipe.Simulator(ROOT / "examples/riscv/mlp.s", "inorder-scalar", sim__max_insts=150)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = s.run_sampled(unit=1000, interval=1_000_000, warmup=0)
    assert r.units < 2
    assert r.ipc_estimate is None and r.rel_error_95 is None and r.cpi_ci95 is None
    assert any(issubclass(x.category, RuntimeWarning) and "too few sample units" in str(x.message) for x in w)
    with pytest.raises(ValueError, match="interval_insts must be >= 1"):
        simpipe.Simulator(EXIT0, "inorder-scalar").run_sampled(interval=0)


def test_json_results_carry_their_schema_version() -> None:
    st = simpipe.run(EXIT0, "inorder-scalar")
    assert st["schema_version"] == 1
    assert next(iter(st)) == "schema_version"
    assert "schema_version" not in st.flat()
    g = gpu.Device("edu-tiny")
    k = gpu.Kernel((ROOT / "examples/gpu/vector_add.simt").read_text())
    a = g.array([1.0] * 32)
    assert g.launch(k, grid=1, block=32, args=[a, a, a, 32])["schema_version"] == 1


def test_from_json_gives_the_records_of_wrap() -> None:
    text = simpipe._core.Simulation("{}", asm=EXIT0).run()
    st = Stats.from_json(text)
    assert st == Record.wrap(json.loads(text))
    assert isinstance(st.cores[0], Record) and isinstance(st.meta, Record)
    assert st.core.ipc == st["cores"][0]["ipc"]

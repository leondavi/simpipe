"""Stepped GPU launches, guest memory access, periodic callbacks, notebook
display and API documentation of the Python package."""

import ast
import inspect
from pathlib import Path

import pytest

import simpipe as sp
from simpipe import _core, gpu

ROOT = Path(__file__).resolve().parents[2]

SUM = """
.text
_start:
    la   t0, data
    la   t1, n
    lw   t1, 0(t1)
    li   a0, 0
loop:
    beqz t1, done
    lw   t2, 0(t0)
    add  a0, a0, t2
    addi t0, t0, 4
    addi t1, t1, -1
    j    loop
done:
    la   t3, total
    sw   a0, 0(t3)
    li   a7, 93
    ecall
.data
n:     .word 4
data:  .word 1, 2, 3, 4
total: .word 0
greeting: .string "hi there"
"""


def vector_add(dev, n=2048):
    k = gpu.Kernel.from_file(str(ROOT / "examples" / "gpu" / "vector_add.simt"))
    a = dev.array([float(i) for i in range(n)], "f32")
    b = dev.array([1.0] * n, "f32")
    c = dev.zeros(n, "f32")
    return k, (a, b, c), dict(grid=n // 256, block=256, args=[a, b, c, n])


# ------------------------------------------------------------ GPU stepping
def test_stepped_launch_matches_a_full_launch():
    dev = gpu.Device("edu-small")
    k, bufs, launch = vector_add(dev)
    want = dev.launch(k, **launch)
    want_out = bufs[2].read(numpy=False)

    dev2 = gpu.Device("edu-small")
    k, bufs, launch = vector_add(dev2)
    run = dev2.begin(k, **launch)
    assert dev2.busy and not run.done
    cycles = []
    while run.step(97):
        cycles.append(run.cycle)
        live = run.stats()
        assert live.cycles == run.cycle
    assert cycles == sorted(cycles) and cycles[0] == 97
    got = run.finish()
    assert not dev2.busy
    assert got.cycles == want.cycles
    assert got.thread_insts == want.thread_insts
    assert dev2.last_stats is got
    assert bufs[2].read(numpy=False) == want_out


def test_buffers_can_be_read_while_the_launch_runs():
    dev = gpu.Device("edu-small")
    k, (a, b, c), launch = vector_add(dev)
    run = dev.begin(k, **launch)
    assert run.read(c, 4, numpy=False) == [0.0, 0.0, 0.0, 0.0]
    seen_partial = False
    while run.step(50):
        vals = run.read(c, numpy=False)
        done = sum(1 for i, v in enumerate(vals) if v == i + 1.0)
        seen_partial |= 0 < done < len(vals)
    assert seen_partial, "some but not all results are visible mid-launch"
    run.finish()
    assert c.read(3, numpy=False) == [1.0, 2.0, 3.0]
    with pytest.raises(ValueError):
        run.read(c, c.count + 1)


def test_a_busy_device_refuses_other_calls_until_the_launch_ends():
    dev = gpu.Device("edu-tiny")
    k, (a, b, c), launch = vector_add(dev, 256)
    run = dev.begin(k, **launch)
    with pytest.raises(RuntimeError, match="in progress"):
        c.read()
    with pytest.raises(RuntimeError, match="in progress"):
        dev.launch(k, **launch)
    with pytest.raises(RuntimeError, match="already in progress"):
        dev.begin(k, **launch)
    run.step(10)
    run.abandon()
    assert not dev.busy and run.done
    with pytest.raises(RuntimeError, match="over"):
        run.step(1)
    with pytest.raises(RuntimeError, match="over"):
        run.finish()
    run.abandon()  # no-op once over
    # The device works again, and a new launch gives the full results.
    st = dev.launch(k, **launch)
    assert st.cycles > 0 and c.read(2, numpy=False) == [1.0, 2.0]


def test_context_manager_and_dropping_free_the_device():
    dev = gpu.Device("edu-tiny")
    k, _, launch = vector_add(dev, 256)
    with dev.begin(k, **launch) as run:
        run.step(5)
        assert dev.busy
    assert not dev.busy
    run = dev.begin(k, **launch)
    del run
    import gc

    gc.collect()
    assert not dev.busy


def test_launch_run_with_callback():
    dev = gpu.Device("edu-small")
    k, _, launch = vector_add(dev)
    full = dev.launch(k, **launch)
    seen = []
    st = dev.begin(k, **launch).run_with(lambda r: seen.append(r.cycle), every=200)
    assert st.cycles == full.cycles
    assert seen and all(c % 200 == 0 for c in seen)
    early = dev.begin(k, **launch).run_with(lambda r: r.cycle < 400, every=200)
    assert early.cycles == 400 and not dev.busy


def test_kernel_errors_surface_from_step():
    dev = gpu.Device("edu-tiny", max_cycles=50)
    k, _, launch = vector_add(dev, 256)
    run = dev.begin(k, **launch)
    with pytest.raises(RuntimeError):
        while run.step(20):
            pass
    assert run.done
    with pytest.raises(RuntimeError):
        run.finish()
    assert not dev.busy


def test_cores_snapshot_of_a_stepped_launch():
    dev = gpu.Device("edu-tiny")
    # SG 1 of each WG spins before the barrier; SG 0 arrives at once.
    k = gpu.Kernel(
        """
.kernel late
    mov r1, %lid.x
    shr r1, r1, 3
    mov r2, 0
    cmp.eq.u32 p0, r1, 0
    @p0 bra SYNC
SPIN:
    add r2, r2, 1
    cmp.lt.u32 p1, r2, 30
    @p1 bra SPIN
SYNC:
    barrier.wait 0
    add r3, r2, 1
"""
    )
    run = dev.begin(k, grid=1, block=16)
    snap = run.cores()
    assert snap["cycle"] == 0 and snap["exec_model"] == "simt" and len(snap["cus"]) == 1
    while snap["cus"][0]["states"]["barrier"] == 0:
        assert run.step(1)
        snap = run.cores(cu=0)
    cu = snap["cus"][0]
    assert cu["resident_wgs"] == 1 and cu["live_sgs"] == 2
    assert cu["wgs"][0]["barriers"] == [{"kind": "barrier", "id": 0, "arrived": 1, "expected": 2, "waiting": 1}]
    sgs = [sg for sched in cu["schedulers"] for sg in sched["sgs"]]
    waiting = [sg for sg in sgs if sg["state"] == "barrier"]
    assert len(waiting) == 1 and waiting[0]["barrier"] == 0 and waiting[0]["stall"] == "barrier"
    assert waiting[0]["instr"].startswith("barrier.wait")
    assert all(sg["active_lanes"] == 8 and sg["pc"] in snap["instrs"] for sg in sgs)
    assert waiting[0]["recent_pcs"][-1] == waiting[0]["pc"]
    # Run to the end: the final state has no resident WGs.
    while run.step(50):
        pass
    fin = run.cores()
    assert fin["done"] and fin["wgs_done"] == 1 and fin["cus"][0]["resident_wgs"] == 0
    assert sum(c["insts"] for c in fin["cus"]) == run.finish().warp_insts
    with pytest.raises(RuntimeError, match="over"):
        run.cores()


# ------------------------------------------------------------ guest memory
def test_symbols_and_memory_reads():
    sim = sp.Simulator(SUM, "ooo-small")
    assert sim.symbol("data") == sim.symbols()["data"]
    assert sim.read_array("data", 4, "u32") == [1, 2, 3, 4]
    assert sim.read_int("n", 4) == 4
    assert sim.read_int("data+8", 4) == 3
    assert sim.read_cstring("greeting") == "hi there"
    st = sim.run()
    assert st.exit_code == 10
    assert sim.read_int("total", 4) == 10
    with pytest.raises(KeyError, match="did you mean"):
        sim.symbol("totl")


def test_memory_writes_change_the_input():
    sim = sp.Simulator(SUM, "inorder-scalar")
    sim.write_array("data", [100, 20, 3], "u32")
    sim.write_int("n", 3, size=4)
    assert sim.run().exit_code == 123
    sim = sp.Simulator(SUM, "inorder-scalar")
    sim.write_mem(sim.symbol("data"), (5).to_bytes(4, "little"))
    assert sim.read_mem("data", 8) == bytes([5, 0, 0, 0, 2, 0, 0, 0])
    sim.write_int("data", -1, size=4)
    assert sim.read_int("data", 4, signed=True) == -1
    assert sim.read_int("data", 4) == 0xFFFFFFFF
    with pytest.raises(ValueError):
        sim.write_int("data", 1 << 40, size=4)
    with pytest.raises(ValueError):
        sim.read_int("data", 3)
    with pytest.raises(ValueError, match="no core"):
        sim.read_mem(0, 4, core=5)
    f = sp.Simulator(SUM, "inorder-scalar")
    f.write_array(0x80000, [1.5, -2.25], "f64")
    assert f.read_array(0x80000, 2, "f64") == [1.5, -2.25]


def test_run_with_gives_the_same_results_and_can_stop():
    base = sp.Simulator(sp.Program.file(ROOT / "examples/riscv/dep_chain.s"), "ooo-small").run()
    sim = sp.Simulator(sp.Program.file(ROOT / "examples/riscv/dep_chain.s"), "ooo-small")
    ipc = []
    st = sim.run_with(lambda s: ipc.append(s.stats.ipc), every=3000)
    assert (st.cycles, st.insts) == (base.cycles, base.insts)
    assert len(ipc) >= base.cycles // 3000
    sim = sp.Simulator(sp.Program.file(ROOT / "examples/riscv/dep_chain.s"), "ooo-small")
    st = sim.run_with(lambda s: s.cycle < 6000, every=3000)
    assert st.cycles == 6000 and not sim.done
    with pytest.raises(ValueError):
        sim.run_with(print, every=0)


# --------------------------------------------------------- notebook display
def test_html_representations():
    st = sp.run(SUM, "ooo-small")
    html = st._repr_html_()
    assert html.startswith("<div") and "IPC" in html and "Top-down" in html
    assert f"{st.cycles:,}" in html
    dev = gpu.Device("edu-tiny")
    k, _, launch = vector_add(dev, 256)
    g = dev.launch(k, **launch)
    gh = g._repr_html_()
    assert "cycles" in gh and f"{g.cycles:,}" in gh and "SIMD efficiency" in gh
    # Values are escaped.
    st["config_name"] = "<b>x</b>"
    assert "<b>x</b>" not in st._repr_html_()


# ------------------------------------------------------------ documentation
def _public(obj):
    for name, member in inspect.getmembers(obj):
        if name.startswith("_") and name not in ("__init__",):
            continue
        yield name, member


def test_every_public_function_and_class_has_a_docstring():
    import simpipe.config, simpipe.gpu, simpipe.legacy, simpipe.multicore, simpipe.sim, simpipe.simpoint, simpipe.stats, simpipe.sweep  # noqa: E401

    missing = []
    mods = (simpipe.config, simpipe.gpu, simpipe.legacy, simpipe.multicore, simpipe.sim, simpipe.simpoint, simpipe.stats, simpipe.sweep, sp)
    for mod in mods:
        for name, obj in _public(mod):
            if getattr(obj, "__module__", None) != mod.__name__:
                continue
            if inspect.isfunction(obj) or inspect.isclass(obj):
                if not inspect.getdoc(obj):
                    missing.append(f"{mod.__name__}.{name}")
            if inspect.isclass(obj):
                for mname, m in vars(obj).items():
                    if mname.startswith("_") and mname != "__init__":
                        continue
                    f = m.fget if isinstance(m, property) else getattr(m, "__func__", m)
                    if callable(f) or isinstance(m, property):
                        if not (f.__doc__ or "").strip() and not (mname == "__init__" and obj.__doc__):
                            missing.append(f"{mod.__name__}.{name}.{mname}")
    assert not missing, f"undocumented: {missing}"


def test_core_members_have_docstrings_and_stubs():
    stub = ast.parse((ROOT / "src_py" / "simpipe" / "_core.pyi").read_text())
    stubbed = {}
    for node in stub.body:
        if isinstance(node, ast.FunctionDef):
            stubbed[node.name] = None
        elif isinstance(node, ast.ClassDef):
            stubbed[node.name] = {n.name for n in node.body if isinstance(n, ast.FunctionDef)}
    missing_doc, missing_stub = [], []
    for name, obj in vars(_core).items():
        if name.startswith("_"):
            continue
        if name not in stubbed:
            missing_stub.append(name)
        if not (getattr(obj, "__doc__", None) or "").strip():
            missing_doc.append(name)
        if inspect.isclass(obj):
            for mname, m in vars(obj).items():
                if mname.startswith("_"):
                    continue
                if mname not in (stubbed.get(name) or set()):
                    missing_stub.append(f"{name}.{mname}")
                if not (getattr(m, "__doc__", None) or "").strip():
                    missing_doc.append(f"{name}.{mname}")
    assert not missing_stub, f"not in _core.pyi: {missing_stub}"
    assert not missing_doc, f"no docstring: {missing_doc}"


def test_the_api_reference_covers_every_public_module():
    import pkgutil

    import simpipe

    public = {f"simpipe.{m.name}" for m in pkgutil.iter_modules(simpipe.__path__) if not m.name.startswith("_") and m.name != "cli"}
    tree = ast.parse((ROOT / "docs" / "tools" / "python_api.py").read_text())
    listed = next(
        ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "MODULES"
    )
    # Listed submodules (``simpipe.hw.examples``) must belong to a public package.
    extra = {m for m in set(listed) - public if m.rsplit(".", 1)[0] not in public}
    assert public <= set(listed) and not extra, (
        f"docs/tools/python_api.py MODULES: missing {public - set(listed)}, extra {extra}"
    )


# ------------------------------------------------------------ version check
VERSION_FILES = [
    "Cargo.toml",
    "pyproject.toml",
    "Cargo.lock",
    "CITATION.cff",
    "README.md",
    "src_rs/simpipe-cli/Cargo.toml",
    "src_rs/simpipe-ui/src/app.rs",
    "docs/guide/src/cite.md",
]


def _check_versions(root):
    import subprocess
    import sys

    script = ROOT / "scripts" / "check_versions.py"
    return subprocess.run(
        [sys.executable, str(script), "--root", str(root)], capture_output=True, text=True, check=False
    )


def test_every_version_string_agrees():
    r = _check_versions(ROOT)
    assert r.returncode == 0, r.stderr
    assert sp.__version__ in r.stdout


def test_the_version_check_reports_a_copy_that_disagrees(tmp_path):
    for rel in VERSION_FILES:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes((ROOT / rel).read_bytes())
    py = tmp_path / "pyproject.toml"
    py.write_text(py.read_text().replace(f'version = "{sp.__version__}"', 'version = "9.9.9"', 1))
    r = _check_versions(tmp_path)
    assert r.returncode == 1
    assert "pyproject.toml [project] version: 9.9.9" in r.stderr

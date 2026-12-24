"""Tests of the simpipe Python API (requires the extension: `maturin develop`)."""

import json
from pathlib import Path

import pytest

import simpipe as sp
from simpipe import gpu, legacy

ROOT = Path(__file__).resolve().parents[2]

LOOP = """
.text
_start:
    li t0, 2000
1:  addi a0, a0, 1
    addi a1, a1, 2
    addi t0, t0, -1
    bnez t0, 1b
    la a1, msg
    li a0, 1
    li a2, 3
    li a7, 64
    ecall
    li a0, 7
    li a7, 93
    ecall
.data
msg: .string "ok\\n"
"""


def test_presets_and_config_paths():
    names = [n for n, _ in sp.presets()]
    assert {"ooo-medium", "inorder-scalar", "simpipe-mt"} <= set(names)
    cfg = sp.Config.preset("ooo-small", ooo__rob_size=80)
    assert cfg["ooo.rob_size"] == 80
    cfg["bpred.kind"] = "gshare"
    cfg.set("mem.l3", None)
    assert cfg.get("mem.l3") is None
    with pytest.raises(KeyError):
        cfg["ooo.no_such_key"]
    cfg.validate()
    assert sp.Config.from_dict({"preset": "ooo-small", "ooo": {"rob_size": 70}})["ooo.fetch_width"] == 2
    bad = sp.Config.preset("ooo-small").set("ooo.rob_size", 0)
    with pytest.raises(ValueError):
        bad.validate()


def test_run_asm_and_stats():
    sim = sp.Simulator(LOOP, "ooo-medium")
    st = sim.run()
    assert st.exit_code == 7
    assert sim.output == "ok\n"
    assert st.insts == st.core.insts > 8000
    assert 0 < st.ipc <= 4
    fr = st.topdown()
    assert abs(sum(fr.values()) - 1.0) < 1e-6
    assert st.cache("l1d") is not None
    assert "IPC" in sim.report()
    flat = st.flat()
    assert flat["ipc"] == pytest.approx(st.ipc)


def test_functional_matches_timing():
    n, code, out = sp.execute(LOOP)
    st = sp.run(LOOP, "inorder-dual")
    assert (code, out) == (7, "ok\n")
    assert st.insts == n


def test_step_and_inspection():
    sim = sp.Simulator(LOOP, "ooo-small", sim__pipeview_capacity=64)
    assert sim.step(100)
    assert sim.cycle >= 100
    regs = sim.regs()
    assert "a0" in regs and "pc" in regs
    st = sim.run()
    assert sim.done and st.stop_reason == "program exited"
    pv = sim.pipeview()
    assert len(pv) == 64 and pv[-1].disasm
    assert sim.kanata().startswith("Kanata")
    assert sim.disasm(sim.symbols()["_start"], 2)[0][1].startswith("li")


def test_parallel_sweep():
    rows = sp.sweep(LOOP, "ooo-medium", {"ooo.rename_width": [1, 2, 4], "bpred.kind": ["bimodal", "tage"]}, jobs=4)
    assert len(rows) == 6 and all(r["error"] is None for r in rows)
    by = {(r["ooo.rename_width"], r["bpred.kind"]): r["ipc"] for r in rows}
    assert by[(1, "tage")] < by[(2, "tage")] <= by[(4, "tage")] + 1e-9
    assert by[(1, "tage")] <= 1.0 + 1e-9
    txt = sp.table(rows, ["ooo.rename_width", "bpred.kind", "ipc"])
    assert "ipc" in txt
    bad = sp.sweep(LOOP, "ooo-medium", {"ooo.rob_size": [0]})
    assert bad[0]["error"]


def test_assembler_helpers():
    p = sp.assemble("_start: addi a0, zero, 42\n ret")
    assert p["entry"] == p["symbols"]["_start"]
    word = int.from_bytes(p["sections"][0][1][:4], "little")
    assert sp.disassemble(word) == "li a0, 42"
    with pytest.raises(ValueError):
        sp.assemble("bogus x1, x2")


def test_legacy_trace_and_mapping():
    trace = ROOT / "data" / "histtab_tid_0_ctr_0.csv"
    st = legacy.run(str(trace), NUM_THREADS=2, ISSUE_POLICY="RR", NUM_STAGES=5)
    assert st.insts == 2 * 49
    cfg = legacy.to_config(NUM_THREADS=4, FORWARD_EN=True, BP_EN=True)
    assert cfg["inorder.threads"] == 4 and cfg["inorder.forwarding"] is True
    assert cfg["bpred.kind"] == "bimodal"
    rows = legacy.regression(str(trace), [("NUM_THREADS", [1, 2]), ("ISSUE_POLICY", ["RR", "EVENT"])])
    assert len(rows) == 4 and all(r["IPC"] > 0 for r in rows)


def test_gpu_vector_add_and_stats():
    src = (ROOT / "examples" / "gpu" / "vector_add.simt").read_text()
    k = gpu.Kernel(src)
    assert k.name and k.regs_used > 0
    dev = gpu.Device("edu-small")
    n = 1000
    a = dev.array([float(i) for i in range(n)], "f32")
    b = dev.array([2.0 * i for i in range(n)], "f32")
    c = dev.zeros(n, "f32")
    params = [a, b, c, n]
    st = dev.launch(k, grid=(n + 127) // 128, block=128, args=params)
    out = c.read(numpy=False)
    assert out[:4] == [0.0, 3.0, 6.0, 9.0] and out[-1] == pytest.approx(3.0 * (n - 1))
    assert st.cycles > 0
    blocks, limiter, frac = dev.occupancy(k, 128)
    assert blocks >= 1 and 0 < frac <= 1 and limiter


def test_gpu_execution_models():
    k = gpu.Kernel.from_file(str(ROOT / "examples" / "gpu" / "warp_shuffle_reduce.simt"))
    n = 3000
    sums, stats = [], {}
    for model in ["simt", "its", "mimd"]:
        dev = gpu.Device("edu-small", exec_model=model, mimd__coalesce_window=2)
        data = dev.array([i % 17 for i in range(n)], "u32")
        out = dev.zeros(1, "u32")
        st = dev.launch(k, grid=(n + 255) // 256, block=256, args=[data, out, n])
        sums.append(out.read(numpy=False)[0])
        stats[model] = st
    assert sums == [sum(i % 17 for i in range(n))] * 3
    assert stats["simt"]["exec_model"] == "simt" and stats["mimd"]["exec_model"] == "mimd"
    assert stats["mimd"]["collectives"] > 0 and stats["mimd"]["simd_efficiency"] == 1.0
    assert stats["mimd"]["issue_units_per_sm"] == 32
    assert len(stats["its"]["lane_activity"]) == 33
    assert stats["simt"]["thread_insts"] == stats["mimd"]["thread_insts"]
    with pytest.raises(ValueError):
        gpu.Device("edu-small", exec_model="vliw")


def test_gpu_errors():
    with pytest.raises(ValueError):
        gpu.Kernel(".kernel broken\n  addd r0, r1, r2\n")


def test_gpu_out_of_memory_and_buffer_overrun():
    dev = gpu.Device("edu-tiny")
    # Out of device memory is an error and leaves the device usable.
    with pytest.raises(ValueError, match="out of memory"):
        dev.alloc(2**31)
    a = dev.array([1.0] * 64)  # 256 bytes, the allocation alignment
    b = dev.array([2.0] * 64)
    k = gpu.Kernel("ld.param r0, [0]\nmov r1, %tid.x\nshl r1, r1, 2\nadd r1, r1, r0\nst.global.u32 [r1], r1\n")
    dev.launch(k, grid=1, block=64, args=[a])
    # One element past the end of `a` is reported, not written into `b`.
    with pytest.raises(RuntimeError, match="out-of-bounds global access"):
        dev.launch(k, grid=1, block=65, args=[a])
    assert b.read(numpy=False) == [2.0] * 64


def test_gpu_buffers_and_launch_arguments():
    dev = gpu.Device("edu-tiny")
    # An int first must not turn the whole buffer into integers.
    mixed = dev.array([1, 2.5, 3])
    assert mixed.dtype == "f32" and mixed.read(numpy=False) == [1.0, 2.5, 3.0]
    assert dev.array([1, 2, 3]).dtype == "i32"
    # A generator is read once, completely.
    assert dev.array(float(i) for i in range(3)).read(numpy=False) == [0.0, 1.0, 2.0]
    with pytest.raises(ValueError):
        mixed.read(4)  # past the end of the buffer
    assert mixed.read(2, numpy=False) == [1.0, 2.5]
    k = gpu.Kernel("ld.param r0, [0]\nld.param r1, [1]\nld.param r2, [2]\nst.global.u32 [r0], r1\nst.global.u32 [r0+4], r2\n")
    out = dev.zeros(2, "u32")
    dev.launch(k, grid=1, block=1, args=[out, -1, True])
    assert out.read(numpy=False) == [0xFFFFFFFF, 1]
    with pytest.raises(ValueError):
        dev.launch(k, grid=1, block=1, args=[out, 2**32, 0])
    with pytest.raises(TypeError):
        dev.launch(k, grid=1, block=1, args=[out, "x", 0])
    try:
        import numpy as np
    except ModuleNotFoundError:
        return
    dev.launch(k, grid=1, block=1, args=[out, np.int64(7), np.float32(1.5)])
    assert out.read(numpy=False) == [7, 0x3FC00000]


def test_sampled_simulation():
    src = (ROOT / "examples" / "riscv" / "dep_chain.s").read_text()
    sim = sp.Simulator(src, "ooo-medium")
    s = sim.run_sampled(unit=1000, interval=8000, warmup=500)
    full = sp.run(src, "ooo-medium")
    assert s.total_insts == full.insts
    assert s.units >= 3
    assert abs(s.ipc_estimate - full.ipc) / full.ipc < 0.15


def test_gpu_kernel_from_spirv_and_file():
    spv = ROOT / "examples" / "gpu" / "opencl" / "vector_add.spv"
    k = gpu.Kernel.from_spirv(spv.read_bytes())
    assert k.name == "vector_add" and ".kernel vector_add" in k.simt_source
    k2 = gpu.Kernel.from_file(str(spv))
    assert k2.simt_source == k.simt_source
    simt = gpu.Kernel.from_file(str(ROOT / "examples" / "gpu" / "vector_add.simt"))
    assert simt.name == "vector_add"
    dev = gpu.Device("edu-small")
    n = 300
    a = dev.array([float(i) for i in range(n)], "f32")
    b = dev.array([1.5] * n, "f32")
    c = dev.zeros(n, "f32")
    dev.launch(k, grid=2, block=256, args=[a, b, c, n])
    assert c.read(numpy=False)[:3] == [1.5, 2.5, 3.5]


@pytest.mark.skipif(not gpu.opencl_available(), reason="no SPIR-V capable clang (pip install ziglang)")
def test_gpu_kernel_from_opencl():
    src = """
    __kernel void scale(__global float *x, float s, int n) {
        int i = get_global_id(0);
        if (i < n) x[i] = x[i] * s;
    }
    """
    k = gpu.Kernel.from_opencl(src)
    assert k.name == "scale" and "mul.f32" in k.simt_source
    dev = gpu.Device("edu-tiny")
    x = dev.array([1.0, 2.0, 3.0, 4.0], "f32")
    dev.launch(k, grid=1, block=8, args=[x, 2.0, 4])
    assert x.read(numpy=False) == [2.0, 4.0, 6.0, 8.0]
    k2 = gpu.Kernel.from_file(str(ROOT / "examples" / "gpu" / "opencl" / "matmul_tiled.cl"), name="matmul_naive")
    assert k2.name == "matmul_naive"
    with pytest.raises(ValueError):
        gpu.Kernel.from_opencl("__kernel void k(__global int *o) { o[0] = nope; }")


ECHO = """
.data
buf: .space 64
.text
_start:
    li a0, 0
    la a1, buf
    li a2, 64
    li a7, 63
    ecall
    mv a2, a0
    li a0, 1
    la a1, buf
    li a7, 64
    ecall
    li a0, 0
    li a7, 93
    ecall
"""


def test_stdin_reaches_the_program():
    prog = sp.Program.asm(ECHO)
    assert sp.execute(prog, stdin="hello")[2] == "hello"
    sim = sp.Simulator(prog, "ooo-small", stdin=b"bytes in", env={"FOO": "1"})
    sim.run()
    assert sim.output == "bytes in"


ARGV0_LEN = """
.text
_start:
    ld t0, 8(sp)
    li a0, 0
1:  lbu t1, 0(t0)
    beqz t1, 2f
    addi a0, a0, 1
    addi t0, t0, 1
    j 1b
2:  li a7, 93
    ecall
"""


def test_results_are_self_describing_and_location_independent(tmp_path):
    prog = tmp_path / "argv0.s"
    prog.write_text(ARGV0_LEN)
    st = sp.run(prog, "ooo-small")
    # argv[0] is the file name, not the host directory it lives in.
    assert st.exit_code == len("argv0.s")
    assert sp.execute(prog)[1] == len("argv0.s")
    m = st.meta
    assert m.programs[0].name == "argv0.s" and m.programs[0].kind == "riscv-asm"
    assert len(m.programs[0].sha256) == 64 and len(m.config_sha256) == 64
    assert m.config["name"] == "ooo-small"
    assert m.simpipe_version == sp.__version__
    assert not any(k.startswith("meta") for k in st.flat())


def test_multicore_metrics_cover_every_core():
    cfg = sp.Config.preset("ooo-small", cores=2, sim__max_insts=20000)
    prog = ROOT / "examples/riscv/mlp.s"
    st = sp.run(prog, cfg)
    assert st.cache("l1d") is None and st.cache("l1d.0") is not None
    acc = sum(c.accesses for c in st.caches if c.name.startswith("l1d."))
    miss = sum(c.misses for c in st.caches if c.name.startswith("l1d."))
    assert st.level_miss_rate("l1d") == pytest.approx(miss / acc)
    assert st.level_miss_rate("l9") is None
    mp = sum(c.bpred.mispredicts for c in st.cores)
    assert st.branch_mpki() == pytest.approx(mp * 1000 / st.insts)
    rows = sp.sweep(prog, cfg, {"ooo.rob_size": [cfg["ooo.rob_size"]]})
    assert rows[0]["error"] is None
    assert rows[0]["l1d_miss_rate"] == pytest.approx(st.level_miss_rate("l1d"))
    assert rows[0]["branch_mpki"] == pytest.approx(st.branch_mpki())


def test_python_cli_options_after_the_program(tmp_path, capsys):
    from simpipe import cli

    prog = tmp_path / "argv0.s"
    prog.write_text(ARGV0_LEN)
    conf = tmp_path / "c.json"
    conf.write_text('{"ooo": {"rob_size": 99}}')
    # Options after the program, a -c file over -p, program arguments after `--`.
    assert cli.main(["run", str(prog), "-c", str(conf), "-p", "ooo-small", "--", "x"]) == len("argv0.s")
    assert "ooo-small" in capsys.readouterr().err
    # Errors: a message and status 2, no traceback.
    assert cli.main(["run", str(tmp_path / "missing.s")]) == 2
    assert "simpipe-py:" in capsys.readouterr().err


CAT = """
_start:
    li a0, -100
    la a1, path
    li a2, 0
    li a7, 56
    ecall
    bltz a0, out
    la a1, buf
    li a2, 64
    li a7, 63
    ecall
    mv a2, a0
    li a0, 1
    la a1, buf
    li a7, 64
    ecall
out:
    li a0, 0
    li a7, 93
    ecall
.data
path: .asciz "/in/data.txt"
buf: .space 64
"""


def test_read_only_files_reach_the_program(tmp_path):
    prog = sp.Program.asm(CAT)
    assert sp.execute(prog, files={"/in/data.txt": b"from bytes"})[2] == "from bytes"
    host = tmp_path / "data.txt"
    host.write_bytes(b"from a host file")
    sim = sp.Simulator(prog, "ooo-small", files={"/in/data.txt": host})
    sim.run()
    assert sim.output == "from a host file"
    # Without the file the open fails and nothing is printed.
    assert sp.execute(prog)[2] == ""


def test_config_save_follows_the_extension(tmp_path):
    cfg = sp.Config.preset("inorder-scalar", ooo__rob_size=77)  # inorder-scalar has no L3
    cfg["mem.l2"] = None
    for name in ("c.toml", "c.json", "c.cfg"):
        path = tmp_path / name
        cfg.save(path)
        text = path.read_text()
        if name.endswith(".toml"):
            assert text.lstrip().startswith("name = ") and "l3 = false" in text, text[:200]
        else:
            assert json.loads(text)["mem"]["l3"] is None
        back = sp.Config.from_file(path)
        assert back == cfg, name
        assert back["mem.l2"] is None and back["mem.l3"] is None and back["ooo.rob_size"] == 77
    # The engine reads the saved TOML as the same configuration.
    sim = sp.Simulator(LOOP, sp.Config.from_file(tmp_path / "c.toml"))
    assert json.loads(sim._sim.config_json()) == cfg.to_dict()
    g = sp.GpuConfig.preset("edu-small", num_sms=3)
    g.save(tmp_path / "g.toml")
    assert sp.GpuConfig.from_file(tmp_path / "g.toml") == g


def test_sweep_passes_program_inputs(tmp_path):
    host = tmp_path / "data.txt"
    host.write_bytes(b"swept")
    rows = sp.sweep(CAT, "ooo-small", {"ooo.rob_size": [32, 64]}, files={"/in/data.txt": host}, keep_stats=True)
    assert [r["error"] for r in rows] == [None, None]
    assert all(r["stats"]["exit_code"] == 0 and r["insts"] > 20 for r in rows)
    rows = sp.sweep(ECHO, "ooo-small", {"ooo.rob_size": [32]}, stdin="abc", env={"X": "1"}, keep_stats=True)
    assert rows[0]["error"] is None and rows[0]["stats"]["insts"] > 0
    # A prefetcher object is one value of the axis.
    pf = [{"kind": "none"}, {"kind": "stride", "degree": 2, "table": 16}]
    rows = sp.sweep(LOOP, "ooo-small", {"mem.l1d.prefetcher": pf})
    assert [r["error"] for r in rows] == [None, None]


def test_python_cli_prints_output_before_the_report(tmp_path):
    import subprocess
    import sys

    prog = tmp_path / "loop.s"
    prog.write_text(LOOP)
    out = subprocess.run(
        [sys.executable, "-m", "simpipe", "run", str(prog), "-p", "ooo-small"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    ).stdout
    assert out.index("ok\n") < out.index("simpipe report"), out[:300]

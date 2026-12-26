"""Tests of the simpipe Python API (requires the extension: `maturin develop`)."""

import json
import os
import warnings
from pathlib import Path

import pytest

import simpipe as sp
from simpipe import gpu, legacy

ROOT = Path(__file__).resolve().parents[2]
LEGACY_TRACE = ROOT / "examples" / "legacy" / "traces" / "histtab_tid_0_ctr_0.csv"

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


def test_a_prefetcher_kind_applies_before_its_parameters(tmp_path):
    deg, kind = "mem.l1d.prefetcher.degree", "mem.l1d.prefetcher.kind"
    # In a list of overrides the kind goes first, wherever it is.
    for values in ({deg: 8, kind: "next_line"}, {kind: "next_line", deg: 8}):
        cfg = sp.Config.preset("ooo-medium").update(values)
        assert cfg["mem.l1d.prefetcher"] == {"kind": "next_line", "degree": 8}
        cfg.validate()
        assert cfg["mem.l1d.prefetcher"] == {"kind": "next_line", "degree": 8}
    cfg = sp.Config.preset("ooo-medium", mem__l1d__prefetcher__degree=5, mem__l1d__prefetcher__kind="stream")
    assert cfg["mem.l1d.prefetcher.kind"] == "stream" and cfg["mem.l1d.prefetcher.degree"] == 5
    # A kind change by itself resets the parameters to the kind's defaults
    # (the same kind keeps them), as in the engine.
    cfg = sp.Config.preset("ooo-medium").set(deg, 3).set(kind, "stride")
    assert cfg["mem.l1d.prefetcher.degree"] == 3
    cfg.set(kind, "best_offset")
    assert cfg["mem.l1d.prefetcher"] == json.loads(sp._core.prefetcher_default("best_offset"))
    # A parameter the new kind lacks is a clear error.
    with pytest.raises(KeyError, match="the `next_line` prefetcher has no parameter `table`"):
        sp.Config.preset("ooo-medium").update({"mem.l1d.prefetcher.table": 128, kind: "next_line"})
    # A file whose prefetcher has another kind than the preset's.
    f = tmp_path / "pf.json"
    f.write_text(json.dumps({"mem": {"l1d": {"prefetcher": {"kind": "stream", "degree": 6}}}}))
    cfg = sp.Config.from_file(f)
    assert cfg["mem.l1d.prefetcher.kind"] == "stream" and cfg["mem.l1d.prefetcher.degree"] == 6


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


def test_warm_up_past_the_program_exit_warns():
    # The loop runs about 8000 instructions: a longer warm-up leaves nothing
    # to time, which is a RuntimeWarning and an entry in meta.warnings.
    with pytest.warns(RuntimeWarning, match="exited during the warm-up"):
        st = sp.run(LOOP, "ooo-small", sim__warmup_insts=1_000_000)
    assert st.insts == 0 and st.exit_code == 7
    assert "sim.warmup_insts = 1000000" in st.meta.warnings[0]
    with pytest.warns(RuntimeWarning, match="exited during the fast-forward"):
        sp.run(LOOP, "ooo-small", sim__fast_forward_insts=1_000_000)
    # A shorter warm-up warns of nothing.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        st = sp.run(LOOP, "ooo-small", sim__warmup_insts=1_000)
    assert st.insts > 0 and "warnings" not in st.meta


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
    trace = LEGACY_TRACE
    st = legacy.run(str(trace), NUM_THREADS=2, ISSUE_POLICY="RR", NUM_STAGES=5)
    assert st.insts == 2 * 49
    cfg = legacy.to_config(NUM_THREADS=4, FORWARD_EN=True, BP_EN=True)
    assert cfg["inorder.threads"] == 4 and cfg["inorder.forwarding"] is True
    assert cfg["bpred.kind"] == "bimodal"
    rows = legacy.regression(str(trace), [("NUM_THREADS", [1, 2]), ("ISSUE_POLICY", ["RR", "EVENT"])])
    assert len(rows) == 4 and all(r["IPC"] > 0 for r in rows)
    assert list(rows[1]) == ["NUM_THREADS", "ISSUE_POLICY", "IPC", "TICKS", "COMMITTED_INSTS", "MISPREDICTS"]
    assert (rows[1]["NUM_THREADS"], rows[1]["ISSUE_POLICY"]) == (1, "EVENT")


LEGACY_REFERENCE = ROOT / "src_rs" / "simpipe-core" / "tests" / "data" / "legacy_v1_reference.json"


def test_legacy_matches_the_recorded_python_mapper():
    """The engine-backed module gives what the former pure-Python mapper gave."""
    ref = json.loads(LEGACY_REFERENCE.read_text())
    trace = LEGACY_TRACE
    assert legacy.DEFAULTS == ref["defaults"] and list(legacy.DEFAULTS) == list(ref["defaults"])
    assert [[k, v] for k, v in legacy.RGR] == ref["rgr"]
    base = sp.Config.preset("simpipe-mt")
    keys = list(base.keys())
    for case in ref["cases"]:
        cfg = legacy.to_config(**case["params"])
        assert list(cfg.keys()) == keys
        changes = {k: cfg[k] for k in keys if cfg[k] != base[k]}
        assert changes == case["config_changes"], case["params"]
        for want in case["runs"]:
            st = legacy.run(trace, max_insts=want["max_insts"], **case["params"])
            got = {"max_insts": want["max_insts"], "cycles": st.cycles, "insts": st.insts, "ipc": st.ipc, "mispredicts": st.core["bpred"]["mispredicts"]}
            assert got == want, case["params"]
    rows = legacy.regression(trace, jobs=3)
    cols = ref["regression"]["columns"]
    assert [[r[c] for c in cols] for r in rows] == ref["regression"]["rows"]
    assert all(list(r) == cols for r in rows)


def test_legacy_parameters_errors_and_options():
    trace = str(LEGACY_TRACE)
    assert [p["name"] for p in legacy.PARAMS] == list(legacy.DEFAULTS)
    assert next(p for p in legacy.PARAMS if p["name"] == "NUM_THREADS")["aliases"] == ["NUM_THREAD"]
    with pytest.raises(KeyError, match="did you mean `NUM_STAGES`"):
        legacy.to_config(NUM_STAGE=3)
    with pytest.raises(KeyError):
        legacy.regression(trace, [("BOGUS", [1])])
    with pytest.raises(ValueError, match="NUM_THREADS: expected an integer 1..256"):
        legacy.run(trace, NUM_THREADS=0)
    with pytest.raises(ValueError, match="did you mean `COARSE`"):
        legacy.to_config(ISSUE_POLICY="COARS")
    with pytest.raises(ValueError, match="list of"):
        sp._core.legacy_regression(trace, '[["NUM_THREADS", 1]]')
    # A single value, as in v1's RegressionPermutation, fixes the parameter.
    assert len(legacy.regression(trace, [("NUM_THREADS", 2), ("ISSUE_POLICY", "RR")], max_insts=5)) == 1
    # Case-insensitive names, numpy-like scalars, keyword parameters over every point.
    assert legacy.to_config(num_threads=2)["inorder.threads"] == 2

    class Scalar:
        def item(self):
            return 3

    assert legacy.to_config(NUM_STAGES=Scalar())["inorder.execute_stages"] == 3
    rows = legacy.regression(trace, [("NUM_THREAD", [1, 2])], max_insts=10, jobs=1, BP_EN=True)
    assert [r["COMMITTED_INSTS"] for r in rows] == [10, 20]
    st = legacy.run(trace, max_insts=10, NUM_THREADS=2, BP_EN=True)
    assert rows[1]["TICKS"] == st.cycles and rows[1]["MISPREDICTS"] == st.core["bpred"]["mispredicts"]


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
    k = gpu.Kernel.from_file(str(ROOT / "examples" / "gpu" / "sg_shuffle_reduce.simt"))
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


def test_gpu_profile_roofline_and_new_config():
    k = gpu.Kernel.from_file(str(ROOT / "examples" / "gpu" / "vector_add.simt"))
    dev = gpu.Device("edu-small", matrix__units=1, clock_ghz=1.0)
    n = 4096
    a, b, c = dev.zeros(n), dev.zeros(n), dev.zeros(n)
    st = dev.launch(k, grid=n // 256, block=256, args=[a, b, c, n])
    assert sum(p["execs"] for p in st.pc_profile) == st.warp_insts
    assert sum(p["stalls"]["memory"] for p in st.pc_profile) == st.stalls["memory"]
    hot = st.hot_instructions(3)
    assert len(hot) == 3 and hot[0]["slots"] >= hot[-1]["slots"]
    assert "ld.global" in st.profile_table(20)
    assert st.flops["fp32"] == n and st.bound() == "memory"
    assert st.mem_bytes["dram"] == st.dram["bytes"] == 3 * 4 * n
    assert st.l2_flush_lines == 4 * n // 32
    assert st.roofline["peak_dram_gbs"] == pytest.approx(st.roofline["peak_dram_bytes_per_cycle"])
    assert "pc_profile.0.execs" not in st.flat()
    relaxed = gpu.Device("edu-small", memory_model="relaxed")
    bufs = [relaxed.zeros(n) for _ in range(3)]
    assert relaxed.launch(k, grid=n // 256, block=256, args=bufs + [n]).memory_model == "relaxed"
    with pytest.raises(ValueError):
        gpu.Device("edu-small", memory_model="sequential")


def test_gpu_barrier_timing():
    k = gpu.Kernel.from_file(str(ROOT / "examples" / "gpu" / "barrier_imbalance.simt"))
    stats = {}
    for latency in [0, 20]:
        dev = gpu.Device("edu-small", num_sms=1, barrier__release_latency=latency)
        out = dev.zeros(256, "u32")
        stats[latency] = dev.launch(k, grid=1, block=256, args=[out, 4, 32, 16])
        assert out.read(numpy=False)[0] == 4 * 32 * 31 // 2
    b0, b20 = stats[0]["barrier"], stats[20]["barrier"]
    assert b0["executed"] == 4 and b0["sync_arrivals"] == 32 and b0["wait_by_sg"][7] == 0
    assert b20["release_latency_cycles"] == 80
    assert stats[20]["cycles"] == stats[0]["cycles"] + 80
    assert sum(b0["slots_by_sg"]) == stats[0]["stalls"]["barrier"]
    assert "barrier.wait" in stats[0].barrier_table()
    # The SGs waiting at a barrier, during a stepped launch.
    dev = gpu.Device("edu-small", num_sms=1, barrier__release_latency=30)
    out = dev.zeros(256, "u32")
    seen = []
    with dev.begin(k, grid=1, block=256, args=[out, 2, 8, 16]) as run:
        while run.step(5):
            seen += run.barrier_waits()
        final = run.finish()
    assert seen and all(w["id"] == 0 and w["cu"] == 0 for w in seen)
    assert any(w["release_at"] is not None for w in seen) and any(w["release_at"] is None for w in seen)
    assert final["barrier"]["executed"] == 2


def test_gpu_cooperative_launch_and_wg_collectives():
    k = gpu.Kernel.from_file(str(ROOT / "examples" / "gpu" / "grid_reduce.simt"))
    for model in ["simt", "its", "mimd"]:
        dev = gpu.Device("edu-small", exec_model=model, memory_model="relaxed")
        n, grid = 5000, 8
        data = dev.array([i % 1000 for i in range(n)], "u32")
        partial, out = dev.zeros(grid, "u32"), dev.zeros(1, "u32")
        st = dev.launch(k, grid=grid, block=128, args=[data, partial, out, n, 1], cooperative=True)
        assert out.read(numpy=False)[0] == sum(i % 1000 for i in range(n))
        assert st.grid_syncs == 1 and st.wg_collectives == grid + 1
    dev = gpu.Device("edu-small")
    data, partial, out = dev.zeros(16, "u32"), dev.zeros(64, "u32"), dev.zeros(1, "u32")
    with pytest.raises(ValueError, match="launch it cooperatively"):
        dev.launch(k, grid=2, block=64, args=[data, partial, out, 16, 0])
    with pytest.raises(ValueError, match="cooperative launch needs every WG resident"):
        dev.launch(k, grid=1000, block=64, args=[data, partial, out, 16, 0], cooperative=True)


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
    k = gpu.Kernel("ld.arg r0, [0]\nmov r1, %lid.x\nshl r1, r1, 2\nadd r1, r1, r0\nst.global.u32 [r1], r1\n")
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
    k = gpu.Kernel("ld.arg r0, [0]\nld.arg r1, [1]\nld.arg r2, [2]\nst.global.u32 [r0], r1\nst.global.u32 [r0+4], r2\n")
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


def test_gpu_parameters_bind_by_kind():
    # A translated kernel declares its parameters' kinds; buffers and scalars
    # given apart go to them by kind, whatever their order.
    k = gpu.Kernel.from_file(str(ROOT / "examples" / "gpu" / "opencl" / "vector_add.spv"))
    assert k.param_kinds == ["buffer", "buffer", "buffer", "scalar"]
    sf = gpu.Kernel(
        ".kernel sf\n.params scalar, buffer\nld.arg r0, [0]\nld.arg r1, [1]\nst.global.u32 [r1], r0\n"
    )
    assert sf.param_kinds == ["scalar", "buffer"]
    dev = gpu.Device("edu-tiny")
    out = dev.zeros(1, "u32")
    assert sf.bind([out], [42]) == [42, out]
    dev.launch(sf, grid=1, block=1, args=sf.bind([out], [42]))
    assert out.read(numpy=False) == [42]
    with pytest.raises(ValueError, match="takes 1 buffer"):
        sf.bind([out, out], [])
    # launch checks the arguments against the kinds.
    with pytest.raises(TypeError, match="argument 0 is a buffer"):
        dev.launch(sf, grid=1, block=1, args=[out, 42])
    with pytest.raises(TypeError, match="parameter 1 is a buffer"):
        dev.launch(sf, grid=1, block=1, args=[42, 2.0])
    with pytest.raises(ValueError, match="takes 2 argument"):
        dev.launch(sf, grid=1, block=1, args=[42])
    # Without declared kinds: buffers first, any arguments.
    plain = gpu.Kernel("ld.arg r0, [0]\nld.arg r1, [1]\nst.global.u32 [r0], r1\n")
    assert plain.param_kinds == [] and plain.bind([out], [7]) == [out, 7]


def test_gpu_kernel_from_opencl():
    if not gpu.opencl_available():
        # CI sets SIMPIPE_REQUIRE_CLANG=1: a missing compiler fails the test.
        if os.environ.get("SIMPIPE_REQUIRE_CLANG", "0") not in ("", "0"):
            pytest.fail("SIMPIPE_REQUIRE_CLANG is set but no SPIR-V capable clang was found (SIMPIPE_CLANG)")
        pytest.skip("no SPIR-V capable clang (pip install ziglang, or set SIMPIPE_CLANG)")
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


def test_input_files_reach_the_program(tmp_path):
    prog = sp.Program.asm(CAT)
    assert sp.execute(prog, files={"/in/data.txt": b"from bytes"})[2] == "from bytes"
    host = tmp_path / "data.txt"
    host.write_bytes(b"from a host file")
    sim = sp.Simulator(prog, "ooo-small", files={"/in/data.txt": host})
    sim.run()
    assert sim.output == "from a host file"
    # Without the file the open fails and nothing is printed.
    assert sp.execute(prog)[2] == ""


def test_programs_write_files_in_memory(tmp_path):
    prog = str(ROOT / "src_rs/simpipe-core/tests/data/files_rw.riscv64")
    host = tmp_path / "data.txt"
    host.write_bytes(b"original input\n")
    files = {"/in/data.txt": host}
    want = {
        "/in/data.txt": b"CHANGEDl input\n",
        "/out/report.txt": b"line 1\nline 2\nline 3\nappended\n",
        "/out/sub/deep.txt": b"deep\n",
    }
    sim = sp.Simulator(prog, "inorder-scalar", files=files)
    assert sim.written_files() == {}
    assert sim.run().exit_code == 0
    assert sim.written_files() == want
    assert host.read_bytes() == b"original input\n", "the host file is never written"
    assert sim.write_files(tmp_path / "o") == 3
    assert (tmp_path / "o/out/sub/deep.txt").read_bytes() == b"deep\n"
    n, code, out = sp.execute(prog, files=files, out_dir=tmp_path / "e")
    assert code == 0 and "input now: CHANGEDl input" in out
    assert (tmp_path / "e/in/data.txt").read_bytes() == want["/in/data.txt"]
    sp.run(prog, "inorder-scalar", files=files, out_dir=tmp_path / "r")
    assert (tmp_path / "r/out/report.txt").read_bytes() == want["/out/report.txt"]
    rows = sp.sweep(prog, "inorder-scalar", {"bpred.kind": ["bimodal", "gshare"]}, files=files, out_dir=tmp_path / "s")
    assert [r["error"] for r in rows] == [None, None]
    for i in (0, 1):
        assert (tmp_path / f"s/{i}/out/sub/deep.txt").read_bytes() == b"deep\n"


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


def test_checkpoints_continue_a_program_under_any_configuration(tmp_path):
    whole = sp.execute(LOOP)
    data = sp.checkpoint(LOOP, at=[100, 5000], out=str(tmp_path / "loop-{at}.ckpt"))
    assert len(data) == 2 and data[0][:8] == b"SIMPCKPT"
    assert (tmp_path / "loop-5000.ckpt").read_bytes() == data[1]
    for prog, preset in [(sp.Program.checkpoint(data[1]), "inorder-scalar"), (str(tmp_path / "loop-5000.ckpt"), "ooo-large")]:
        sim = sp.Simulator(prog, preset)
        st = sim.run()
        # The restored run commits the rest of the program and prints the
        # same output with the same exit code.
        assert st.insts + 5000 == whole[0]
        assert st.exit_code == whole[1] == 7
        assert sim.output == whole[2] == "ok\n"
    with pytest.raises(ValueError, match="carries its own"):
        sp.Simulator(sp.Program.checkpoint(data[0]), "ooo-small", stdin=b"x")
    with pytest.raises(RuntimeError, match="before instruction"):
        sp.checkpoint(LOOP, at=[10**9])


def test_basic_block_vectors_and_simpoints(tmp_path):
    text = sp.bbv(LOOP, interval=1000, out=str(tmp_path / "loop.bb"))
    lines = text.splitlines()
    assert (tmp_path / "loop.bb").read_text() == text
    assert len(lines) == 9 and all(l.startswith("T:") for l in lines)
    total = sum(int(p.split(":")[2]) for l in lines for p in l[1:].split(" "))
    assert total == sp.execute(LOOP)[0]
    plan = sp.checkpoint_simpoints(LOOP, "2 0\n6 1\n", "0.25 0\n0.75 1\n", interval=1000, warmup=500, out_dir=tmp_path / "pts")
    assert [p["start"] for p in plan["points"]] == [1500, 5500]
    r = sp.run_simpoints(tmp_path / "pts", "inorder-scalar", jobs=2)
    cpis = [p["cpi"] for p in r["points"]]
    assert r["weighted_cpi"] == pytest.approx(0.25 * cpis[0] + 0.75 * cpis[1])
    assert r["weighted_ipc"] == pytest.approx(1 / r["weighted_cpi"])


def test_dram_presets_and_clocks():
    names = [n for n, _ in sp.dram_presets()]
    assert names[0] == "custom" and "ddr5-4800" in names and "hbm2e" in names
    cfg = sp.Config.preset("ooo-medium")
    assert cfg["mem.dram.clock_ghz"] == 3.0 and cfg["mem.dram.preset"] == "custom"
    # Setting the preset loads the device keys; later keys override them.
    cfg.set("mem.dram.preset", "ddr5-4800")
    assert (cfg["mem.dram.clock_ghz"], cfg["mem.dram.t_cas"], cfg["mem.dram.channels"]) == (2.4, 40, 2)
    assert cfg["mem.dram.overhead"] == 24  # 10 ns at 2.4 GHz
    cfg.set("mem.dram.t_cas", 44)
    assert cfg.validate()["mem.dram.t_cas"] == 44
    with pytest.raises(ValueError, match="unknown DRAM preset"):
        sp.Config.preset("ooo-medium").set("mem.dram.preset", "ddr9")
    part = sp.Config.from_dict({"mem": {"dram": {"t_rcd": 30, "preset": "ddr5-6400"}}})
    assert (part["mem.dram.t_rcd"], part["mem.dram.t_cas"]) == (30, 52)
    # The GPU: `dram.preset` and the GPU clock.
    g = sp.GpuConfig.preset("edu-small", dram__preset="hbm2e", clock_ghz=1.8)
    assert (g["dram.channels"], g["dram.clock_ghz"], g["clock_ghz"]) == (16, 1.6, 1.8)
    g.validate()
    gd = sp.GpuConfig.from_dict({"dram": {"preset": "lpddr5-6400", "channels": 8}})
    assert (gd["dram.channels"], gd["dram.t_cas"]) == (8, 17)
    # Memory-bound time follows the DRAM, not the core clock.
    src = """
.text
_start:
    li a0, 0x40000000
    li s1, 4096
    li t6, 3000
1:  ld a1, 0(a0)
    add a0, a0, s1
    addi t6, t6, -1
    bnez t6, 1b
    li a0, 0
    li a7, 93
    ecall
"""
    slow = sp.run(src, config=sp.Config.preset("ooo-medium", freq_ghz=3.0, mem__l1d__prefetcher={"kind": "none"}))
    fast = sp.run(src, config=sp.Config.preset("ooo-medium", freq_ghz=6.0, mem__l1d__prefetcher={"kind": "none"}))
    assert fast.cycles > 1.5 * slow.cycles


def test_profile_columns_topdown_level2_and_wrong_path():
    src = (ROOT / "examples" / "riscv" / "pointer_chase.s").read_text()
    st = sp.run(src, sp.Config.preset("ooo-medium", sim__profile=True))
    rows = st.profile_table("misses", n=5)
    assert rows[0].l1d_misses > 0
    assert [r.l1d_misses for r in rows] == sorted((r.l1d_misses for r in rows), reverse=True)
    for p in st.profile:
        parts = p.stall_l1 + p.stall_l2 + p.stall_l3 + p.stall_dram + p.stall_store + p.stall_core
        assert parts == p.stall_cycles
        assert p.l1d_misses >= p.l2_misses >= p.l3_misses
    with pytest.raises(ValueError):
        st.profile_table("no_such_column")
    td, l2 = st.topdown(), st.topdown_level2()
    mem = sum(l2[k] for k in ("memory_l1", "memory_l2", "memory_l3", "memory_dram", "memory_store"))
    assert mem == pytest.approx(td["backend_memory"])
    assert l2["frontend_latency"] + l2["frontend_bandwidth"] == pytest.approx(td["frontend_bound"])
    branchy = (ROOT / "examples" / "riscv" / "branchy.s").read_text()
    off = sp.run(branchy, "ooo-medium")
    on = sp.run(branchy, sp.Config.preset("ooo-medium", ooo__wrong_path=True))
    assert on.insts == off.insts and on.exit_code == off.exit_code
    assert off.core.wrong_path.episodes == 0 < on.core.wrong_path.episodes


def test_multithreaded_process_with_coherence_and_interconnect():
    cfg = sp.Config.preset("ooo-medium", cores=2, sim__multithreaded=True, mem__noc__topology="ring")
    sim = sp.Simulator(ROOT / "examples/bin/riscv/mt-counter", cfg, args=["mt-counter", "2", "100"])
    st = sim.run()
    assert sim.output == "threads 2 counter 200 ok\n"
    assert st.exit_code == 0
    assert st.threading.threads_created == 2 and len(st.threading.threads) == 3
    assert sum(st.threading.context_insts) == st.insts
    assert st.coherence.protocol == "mesi" and st.coherence.c2c_transfers > 0
    assert st.noc.topology == "ring" and st.noc.messages > 0
    # Independent copies share nothing: no coherence or thread statistics.
    plain = sp.run(ROOT / "examples/riscv/mlp.s", "ooo-small", cores=2, sim__max_insts=2000)
    assert "coherence" not in plain and "threading" not in plain


def test_per_thread_statistics_and_thread_snapshot():
    cfg = sp.Config.preset("ooo-medium", cores=2, sim__multithreaded=True, sim__os__context_switch_cycles=300)
    sim = sp.Simulator(ROOT / "examples/bin/riscv/mt-pthreads", cfg, args=["mt-pthreads", "2"])
    states = set()
    while sim.step(50_000):
        snap = sim.thread_snapshot()
        assert snap.multithreaded and len(snap.contexts) == 2
        for c in snap.contexts:
            if c.tid is not None:
                t = next(t for t in snap.threads if t.tid == c.tid)
                assert t.state == "running" and t.ctx == c.ctx
        states |= {(t.state, t.blocked) for t in snap.threads}
    assert ("blocked", "futex") in states and ("exited", None) in states
    st = sim.stats
    assert sim.output.endswith("threads 2: all ok\n")
    threads = st.threads()
    assert threads[0].tid == 1000 and st.thread(1000) == threads[0] and st.thread(1) is None
    for t in threads:
        assert sum(t.context_cycles) == t.time.running
    shares = st.thread_time_shares(1000)
    # (musl's pthread_join waits on its own word, counted as a futex wait.)
    assert sum(shares.values()) == pytest.approx(1.0) and shares["futex"] > 0
    assert st.threading.os_cycles == 300 * st.threading.context_switches
    assert st.threading.futex_timeouts >= 4 and st.threading.placement == "spread"
    report = sim.report()
    assert "  sleep" in report and "timeouts" in report
    # Without --multithreaded: one thread per hardware context, no statistics.
    plain = sp.Simulator(ROOT / "examples/riscv/mlp.s", sp.Config.preset("ooo-small", cores=2))
    plain.step(100)
    snap = plain.thread_snapshot()
    assert not snap.multithreaded and [t.tid for t in snap.threads] == [0, 1]
    assert plain.stats.threads() == [] and plain.stats.threading is None


def test_gpu_plan_streams_and_copies():
    k = gpu.Kernel.from_file(str(ROOT / "examples" / "gpu" / "vector_add.simt"))
    dev = gpu.Device("edu-small")
    n = 1024
    a, b, c = dev.zeros(n), dev.zeros(n), dev.zeros(n)
    plan = gpu.Plan()
    plan.upload(a, [float(i) for i in range(n)])
    plan.upload(b, [1.0] * n, stream=1)
    plan.record("b_ready", stream=1)
    plan.wait("b_ready")
    launch = plan.launch(k, grid=4, block=256, args=[a, b, c, n])
    plan.download(c)
    res = dev.run_plan(plan)
    assert res.downloads[0][:4] == [1.0, 2.0, 3.0, 4.0]
    assert c.read(numpy=False)[n - 1] == float(n)
    up = res.commands[0]
    assert up["end"] - up["start"] == dev.copy_cycles(4 * n)
    assert res.commands[launch]["start"] >= res.events["b_ready"]
    assert len(res.kernels) == 1 and res.kernels[0].cycles > 0
    assert res.cycles == max(cmd["end"] for cmd in res.commands)


def test_gpu_plan_file_and_sliced_l2():
    dev = gpu.Device("edu-small", l2_slices=4)
    res = dev.run_plan_file(str(ROOT / "examples" / "gpu" / "plans" / "overlap.toml"))
    assert len(res.kernels) == 2
    assert res.downloads[0][:3] == [1.0, 2.0, 3.0]
    assert len(res.kernels[0]["l2_slices"]) == 4


def test_gpu_bundled_kernels_and_plans_resolve_by_name(tmp_path, monkeypatch):
    """Kernels and launch plans resolve from the bundled examples by short
    name, from any folder, as ``simpipe gpu`` does."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SIMPIPE_EXAMPLES", str(ROOT))
    k = gpu.Kernel.from_file("gpu/vector_add.simt")
    assert k.name == "vector_add"
    dev = gpu.Device("edu-small")
    res = dev.run_plan_file("gpu/plans/tp-md.toml")
    assert res.cycles > 0 and len(res.kernels) == 1
    res = dev.run_plan_file("overlap.toml")
    assert len(res.kernels) == 2


def test_simulator_on_a_file_does_not_search_for_the_examples(monkeypatch):
    """An existing program file is opened as given: no search for the bundled
    examples per Simulator (it took about 50 ms on macOS, where /home is an
    automount). The bound is generous; a search per call would exceed it."""
    import time

    monkeypatch.delenv("SIMPIPE_EXAMPLES", raising=False)
    prog = str(ROOT / "examples" / "riscv" / "hello.s")
    sp.Simulator(prog, "ooo-medium")
    n = 20
    t0 = time.perf_counter()
    for _ in range(n):
        sp.Simulator(prog, "ooo-medium")
    each = (time.perf_counter() - t0) / n
    assert each < 0.02, f"{each * 1000:.1f} ms per Simulator(path)"


def test_gpu_kernels_of_plans_hint_at_their_plan():
    """A kernel whose inputs only its plan holds names the plan when its
    arguments do not match."""
    k = gpu.Kernel.from_file(str(ROOT / "examples" / "gpu" / "thirdparty" / "parboil" / "spmv.simt"))
    dev = gpu.Device("edu-small")
    x = dev.zeros(512, "f32")
    with pytest.raises(ValueError, match=r"gpu/plans/tp-spmv\.toml"):
        dev.launch(k, grid=8, block=64, args=[x, 512])
    with pytest.raises(ValueError, match=r"simpipe gpu --plan"):
        k.bind([x], [512, 1])


def test_energy_estimates_in_cpu_and_gpu_stats():
    st = sp.Simulator(LOOP, "ooo-medium").run()
    e = st.energy
    assert e.total_j == pytest.approx(e.dynamic_j + e.static_j)
    assert e.avg_power_w == pytest.approx(e.total_j / e.seconds)
    assert e.energy_per_inst_nj == pytest.approx(e.total_j * 1e9 / st.insts)
    parts = st.energy_breakdown()
    assert sum(parts.values()) == pytest.approx(e.total_j)
    assert {"fetch", "rob", "l1d", "dram"} <= set(parts)
    assert 0 < st.energy_share("l1d") < 1
    assert st.flat()["energy.total_j"] == pytest.approx(e.total_j)
    # A larger supply voltage costs more energy for the same run.
    hot = sp.Config.preset("ooo-medium").set("energy.vdd", 1.0)
    assert sp.Simulator(LOOP, hot).run().energy.total_j > e.total_j
    src = (ROOT / "examples" / "gpu" / "vector_add.simt").read_text()
    dev = gpu.Device("edu-small")
    n = 256
    a, b, c = dev.array([1.0] * n, "f32"), dev.array([2.0] * n, "f32"), dev.zeros(n, "f32")
    g = dev.launch(gpu.Kernel(src), grid=2, block=128, args=[a, b, c, n])
    assert g.energy.total_j > 0 and g.energy_share("cu.alu") > 0


def test_cores_snapshot_shows_cores_threads_and_pcs():
    sim = sp.Simulator(LOOP, "ooo-medium", cores=2, sim__pipeview_capacity=256, sim__sample_interval=500)
    sim.step(1500)
    c = sim.cores()
    assert isinstance(c, sp.Cores)
    assert c.model == "ooo" and c.cycle == sim.cycle and len(c.cores) == 2
    stats = sim.stats
    for core, st in zip(c.cores, stats.cores):
        assert core.insts == st.insts
        assert core.stall.kind in ("retiring", "frontend", "bad_speculation", "memory", "core", "serialize", "done")
        assert core.occupancy[0].name == "rob" and core.occupancy[0].capacity > 0
        assert len(core.window) <= 8 and len(core.history) == 2
    ctx = c.contexts()
    assert [h.core for h in ctx] == [0, 1]
    assert all(h.state == "running" and len(h.recent_pcs) == 16 for h in ctx)
    assert c.by_state("running") and not c.threads
    sim.run()
    end = sim.cores(energy=True)
    assert end.done and all(k.stall.kind == "done" for k in end.cores)
    assert all(k.energy_j > 0 for k in end.cores)


def test_cores_snapshot_of_a_multithreaded_process():
    cfg = sp.Config.preset("ooo-small", cores=4, sim__multithreaded=True)
    sim = sp.Simulator(ROOT / "examples/bin/riscv/mt-prodcons", cfg, args=["mt-prodcons", "2", "2", "100"])
    seen = 0
    for _ in range(400):
        if not sim.step(2000):
            break
        c = sim.cores()
        seen = max(seen, len(c.threads))
        for t in c.by_state("running"):
            assert t.core == t.context % 4
    assert seen == 5
    c = sim.cores()
    assert c.process.exit_code == 0 and all(t.state == "exited" for t in c.threads)

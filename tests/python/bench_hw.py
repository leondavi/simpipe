"""Benchmark of Python hardware components (not run in CI).

    python tests/python/bench_hw.py

Prints the host cost of component calls against the targets of the design
(Apple M4 class host, release build of the extension): the engine adapter
driven directly (CPU) and GPU launches with a Python unit against the same
kernel on a built-in unit. Build the extension with ``maturin develop
--release`` first; a debug build is several times slower.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np

import simpipe as sp
from simpipe import _core, gpu, hw
from simpipe.hw import examples
from simpipe.hw._provider import Provider


def best(f, reps=5):
    """The best of ``reps`` runs of ``f()`` (seconds, or what f returns)."""
    return min(f() for _ in range(reps))


def mac_driver(n=16, **extra):
    unit = {"name": "mac", "impl": "python:simpipe.hw.examples:MacArray", "params": {"m": n, "n": n, "k": n}}
    unit.update(extra)
    d = _core._CpuUnitDriver(Provider(), json.dumps(unit))
    rng = np.random.default_rng(1)
    d.write(0x1000, rng.integers(-128, 128, n * n, dtype=np.int8).tobytes())
    d.write(0x2000, rng.integers(-128, 128, n * n, dtype=np.int8).tobytes())
    return d


class QueuedMac(hw.Accelerator):
    """C = A @ B (16 x 16 int8 -> int32), queued 64 deep."""

    stateless = True

    @hw.op(0, ports={
        "a": hw.Port((16, 16), "int8", at="rs1"),
        "b": hw.Port((16, 16), "int8", at="rs2"),
        "c": hw.Port((16, 16), "int32", at="arg0", io="out"),
    }, queue=64)
    def mma(self, ctx, a, b, c):
        # float32 BLAS is exact here (|sum| < 2**24) and much faster than
        # NumPy's integer matmul on stacked tiles.
        np.copyto(c, np.matmul(a.astype(np.float32), b.astype(np.float32)), casting="unsafe")


class SgAdd(hw.GpuUnit):
    """D = A + B on 8 registers per lane (3 x 8-register sources)."""

    full_sg = True

    @hw.op(0, ports={
        "d": hw.Port(("sg", 8), "uint32", at="dst", io="out"),
        "a": hw.Port(("sg", 8), "uint32", at="src0"),
        "b": hw.Port(("sg", 8), "uint32", at="src1"),
        "c": hw.Port(("sg", 8), "uint32", at="src2"),
    })
    def add(self, ctx, d, a, b, c):
        np.add(a, b, out=d)


def xop_kernel(unit, n, regs=8):
    """Every SG runs `n` dependent xops on `regs`-register operands."""
    v = lambda b: f"{{r{b}..r{b + regs - 1}}}"  # noqa: E731
    s = f".kernel x\nmov r0, %tid.x\n"
    for r in range(8, 8 + 4 * regs):
        s += f"mov r{r}, {r}\n"
    for _ in range(n):
        s += f"xop.{unit} {v(8)}, {v(8)}, {v(8 + regs)}, {v(8 + 2 * regs)}\n"
    return s


def gpu_time(units, kernel, grid, block, components=None, regs=None):
    cfg = sp.GpuConfig.preset("edu-small")
    cfg["custom_units"] = units
    dev = gpu.Device(cfg, python_components=True, components=components)
    k = gpu.Kernel(kernel)

    def once():
        t = time.perf_counter()
        st = dev.launch(k, grid=grid, block=block)
        return time.perf_counter() - t, st

    times = [once() for _ in range(5)]
    return min(t for t, _ in times), times[-1][1]


def main() -> int:
    rows = []

    def row(case, value, unit, target):
        rows.append((case, value, unit, target))
        print(f"{case:<58} {value:>9.3f} {unit:<8} (target {target})", flush=True)

    n = 20000
    # 1. A register-only op (MacArray.peak returns an int).
    d = mac_driver()
    row("cx call, trivial body (return int)", best(lambda: d.bench(n, 2)) / 1e3, "us/call", "<= 0.5")

    # 2. MacArray 16x16 int8 with its three ports, checks on.
    d = mac_driver()
    args = [16, 16, 0x3000, 64]
    mac_us = best(lambda: d.bench(n, 0, rs1=0x1000, rs2=0x2000, args=args)) / 1e3
    row("MacArray 16x16 int8 call (gather, body, scatter, checks)", mac_us, "us/call", "<= 3")

    # 3. The same body called directly from Python (no engine).
    m = examples.MacArray(16, 16, 16)
    a = np.zeros((16, 16), np.int8)
    b = np.zeros((16, 16), np.int8)
    c = np.zeros((16, 16), np.int32)

    class Ctx:
        latency = None

    ctx = Ctx()

    def raw():
        t = time.perf_counter()
        for _ in range(n):
            m.mma(ctx, a, b, c)
        return (time.perf_counter() - t) / n

    body_us = best(raw) * 1e6
    row("  the same body called from a Python loop", body_us, "us/call", "-")

    # The adapter's own cost: the same three ports and latency setting
    # with an empty body, less an empty Python call.
    class Empty(hw.Accelerator):
        @hw.op(0, ports={
            "a": hw.Port((16, 16), "int8", at="rs1"),
            "b": hw.Port((16, 16), "int8", at="rs2"),
            "c": hw.Port((16, 16), "int32", at="arg2", io="inout"),
        })
        def f(self, ctx, a, b, c):
            ctx.latency = 8

    e = _core._CpuUnitDriver(Provider({"e": Empty}), json.dumps({"name": "e", "impl": "python:x:Empty"}))
    empty_us = best(lambda: e.bench(n, 0, rs1=0x1000, rs2=0x2000, args=[0, 0, 0x3000, 0])) / 1e3

    def noop(ctx, a, b, c):
        ctx.latency = 8

    def raw_noop():
        t = time.perf_counter()
        for _ in range(n):
            noop(ctx, a, b, c)
        return (time.perf_counter() - t) / n

    row("  wrapper overhead (gather, scatter, escape, timing, CRC)", empty_us - best(raw_noop) * 1e6, "us/call",
        "<= 0.3")

    # 4. Queued MAC, batches of 64.
    unit = {"name": "q", "impl": "python:x:QueuedMac"}
    q = _core._CpuUnitDriver(Provider({"q": QueuedMac}), json.dumps(unit))
    row("queued MAC 16x16 int8, batch 64", best(lambda: q.bench(64 * 500, 0, rs1=0x1000, rs2=0x2000, args=[0x3000]))
        / 1e3, "us/op", "<= 0.6")

    # 5. GPU xop, 32 lanes, 3 x 8-register sources: Python unit against a
    # built-in unit on the same kernel.
    k = xop_kernel("u", 200)
    tp, stp = gpu_time([{"name": "u", "impl": "python:x:SgAdd"}], k, 16, 64, components={"u": SgAdd})
    tb, _ = gpu_time([{"name": "u", "impl": "builtin:sg_dot"}], k, 16, 64)
    calls = stp.custom_units[0]["insts"]
    row("GPU xop, 32 lanes, 3 x 8-register sources (vs built-in)", (tp - tb) / calls * 1e6, "us/call", "<= 3")
    pc = stp.python_components["u"]
    row("  Python call alone (engine-timed p50)", pc["p50_ns"] / 1e3, "us", "-")

    # 6. TileMma (Python) against builtin:tile_mma, int8 16x16x16.
    tile = (
        ".kernel t\nmov r0, %tid.x\n"
        + "".join("xop.mma {r16..r23}, {r8, r9}, {r10, r11}, {r16..r23}\n" for _ in range(100))
    )
    p_units = [{"name": "mma", "impl": "python:simpipe.hw.examples:TileMma", "params": {"input": "s8"}}]
    b_units = [{"name": "mma", "impl": "builtin:tile_mma", "params": {"input": "s8"}}]
    tp, stp = gpu_time(p_units, tile, 32, 64)
    tb, stb = gpu_time(b_units, tile, 32, 64)
    calls = stp.custom_units[0]["insts"]
    row("TileMma (Python) launch / builtin:tile_mma launch", tp / tb, "x", "-")
    row("  TileMma extra host time per xop", (tp - tb) / calls * 1e6, "us/call", "<= 3")
    assert stp.cycles == stb.cycles

    # 7. MacArray (Python) against builtin:mac_array (when the engine has it).
    try:
        ref = _core._CpuUnitDriver(None, json.dumps({"name": "mac", "impl": "builtin:mac_array",
                                                     "params": {"m": 16, "n": 16, "k": 16}}))
        ref.write(0x1000, bytes(256))
        ref.write(0x2000, bytes(256))
        bi_us = best(lambda: ref.bench(n, 0, rs1=0x1000, rs2=0x2000, args=args)) / 1e3
        row("MacArray (Python) / builtin:mac_array, per call", mac_us / bi_us, "x", "-")
    except RuntimeError as e:
        print(f"builtin:mac_array not available here ({e}); skipped", flush=True)

    # 8. Projection: coremark at ~97 ns per simulated instruction, a MacArray
    # call every 100 instructions.
    row("projected coremark slowdown, MacArray call / 100 insts", (9.7 + mac_us) / 9.7, "x", "<= 1.3")
    return 0


if __name__ == "__main__":
    sys.exit(main())

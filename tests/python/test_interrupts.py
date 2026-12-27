"""Ctrl-C during long calls: every long call (CPU runs and steps, GPU
launches, stepped launches and plans) runs in pieces of about 50 ms of host
time and raises ``KeyboardInterrupt`` within half a second, leaving a
consistent state; uninterrupted calls give the same results as before.

Each interrupted call runs in a child interpreter with a timeout, so a
regression fails instead of blocking the suite. Every run is bounded.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

import simpipe
from simpipe import gpu

ROOT = Path(__file__).resolve().parents[2]
COREMARK = str(ROOT / "examples/bin/riscv/coremark")
MATMUL = (ROOT / "examples/gpu/matmul_naive.simt").read_text()

# Ctrl-C from inside the child (see test_lifecycle.py).
CTRL_C = "signal.raise_signal(signal.SIGINT)" if os.name == "nt" else "os.kill(os.getpid(), signal.SIGINT)"

# The most host time from Ctrl-C to KeyboardInterrupt.
LATENCY = 0.5

SETUP = f"""
import json, os, signal, sys, threading, time
import simpipe
from simpipe import gpu
from simpipe.arch import library
COREMARK = {COREMARK!r}
MATMUL = {MATMUL!r}
N = 256

def matrices(dev):
    a = dev.array([1.0] * (N * N), "f32")
    b = dev.array([1.0] * (N * N), "f32")
    return a, b, dev.zeros(N * N, "f32")
"""

# name -> (code that prepares `call`, code after the interrupt that checks the state)
CALLS = {
    "Simulator.run": (
        "s = simpipe.Simulator(COREMARK, library.load('server-16c-mesh'), sim__max_cycles=40_000_000)\n"
        "call = s.run",
        # Resumable: the simulation stays where it stopped.
        "assert 0 < s.cycle < 40_000_000 and not s.done; assert s.step(10)",
    ),
    "Simulator.step": (
        "s = simpipe.Simulator(COREMARK, library.load('mobile-octa'), sim__max_cycles=40_000_000)\n"
        "call = lambda: s.step(10**12)",
        "assert 0 < s.cycle < 40_000_000 and not s.done; assert s.step(10)",
    ),
    "Device.launch": (
        "dev = gpu.Device('edu-small'); a, b, c = matrices(dev); k = gpu.Kernel(MATMUL)\n"
        "call = lambda: dev.launch(k, grid=(N // 16, N // 16), block=(16, 16), args=[a, b, c, N])",
        # The launch was abandoned: the device is free and usable.
        "assert not dev.busy; dev.launch(k, grid=1, block=(16, 16), args=[a, b, c, 16])",
    ),
    "Device.run_plan": (
        "dev = gpu.Device('edu-small'); a, b, c = matrices(dev); k = gpu.Kernel(MATMUL)\n"
        "plan = gpu.Plan(); plan.launch(k, grid=(N // 16, N // 16), block=(16, 16), args=[a, b, c, N])\n"
        "plan.download(c)\n"
        "call = lambda: dev.run_plan(plan)",
        "assert not dev.busy; assert dev.alloc(4).count == 4",
    ),
    "Device.run_plan_file": (
        "dev = gpu.Device('edu-small')\n"
        "call = lambda: dev.run_plan_file(PLAN)",
        "assert not dev.busy",
    ),
    "LaunchRun.finish": (
        "dev = gpu.Device('edu-small'); a, b, c = matrices(dev); k = gpu.Kernel(MATMUL)\n"
        "run = dev.begin(k, grid=(N // 16, N // 16), block=(16, 16), args=[a, b, c, N])\n"
        "call = run.finish",
        # The launch is still live: it can go on.
        "assert dev.busy and not run.done and run.cycle > 0; assert run.step(10); run.abandon()",
    ),
    "LaunchRun.step": (
        "dev = gpu.Device('edu-small'); a, b, c = matrices(dev); k = gpu.Kernel(MATMUL)\n"
        "run = dev.begin(k, grid=(N // 16, N // 16), block=(16, 16), args=[a, b, c, N])\n"
        "call = lambda: run.step(10**12)",
        "assert dev.busy and not run.done and run.cycle > 0; run.abandon(); assert not dev.busy",
    ),
}


PLAN_FILE = """preset = "edu-small"
[buffers]
a = {{ type = "f32", count = 65536, init = "ones" }}
b = {{ type = "f32", count = 65536, init = "ones" }}
c = {{ type = "f32", count = 65536 }}
[kernels.mm]
source = '''
{source}'''
[[command]]
launch = "mm"
grid = [16, 16]
block = [16, 16]
args = ["a", "b", "c", 256]
"""


@pytest.mark.parametrize("name", list(CALLS))
def test_ctrl_c_stops_a_long_call_promptly(name: str, tmp_path: Path) -> None:
    prepare, check = CALLS[name]
    plan = tmp_path / "matmul.toml"
    plan.write_text(PLAN_FILE.format(source=MATMUL))
    script = (
        SETUP
        + f"PLAN = {str(plan)!r}\n"
        + prepare
        + f"""
fired = []
def fire():
    fired.append(time.monotonic())
    {CTRL_C}
threading.Timer(0.6, fire).start()
t0 = time.monotonic()
try:
    call()
    print("finished without the interrupt after %.2f s" % (time.monotonic() - t0))
except KeyboardInterrupt:
    print("latency %.3f" % (time.monotonic() - fired[0]))
    {check}
    print("state ok")
"""
    )
    r = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=180, stdin=subprocess.DEVNULL
    )
    assert r.returncode == 0, r.stdout + r.stderr
    lines = r.stdout.splitlines()
    assert lines and lines[0].startswith("latency"), r.stdout + r.stderr
    assert float(lines[0].split()[1]) < LATENCY, f"{name}: {lines[0]}"
    assert lines[1:] == ["state ok"], r.stdout + r.stderr


def test_a_monitor_thread_reads_a_running_simulation_at_once() -> None:
    # The run takes the lock for one step (about 50 ms) at a time.
    long_loop = ".text\n_start:\n  li t0, 0\n  li t1, 2000000000\n1:\n  addi t0, t0, 1\n  blt t0, t1, 1b\n  li a7, 93\n  ecall\n"
    s = simpipe.Simulator(simpipe.Program.asm(long_loop), "ooo-medium", sim__max_cycles=200_000_000)

    def run() -> None:
        try:
            s.run()
        except KeyboardInterrupt:
            pass

    t = threading.Thread(target=run)
    t.start()
    try:
        time.sleep(0.2)
        waits = []
        seen = []
        while t.is_alive() and len(seen) < 5:
            t0 = time.monotonic()
            seen.append(s.cycle)
            waits.append(time.monotonic() - t0)
            time.sleep(0.02)
    finally:
        s.interrupt()
        t.join(60)
    assert len(seen) == 5, "the run ended too soon to watch it"
    assert max(waits) < 0.4, waits
    assert seen == sorted(seen) and seen[-1] > seen[0], seen


def _strip(st: dict) -> dict:
    return {k: v for k, v in st.items() if k not in ("host_seconds", "kips", "meta")}


def test_uninterrupted_calls_give_the_results_of_one_step() -> None:
    # run() and long step() calls go in host-timed pieces: their results
    # equal those of the engine's own stepping (run_with's fixed steps).
    whole = _strip(json.loads(simpipe._core.Simulation("{}", path=COREMARK).run()))
    stepped = simpipe._core.Simulation("{}", path=COREMARK)
    while stepped.step(997):
        pass
    assert _strip(json.loads(stepped.stats())) == whole
    one = simpipe._core.Simulation("{}", path=COREMARK)
    assert not one.step(10**15)
    assert _strip(json.loads(one.stats())) == whole


def test_a_stepped_or_planned_launch_gives_the_results_of_a_launch() -> None:
    n = 64
    k = gpu.Kernel(MATMUL)

    def fresh():
        dev = gpu.Device("edu-small")
        a = dev.array([float(i % 7) for i in range(n * n)], "f32")
        b = dev.array([float(i % 5) for i in range(n * n)], "f32")
        return dev, a, b, dev.zeros(n * n, "f32")

    dev, a, b, c = fresh()
    st = dev.launch(k, grid=(n // 16, n // 16), block=(16, 16), args=[a, b, c, n])
    want = c.read(numpy=False)
    dev2, a2, b2, c2 = fresh()
    run = dev2.begin(k, grid=(n // 16, n // 16), block=(16, 16), args=[a2, b2, c2, n])
    st2 = run.finish()
    assert dict(st2) == dict(st) and c2.read(numpy=False) == want
    dev3, a3, b3, c3 = fresh()
    plan = gpu.Plan()
    plan.launch(k, grid=(n // 16, n // 16), block=(16, 16), args=[a3, b3, c3, n])
    plan.download(c3)
    res = dev3.run_plan(plan)
    assert res.downloads[0] == want
    assert res.kernels[0].cycles == st.cycles


def test_opencl_finds_ziglang_of_an_environment_that_is_not_activated() -> None:
    # The compiler search tries the running interpreter's `-m ziglang`
    # before `python3` on PATH: here PATH holds only the system
    # directories, not this environment's.
    import importlib.util

    if importlib.util.find_spec("ziglang") is None:
        pytest.skip("ziglang is not installed in this environment")
    env = {k: v for k, v in os.environ.items() if k not in ("SIMPIPE_CLANG", "VIRTUAL_ENV")}
    env["PATH"] = os.pathsep.join(["/usr/bin", "/bin"]) if os.name == "posix" else os.environ.get("SystemRoot", "C:\\Windows")
    code = (
        "from simpipe import gpu; assert gpu.opencl_available(); "
        "k = gpu.Kernel.from_opencl('__kernel void k(__global int *p) { p[get_global_id(0)] = 1; }'); "
        "print(k.name)"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, env=env)
    assert r.returncode == 0 and r.stdout.strip() == "k", r.stdout + r.stderr


def test_opencl_without_a_compiler_explains_both_ways(tmp_path) -> None:
    # No compiler in reach (no SIMPIPE_CLANG, an empty PATH, a fresh
    # simpipe home): the error says why a compiler is needed and gives both
    # ways to get one, as the command line and the app do.
    import importlib.util

    if importlib.util.find_spec("ziglang") is not None:
        pytest.skip("ziglang is installed in this environment (the search would find it)")
    empty = tmp_path / "empty-path"
    empty.mkdir()
    env = {k: v for k, v in os.environ.items() if k not in ("SIMPIPE_CLANG", "VIRTUAL_ENV")}
    env["PATH"] = str(empty)
    env["SIMPIPE_HOME"] = str(tmp_path / "home")
    code = (
        "from simpipe import gpu\n"
        "assert not gpu.opencl_available()\n"
        "try:\n"
        "    gpu.Kernel.from_opencl('__kernel void k(__global int *p) { p[get_global_id(0)] = 1; }')\n"
        "except Exception as e:\n"
        "    print(e)\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, env=env)
    out = r.stdout + r.stderr
    assert r.returncode == 0, out
    assert "no compiler for OpenCL C to SPIR-V was found" in out
    assert "simpipe opencl enable" in out
    assert "ziglang==0.17.1" in out and "--use" in out

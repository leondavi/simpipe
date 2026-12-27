"""The bindings under hostile arguments, threads and signals: sizes and
addresses at the edges of their types raise Python exceptions instead of
aborting, hanging or exhausting memory; bad core and thread numbers raise;
waiting for a busy simulation never holds the GIL; Ctrl-C interrupts a run
without changing its results."""

import json
import signal
import threading
import time
from pathlib import Path

import pytest

from simpipe import _core

ROOT = Path(__file__).resolve().parents[2]
EXIT = "li a7, 93\necall\n"
# A countdown loop of about 3 instructions per iteration, then exit.
LOOP = "li t0, {n}\n1: addi t0, t0, -1\nbnez t0, 1b\n" + EXIT

SIZES = [1 << 31, 1 << 32, 1 << 40, 1 << 62, (1 << 63) + 5, (1 << 64) - 1]
ADDRS = [0, (1 << 32) - 4, 1 << 63, (1 << 64) - 8, (1 << 64) - 1]
# Values a binding may answer with (never a panic, which is a BaseException).
EXPECTED = (ValueError, OverflowError, RuntimeError, TypeError)


def outcome(f, *args, **kw):
    """'ok' or the exception type name; anything else fails the test."""
    try:
        f(*args, **kw)
        return "ok"
    except EXPECTED as e:
        return type(e).__name__


def sim():
    return _core.Simulation("{}", asm=EXIT)


def device():
    return _core.Gpu(_core.gpu_preset_config("edu-tiny"))


def kernel():
    return _core.Kernel((ROOT / "examples/gpu/vector_add.simt").read_text())


def test_huge_sizes_raise_value_error_before_allocating():
    s, g = sim(), device()
    a = g.alloc(4096)
    launch = device().begin_launch(kernel(), (1, 1, 1), (32, 1, 1), [a, a, a, 32])
    for n in SIZES:
        assert outcome(s.read_mem, 0, n) == "ValueError", n
        assert outcome(s.disasm, 0, n) == "ValueError", n
        assert outcome(s.cores, n, 1) == "ValueError", n
        assert outcome(s.cores, 1, n) == "ValueError", n
        assert outcome(g.read, 0, n) == "ValueError", n
        for f in (g.read_u32, g.read_i32, g.read_f32, launch.read_u32):
            assert outcome(f, 0, n) == "ValueError", (f, n)
        if n >= 1 << 32:
            assert outcome(g.alloc, n) == "ValueError", n
        plan = [{"op": "download", "stream": 0, "addr": 0, "len": n}]
        assert outcome(g.run_plan, json.dumps(plan), [], []) == "ValueError", n
    # 1 GiB is the most one call reads; just past it raises.
    assert outcome(s.read_mem, 0, (1 << 30) + 1) == "ValueError"
    assert len(s.read_mem(0, 1 << 20)) == 1 << 20
    # Downloads of one plan add up.
    plan = [{"op": "download", "stream": 0, "addr": 0x1000_0000, "len": 1 << 29}] * 3
    assert outcome(g.run_plan, json.dumps(plan), [], []) == "ValueError"
    launch.abandon()


def test_addresses_never_wrap():
    s, g = sim(), device()
    for addr in ADDRS:
        top = addr >= (1 << 64) - 8
        assert outcome(s.read_mem, addr, 16) == ("ValueError" if top else "ok"), addr
        assert outcome(s.write_mem, addr, b"x" * 16) == ("ValueError" if top else "ok"), addr
        dev_ok = addr + 16 <= 1 << 32
        assert outcome(g.read, addr, 16) == ("ok" if dev_ok else "ValueError"), addr
        assert outcome(g.write, addr, b"y" * 16) == ("ok" if dev_ok else "ValueError"), addr
        assert outcome(g.write_u32, addr, [1, 2, 3, 4]) == ("ok" if dev_ok else "ValueError"), addr
        assert outcome(g.read_u32, addr, 4) == ("ok" if dev_ok else "ValueError"), addr
        assert outcome(s.disasm, addr, 4) == "ok", addr
    # A device write that used to wrap to address 0 changes nothing.
    g = device()
    assert outcome(g.write, (1 << 64) - 4, b"abcdefgh") == "ValueError"
    assert g.read(0, 4) == b"\0\0\0\0"
    assert outcome(g.write, (1 << 32) - 4, b"abcdefgh") == "ValueError"
    # The last bytes of the address space are usable; a listing stops there
    # instead of wrapping to address 0.
    s.write_mem((1 << 64) - 8, b"\x13\0\0\0" * 2)  # two nops
    assert s.read_mem((1 << 64) - 8, 8) == b"\x13\0\0\0" * 2
    assert [a for a, _ in s.disasm((1 << 64) - 8, 4)] == [(1 << 64) - 8, (1 << 64) - 4]
    g.write((1 << 32) - 4, b"last")
    assert g.read((1 << 32) - 4, 4) == b"last"
    plan = [{"op": "upload", "stream": 0, "addr": (1 << 32) - 2, "blob": 0}]
    assert outcome(g.run_plan, json.dumps(plan), [b"abcd"], []) == "ValueError"


def test_values_outside_the_argument_types_raise():
    s, g = sim(), device()
    for v in (-1, 1 << 64, 1 << 70):
        assert outcome(s.read_mem, v, 4) == "OverflowError", v
        assert outcome(s.read_mem, 0, v) == "OverflowError", v
        assert outcome(s.step, v) == "OverflowError", v
        assert outcome(g.read_u32, 0, v) == "OverflowError", v
        assert outcome(g.copy_cycles, v) == "OverflowError", v
    assert g.copy_cycles((1 << 64) - 1) > 0, "saturates instead of wrapping"
    assert outcome(_core.disasm_riscv, 0x13, (1 << 64) - 1) == "ok"
    assert outcome(s.step, (1 << 64) - 1) == "ok"


def test_bad_core_and_thread_numbers_raise():
    s = sim()
    for call in (
        lambda: s.regs(99, 0),
        lambda: s.regs(0, 99),
        lambda: s.pc(0, 99),
        lambda: s.pc(99, 0),
        lambda: s.pipeview(99),
        lambda: s.kanata(99),
        lambda: s.read_mem(0, 4, core=99),
        lambda: s.read_mem(0, 4, thread=99),
        lambda: s.write_mem(0, b"x", core=99),
        lambda: s.written_files(99, 0),
        lambda: s.write_files("/nonexistent", 0, 99),
    ):
        with pytest.raises(ValueError, match="no core 99|no hardware thread 99"):
            call()
    assert s.regs(0, 0) and s.pc(0, 0) > 0 and s.pipeview(0) == "[]"


def test_locked_simulation_never_holds_the_gil():
    s = _core.Simulation("{}", asm=LOOP.format(n=3_000_000))
    ticks = []
    stop = threading.Event()

    def ticker():
        while not stop.is_set():
            ticks.append(1)
            time.sleep(0.001)

    t = threading.Thread(target=ticker)
    t.start()
    runner = threading.Thread(target=s.run)
    runner.start()
    time.sleep(0.2)
    before = len(ticks)
    cycle = s.cycle  # waits for the lock (one step of the run at most): with the GIL released
    during = len(ticks) - before
    runner.join()
    stop.set()
    t.join()
    assert s.done and 0 < cycle <= s.cycle
    assert during > 5 or cycle < s.cycle, f"the ticker ran {during} times while sim.cycle waited"


def test_ctrl_c_interrupts_run_and_the_results_stay_the_same():
    if threading.current_thread() is not threading.main_thread():
        pytest.skip("signals are handled on the main thread")
    prog = LOOP.format(n=3_000_000)
    whole = json.loads(_core.Simulation("{}", asm=prog).run())
    s = _core.Simulation("{}", asm=prog)
    # raise_signal delivers SIGINT on every platform (os.kill with SIGINT
    # terminates the process on Windows instead).
    timer = threading.Timer(0.2, lambda: signal.raise_signal(signal.SIGINT))
    timer.start()
    t0 = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        s.run()
    assert time.monotonic() - t0 < 5
    timer.join()
    assert 0 < s.cycle < whole["cycles"] and not s.done
    resumed = json.loads(s.run())
    for k in ("cycles", "insts", "exit_code"):
        assert resumed[k] == whole[k], k


def test_input_files_that_never_end_are_refused(tmp_path):
    import os

    import simpipe as sp
    from simpipe import _text

    if os.path.exists("/dev/zero"):
        # A device as a guest file, a program or a configuration: refused at
        # once, before anything is read.
        with pytest.raises(OSError, match="not a regular file"):
            sp.run(str(ROOT / "examples/riscv/hello.s"), files={"/in": "/dev/zero"})
        with pytest.raises(Exception, match="not a regular file"):
            sp.run("/dev/zero")
        with pytest.raises(OSError, match="not a regular file"):
            _text.read_text("/dev/zero")
    big = tmp_path / "big.toml"
    big.write_bytes(b"x" * 101)
    with pytest.raises(OSError, match="more than the limit of 100 bytes"):
        _text.read_text(big, limit=100)
    big.write_bytes(b"a\r\nb\rc\n")
    assert _text.read_text(big) == "a\nb\nc\n"

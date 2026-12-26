"""Interrupts, closed pipes and threads: runs stop promptly and quietly.

Every scenario that could hang runs in a child interpreter with a timeout,
so a regression fails instead of blocking the suite.
"""

from __future__ import annotations

import errno
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from typing import List

import pytest

import simpipe

# Two billion iterations: far longer than any test waits.
LONG = ".text\n_start:\n  li t0, 0\n  li t1, 2000000000\n1:\n  addi t0, t0, 1\n  blt t0, t1, 1b\n  li a7, 93\n  ecall\n"

POSIX = pytest.mark.skipif(os.name != "posix", reason="sends SIGINT to a child process")

# Ctrl-C from inside a child interpreter. On Windows `os.kill` with SIGINT
# terminates the process (exit status 2) instead of signalling it, and
# CTRL_C_EVENT would reach every process of the console: `raise_signal`
# runs the SIGINT handler as a console Ctrl-C does. On POSIX the signal is
# sent to the process, so it interrupts the main thread's waits.
CTRL_C = "signal.raise_signal(signal.SIGINT)" if os.name == "nt" else "os.kill(os.getpid(), signal.SIGINT)"


def child(script: str, timeout: float = 60) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        capture_output=True,
        text=True,
        timeout=timeout,
        stdin=subprocess.DEVNULL,
    )


def test_interrupt_stops_a_run_on_another_thread() -> None:
    sim = simpipe.Simulator(simpipe.Program.asm(LONG), "ooo-small")
    caught: List[BaseException] = []

    def run() -> None:
        try:
            sim.run()
        except BaseException as e:  # noqa: BLE001 - the interrupt is the result
            caught.append(e)

    t = threading.Thread(target=run)
    t.start()
    time.sleep(0.3)
    t0 = time.monotonic()
    sim.interrupt()
    t.join(20)
    assert not t.is_alive(), "the run did not stop"
    assert time.monotonic() - t0 < 10
    assert len(caught) == 1 and isinstance(caught[0], KeyboardInterrupt), caught
    # The simulation stays where it stopped and continues on request.
    cycle = sim.cycle
    assert cycle > 0
    assert sim.step(100) and sim.cycle > cycle


@pytest.mark.parametrize("call", ["sweep", "compare", "sweep_cores"])
def test_ctrl_c_stops_a_parallel_sweep_promptly(call: str) -> None:
    # Ctrl-C reaches the main thread only; the runs on the pool's threads
    # must stop too, and the queued ones must not start.
    calls = {
        "sweep": "simpipe.sweep(prog, 'ooo-small', {'ooo.rob_size': [16, 32, 64, 128, 192, 256]}, jobs=2)",
        "compare": "simpipe.compare(prog, {'a': 'ooo-small', 'b': 'inorder-scalar', 'c': 'ooo-medium'}, jobs=2)",
        "sweep_cores": "simpipe.sweep_cores(prog, [1, 2, 3, 4], jobs=2)",
    }
    r = child(
        f"""
        import os, signal, sys, threading, time
        import simpipe
        prog = simpipe.Program.asm({LONG!r})
        threading.Timer(1.0, lambda: {CTRL_C}).start()
        t0 = time.monotonic()
        try:
            {calls[call]}
        except KeyboardInterrupt:
            print("interrupted after %.1f s" % (time.monotonic() - t0))
            print("threads", threading.active_count())
            sys.exit(0)
        print("finished without the interrupt")
        """
    )
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    assert lines[0].startswith("interrupted after"), r.stdout + r.stderr
    assert float(lines[0].split()[2]) < 15, lines
    assert lines[1] == "threads 1", lines


@POSIX
def test_ctrl_c_stops_a_functional_run() -> None:
    r = child(
        f"""
        import os, signal, threading, time
        import simpipe
        threading.Timer(0.5, lambda: os.kill(os.getpid(), signal.SIGINT)).start()
        t0 = time.monotonic()
        try:
            simpipe.execute(simpipe.Program.asm({LONG!r}))
        except KeyboardInterrupt:
            print("interrupted after %.1f s" % (time.monotonic() - t0))
        """
    )
    assert r.returncode == 0, r.stderr
    assert r.stdout.startswith("interrupted after"), r.stdout + r.stderr
    assert float(r.stdout.split()[2]) < 10, r.stdout


def test_cli_to_a_closed_pipe_is_quiet() -> None:
    # `simpipe-py presets | head -1`: no traceback, no "Exception ignored".
    p = subprocess.Popen(
        [sys.executable, "-m", "simpipe", "presets"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert p.stdout is not None
    p.stdout.close()
    p.stdout = None  # closed: communicate() must not read it (Windows reads with a thread)
    _, err = p.communicate(timeout=60)
    assert p.returncode == 0, err.decode()
    assert b"Error" not in err and b"Exception" not in err, err.decode()


def test_the_windows_closed_pipe_error_is_a_broken_pipe(monkeypatch) -> None:
    # Windows reports a write to a pipe whose reader has gone as EINVAL.
    from simpipe import _pipe, cli

    einval = OSError(errno.EINVAL, "Invalid argument")
    r, w = os.pipe()
    try:
        with open(os.devnull, "wb") as null:
            assert _pipe.closed_pipe(BrokenPipeError(errno.EPIPE, "Broken pipe"))
            assert not _pipe.closed_pipe(ValueError("closed file"), w)
            monkeypatch.setattr(_pipe, "_WINDOWS", False)
            assert not _pipe.closed_pipe(einval, w)
            monkeypatch.setattr(_pipe, "_WINDOWS", True)
            assert _pipe.closed_pipe(einval, w)
            # Not a pipe, no descriptor, or the error of a named file.
            assert not _pipe.closed_pipe(einval, null.fileno())
            assert not _pipe.closed_pipe(einval)
            assert not _pipe.closed_pipe(OSError(errno.EINVAL, "not a regular file", "prog.s"), w)

        # The command line: quiet, status 0, when stdout is that pipe.
        def fail(argv: object) -> int:
            raise OSError(errno.EINVAL, "Invalid argument")

        quieted: List[int] = []
        monkeypatch.setattr(cli, "_main", fail)
        monkeypatch.setattr(cli, "_quiet_stdout", lambda: quieted.append(1))
        monkeypatch.setattr(cli, "_stdout_fd", lambda: w)
        assert cli.main(["presets"]) == 0 and quieted == [1]
        monkeypatch.setattr(cli, "_stdout_fd", lambda: None)
        assert cli.main(["presets"]) == 2 and quieted == [1]
    finally:
        os.close(r)
        os.close(w)


@POSIX
def test_cli_ctrl_c_ends_with_status_130(tmp_path) -> None:
    prog = tmp_path / "long.s"
    prog.write_text(LONG)
    p = subprocess.Popen(
        [sys.executable, "-m", "simpipe", "run", str(prog), "-p", "ooo-small"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    time.sleep(1.5)
    p.send_signal(signal.SIGINT)
    _, err = p.communicate(timeout=30)
    assert p.returncode == 130, err.decode()
    assert b"Traceback" not in err, err.decode()
    assert b"interrupted" in err

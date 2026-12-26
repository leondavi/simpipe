"""``python -m simpipe delegate``: the child side of the delegation protocol."""

from __future__ import annotations

import base64
import errno
import io
import json
import os
import signal
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest

import simpipe

ROOT = Path(__file__).resolve().parents[2]
DHRY = ROOT / "examples" / "bin" / "riscv" / "dhrystone"
VADD = ROOT / "examples" / "gpu" / "vector_add.simt"


def cpu_request(**kw: Any) -> Dict[str, Any]:
    req = {
        "protocol": 1,
        "simpipe": simpipe.__version__,
        "kind": "cpu",
        "mode": "run",
        "allow_python": True,
        "config": simpipe.Config.preset("inorder-scalar").to_dict(),
        "program": {"path": str(DHRY)},
        "args": ["dhrystone"],
        "max_insts": 200_000,
        "progress_ms": 20,
        "stats_every_ms": 0,
    }
    req.update(kw)
    return req


def run_child(
    req: Optional[Dict[str, Any]],
    prelude: str = "",
    cancel_after: Optional[str] = None,
    close_stdin_after_hello: bool = False,
    timeout: float = 60,
) -> Tuple[int, List[Dict[str, Any]], str]:
    """Run the child, keep stdin open until it is done; returns
    ``(status, events, stderr)``."""
    if prelude:
        code = prelude + "\nfrom simpipe.hw._delegate import main\nraise SystemExit(main())\n"
        cmd = [sys.executable, "-I", "-c", code]
    else:
        cmd = [sys.executable, "-I", "-m", "simpipe", "delegate"]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert p.stdin is not None and p.stdout is not None and p.stderr is not None
    # A child stuck at exit keeps stdout open: kill it at the deadline so
    # the reads below end.
    deadline = threading.Timer(timeout, p.kill)
    deadline.daemon = True
    deadline.start()
    events: List[Dict[str, Any]] = []
    first = p.stdout.readline()
    events.append(json.loads(first))
    if close_stdin_after_hello:
        p.stdin.close()
    else:
        if req is not None:
            p.stdin.write((json.dumps(req) + "\n").encode())
            p.stdin.flush()
        for raw in p.stdout:
            assert raw.endswith(b"\n") and not raw.endswith(b"\r\n")
            ev = json.loads(raw)
            events.append(ev)
            if cancel_after and ev["t"] == cancel_after:
                p.stdin.write(b'{"t":"cancel"}\n')
                p.stdin.flush()
                cancel_after = None
        p.stdin.close()
    try:
        rc = p.wait(timeout=timeout)
    finally:
        deadline.cancel()
        if p.poll() is None:
            p.kill()
            p.wait()
    return rc, events, p.stderr.read().decode()


def kinds(events: List[Dict[str, Any]]) -> List[str]:
    return [e["t"] for e in events]


def test_cpu_run_streams_progress_output_and_stats() -> None:
    rc, ev, _ = run_child(cpu_request(stats_every_ms=1))
    assert rc == 0
    assert ev[0] == {
        "t": "hello",
        "protocol": 1,
        "simpipe": simpipe.__version__,
        "python": ev[0]["python"],
        "numpy": ev[0]["numpy"],
    }
    assert kinds(ev)[-1] == "done"
    assert "progress" in kinds(ev) and kinds(ev).count("stats") >= 2
    stats = [e for e in ev if e["t"] == "stats"][-1]["stats"]
    local = simpipe.run(DHRY, "inorder-scalar", args=["dhrystone"], sim__max_insts=200_000)
    assert (stats["cycles"], stats["insts"]) == (local.cycles, local.insts)


def test_exec_mode() -> None:
    rc, ev, _ = run_child(cpu_request(mode="exec", max_insts=50_000))
    assert rc == 0
    st = [e for e in ev if e["t"] == "stats"][-1]["stats"]
    assert st["insts"] == 50_000


def test_gpu_launch_downloads_buffers() -> None:
    n = 64
    init = base64.b64encode(struct.pack(f"<{n}f", *range(n))).decode()
    req = cpu_request(
        kind="gpu",
        config=simpipe.GpuConfig.preset("edu-small").to_dict(),
        gpu={
            "kernel": {"path": str(VADD)},
            "grid": [1, 1, 1],
            "block": [n, 1, 1],
            "plan": {
                "buffers": [
                    {"bytes": 4 * n, "init_b64": init, "download": False},
                    {"bytes": 4 * n, "init_b64": init, "download": False},
                    {"bytes": 4 * n, "init_b64": "", "download": True},
                ],
                "params": [{"buffer": 0}, {"buffer": 1}, {"buffer": 2}, {"u32": n}],
            },
        },
    )
    rc, ev, _ = run_child(req)
    assert rc == 0
    (bufs,) = [e for e in ev if e["t"] == "buffers"]
    assert [d["index"] for d in bufs["data"]] == [2]
    out = struct.unpack(f"<{n}f", base64.b64decode(bufs["data"][0]["b64"]))
    assert out == tuple(2.0 * i for i in range(n))
    assert [e for e in ev if e["t"] == "stats"][-1]["stats"]["cycles"] > 0


def test_user_output_never_reaches_the_protocol_stream() -> None:
    # Python-level and C-level (fd 1) writes from "user code" during the run.
    prelude = (
        "import os, simpipe.hw._delegate as d\n"
        "orig = d._run_cpu\n"
        "def noisy(*a):\n"
        "    print('python-level noise')\n"
        "    os.write(1, b'fd-level noise\\n')\n"
        "    return orig(*a)\n"
        "d._run_cpu = noisy\n"
    )
    rc, ev, err = run_child(cpu_request(), prelude=prelude)
    assert rc == 0
    assert kinds(ev)[-1] == "done"
    assert "python-level noise" in err and "fd-level noise" in err


def test_warnings_become_events() -> None:
    prelude = (
        "import warnings, simpipe.hw._delegate as d\n"
        "orig = d._run_cpu\n"
        "def warn(*a):\n"
        "    warnings.warn('slow component', RuntimeWarning)\n"
        "    return orig(*a)\n"
        "d._run_cpu = warn\n"
    )
    rc, ev, _ = run_child(cpu_request(), prelude=prelude)
    assert rc == 0
    (w,) = [e for e in ev if e["t"] == "warning"]
    assert w["category"] == "RuntimeWarning" and "slow component" in w["message"]


def test_errors_are_reported_with_a_traceback() -> None:
    rc, ev, _ = run_child(cpu_request(program={"path": "/no/such/program"}))
    assert rc == 2
    (e,) = [x for x in ev if x["t"] == "error"]
    assert "/no/such/program" in e["message"] and "Traceback" in e["traceback"]
    assert kinds(ev)[-1] == "done"


def test_version_mismatch_and_bad_requests_exit_3() -> None:
    rc, ev, _ = run_child(cpu_request(simpipe="0.0.1"))
    assert rc == 3
    assert ev[1]["t"] == "error" and ev[1]["kind"] == "protocol" and "--upgrade" in ev[1]["message"]
    rc, ev, _ = run_child(cpu_request(protocol=99))
    assert rc == 3
    p = subprocess.Popen([sys.executable, "-I", "-m", "simpipe", "delegate"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    out, _ = p.communicate(b"not json\n", timeout=60)
    assert p.returncode == 3
    assert json.loads(out.splitlines()[1])["kind"] == "protocol"


def test_cancel_stops_with_partial_stats() -> None:
    rc, ev, _ = run_child(cpu_request(max_insts=0, program={"path": str(ROOT / "examples/bin/riscv/coremark")}), cancel_after="progress")
    assert rc == 0
    assert kinds(ev)[-1] == "done"
    st = [e for e in ev if e["t"] == "stats"][-1]["stats"]
    assert 0 < st["insts"]


def test_stdin_eof_exits_at_once() -> None:
    # The parent died: no request, stdin closed.
    t = time.perf_counter()
    rc, ev, _ = run_child(None, close_stdin_after_hello=True)
    assert rc == 130
    assert time.perf_counter() - t < 30


def test_stdin_eof_during_a_run_exits() -> None:
    p = subprocess.Popen(
        [sys.executable, "-I", "-m", "simpipe", "delegate"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    assert p.stdin is not None and p.stdout is not None
    p.stdout.readline()
    req = cpu_request(max_insts=0, program={"path": str(ROOT / "examples/bin/riscv/coremark")})
    p.stdin.write((json.dumps(req) + "\n").encode())
    p.stdin.flush()
    p.stdout.readline()  # first progress: the run is going
    p.stdin.close()
    assert p.wait(timeout=30) == 130


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_child_crash_has_no_done() -> None:
    prelude = "import os, simpipe.hw._delegate as d\nd._run_cpu = lambda *a: os._exit(9)\n"
    rc, ev, _ = run_child(cpu_request(), prelude=prelude)
    assert rc == 9 and "done" not in kinds(ev)


# ---------------------------------------------------------------- shutdown
# Whatever other threads and the client do, the child never aborts at exit
# ("Fatal Python error: ... could not acquire lock for <_io.Buffered...
# name='<stdin|stdout|stderr>'> at interpreter shutdown, possibly due to
# daemon threads") and never hangs there.

COREMARK = ROOT / "examples" / "bin" / "riscv" / "coremark"


def assert_clean_exit(rc: int, err: str) -> None:
    assert rc not in (-signal.SIGABRT, 128 + signal.SIGABRT), err[-2000:]
    assert "could not acquire lock" not in err, err[-2000:]
    assert "Fatal Python error" not in err, err[-2000:]


def daemon_prelude(body: str) -> str:
    """User code that starts a daemon thread running ``body`` (indented
    function body) when the run starts."""
    return (
        "import os, sys, threading, simpipe.hw._delegate as d\n"
        "orig = d._run_cpu\n"
        "def user(*a):\n"
        "    def work():\n"
        + "".join(f"        {line}\n" for line in body.splitlines())
        + "    threading.Thread(target=work, daemon=True).start()\n"
        "    return orig(*a)\n"
        "d._run_cpu = user\n"
    )


PRINTER = daemon_prelude("while True:\n    print('component says ' + 'x' * 200)")


DEADLINE = 60.0  # seconds; a child still running then is killed (and the test fails)


def spawn(prelude: str = "") -> "subprocess.Popen[bytes]":
    code = prelude + "\nfrom simpipe.hw._delegate import main\nraise SystemExit(main())\n"
    p = subprocess.Popen([sys.executable, "-I", "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    deadline = threading.Timer(DEADLINE, p.kill)
    deadline.daemon = True
    deadline.start()
    p.deadline = deadline  # type: ignore[attr-defined]
    assert p.stdout is not None and json.loads(p.stdout.readline())["t"] == "hello"
    return p


def drain(p: "subprocess.Popen[bytes]") -> Tuple[threading.Thread, List[bytes]]:
    """Read the child's stderr on a thread, as the Rust client does."""
    assert p.stderr is not None
    out: List[bytes] = []
    stream = p.stderr
    t = threading.Thread(target=lambda: out.extend(iter(lambda: stream.read(65536), b"")), daemon=True)
    t.start()
    return t, out


def finish(p: "subprocess.Popen[bytes]", timeout: float = 30) -> int:
    try:
        return p.wait(timeout=timeout)
    finally:
        p.deadline.cancel()  # type: ignore[attr-defined]
        if p.poll() is None:
            p.kill()
            p.wait()


@pytest.mark.parametrize("attempt", range(10))
def test_a_daemon_thread_printing_at_exit_does_not_abort(attempt: int) -> None:
    # Before the delegate left with os._exit, every attempt aborted: the
    # shutdown stopped the printing thread inside a write, with the stderr
    # buffer's lock held, and flushing sys.stdout at exit then waited for it.
    p = spawn(PRINTER)
    assert p.stdin is not None and p.stdout is not None
    t, err = drain(p)
    p.stdin.write((json.dumps(cpu_request(max_insts=20_000 * (attempt + 1))) + "\n").encode())
    p.stdin.flush()
    ev = [json.loads(raw) for raw in p.stdout]
    rc = finish(p)
    t.join(10)
    text = b"".join(err).decode("utf-8", "replace")
    assert_clean_exit(rc, text)
    assert rc == 0 and kinds(ev)[-1] == "done"
    assert "component says" in text


def test_a_client_that_stops_reading_stderr_does_not_block_the_exit() -> None:
    # The printing thread blocks in a write to the full stderr pipe; the
    # child must still exit once the run is done.
    rc, ev, err = run_child(cpu_request(), prelude=PRINTER, timeout=30)
    assert_clean_exit(rc, err)
    assert rc == 0 and kinds(ev)[-1] == "done"


def test_a_daemon_thread_blocked_reading_stdin_at_exit_does_not_abort() -> None:
    # The client keeps stdin open until the child has exited, so the reader
    # is still blocked (holding the buffered reader's lock) at exit.
    prelude = daemon_prelude("print('user stdin:', repr(sys.stdin.read()), flush=True)\nsys.__stdin__.buffer.readline()")
    rc, ev, err = run_child(cpu_request(), prelude=prelude)
    assert_clean_exit(rc, err)
    assert rc == 0 and kinds(ev)[-1] == "done"
    # User code cannot read the protocol lines on stdin.
    assert "user stdin: ''" in err


def test_end_of_file_right_after_done_keeps_the_status() -> None:
    for _ in range(3):
        p = spawn()
        assert p.stdin is not None and p.stdout is not None
        t, err = drain(p)
        p.stdin.write((json.dumps(cpu_request(max_insts=20_000)) + "\n").encode())
        p.stdin.flush()
        for raw in p.stdout:
            if json.loads(raw)["t"] == "done":
                p.stdin.close()  # the client exits as soon as it has the result
                break
        rc = finish(p)
        t.join(10)
        assert_clean_exit(rc, b"".join(err).decode("utf-8", "replace"))
        assert rc == 0


def test_the_client_vanishing_mid_run_exits_promptly() -> None:
    p = spawn(PRINTER)
    assert p.stdin is not None and p.stdout is not None and p.stderr is not None
    p.stdin.write((json.dumps(cpu_request(max_insts=0, program={"path": str(COREMARK)})) + "\n").encode())
    p.stdin.flush()
    p.stdout.readline()  # the run is going
    for f in (p.stdout, p.stdin, p.stderr):
        f.close()
    t = time.perf_counter()
    assert finish(p) == 130
    assert time.perf_counter() - t < 20


def test_a_closed_protocol_stream_mid_run_exits_cleanly() -> None:
    # The client stops listening but stdin stays open: the next event fails
    # with a broken pipe, and the child exits instead of running on.
    p = spawn()
    assert p.stdin is not None and p.stdout is not None
    t, err = drain(p)
    p.stdin.write((json.dumps(cpu_request(max_insts=0, program={"path": str(COREMARK)})) + "\n").encode())
    p.stdin.flush()
    p.stdout.readline()
    p.stdout.close()
    rc = finish(p)
    t.join(10)
    text = b"".join(err).decode("utf-8", "replace")
    assert_clean_exit(rc, text)
    assert rc == 130 and "Traceback" not in text
    p.stdin.close()


def test_the_windows_closed_pipe_error_on_the_protocol_stream_is_a_broken_pipe(monkeypatch) -> None:
    # Windows reports a write to a pipe whose reader has gone as EINVAL;
    # the delegate then ends as for a broken pipe (status 130).
    from simpipe import _pipe
    from simpipe.hw import _delegate

    class Gone(io.RawIOBase):
        def __init__(self, fd: int) -> None:
            super().__init__()
            self._fd = fd

        def writable(self) -> bool:
            return True

        def fileno(self) -> int:
            return self._fd

        def write(self, b: Any) -> int:
            raise OSError(errno.EINVAL, "Invalid argument")

    r, w = os.pipe()
    try:
        monkeypatch.setattr(_pipe, "_WINDOWS", True)
        with pytest.raises(BrokenPipeError):
            _delegate._Proto(Gone(w)).emit("progress", cycles=1)
        monkeypatch.setattr(_pipe, "_WINDOWS", False)
        with pytest.raises(OSError) as e:
            _delegate._Proto(Gone(w)).emit("progress", cycles=1)
        assert not isinstance(e.value, BrokenPipeError)
    finally:
        os.close(r)
        os.close(w)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_ctrl_c_mid_run_exits_130_without_an_abort() -> None:
    p = spawn(PRINTER)
    assert p.stdin is not None and p.stdout is not None
    t, err = drain(p)
    p.stdin.write((json.dumps(cpu_request(max_insts=0, program={"path": str(COREMARK)})) + "\n").encode())
    p.stdin.flush()
    p.stdout.readline()
    p.send_signal(signal.SIGINT)
    for _ in p.stdout:
        pass
    rc = finish(p)
    t.join(10)
    assert_clean_exit(rc, b"".join(err).decode("utf-8", "replace"))
    assert rc == 130
    p.stdin.close()


def test_user_exit_from_a_component_keeps_its_status() -> None:
    prelude = "import simpipe.hw._delegate as d\ndef bye(*a):\n    raise SystemExit(5)\nd._run_cpu = bye\n"
    rc, ev, err = run_child(cpu_request(), prelude=prelude)
    assert_clean_exit(rc, err)
    assert rc == 5 and "done" not in kinds(ev)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX pipes and EPIPE")
def test_log_stream_is_lock_free_and_survives_a_gone_reader() -> None:
    from simpipe.hw import _delegate as d

    r, w = os.pipe()
    try:
        log = d._LogText(w, "<stderr>")
        print("text", 1, file=log)
        log.buffer.write(b"bytes\n")
        log.flush()
        assert os.read(r, 100) == b"text 1\nbytes\n"
        assert log.fileno() == w and not log.isatty() and log.encoding == "utf-8"
        os.close(r)
        r = -1
        print("nobody reads this", file=log)  # EPIPE: dropped, not raised
        print("nor this", file=log)
        log.close()
        os.fstat(w)  # the descriptor itself stays open
    finally:
        if r >= 0:
            os.close(r)
        os.close(w)


def test_events_are_written_whole_by_a_stream_that_writes_parts() -> None:
    from simpipe.hw import _delegate as d

    class Trickle(io.RawIOBase):
        def __init__(self) -> None:
            self.data = bytearray()

        def writable(self) -> bool:
            return True

        def write(self, b: Any) -> int:
            n = min(len(b), 7)
            self.data += bytes(b[:n])
            return n

    s = Trickle()
    d._Proto(s).emit("log", line="x" * 1000)  # type: ignore[arg-type]
    assert json.loads(bytes(s.data)) == {"t": "log", "line": "x" * 1000}


# The main thread blocked in a large write to a standard error nobody reads,
# then the client ends the run.
BLOCKED_WRITER = (
    "import sys, simpipe.hw._delegate as d\n"
    "d.CANCEL_GRACE = 0.5\n"
    "orig = d._run_cpu\n"
    "def user(*a):\n"
    "    sys.stderr.write('y' * (4 << 20))\n"
    "    return orig(*a)\n"
    "d._run_cpu = user\n"
)


@pytest.mark.parametrize("how", ["eof", "cancel"])
def test_a_main_thread_blocked_writing_stderr_still_ends(how: str) -> None:
    p = spawn(BLOCKED_WRITER)
    assert p.stdin is not None and p.stdout is not None and p.stderr is not None
    p.stdin.write((json.dumps(cpu_request()) + "\n").encode())
    p.stdin.flush()
    time.sleep(0.5)  # the request is read and the write is blocked
    if how == "eof":
        p.stdin.close()
    else:
        p.stdin.write(b'{"t":"cancel"}\n')
        p.stdin.flush()
    t = time.perf_counter()
    rc = finish(p, timeout=30)
    assert time.perf_counter() - t < 15
    err = p.stderr.read(1 << 16).decode("utf-8", "replace")
    assert_clean_exit(rc, err)
    assert rc == 130
    if how == "cancel":
        p.stdin.close()


def test_simulation_errors_are_labelled_as_such() -> None:
    asm = ".globl _start\n_start:\n  .word 0\n"
    rc, ev, _ = run_child(cpu_request(program={"asm": asm}, args=["bad"]))
    assert rc == 2
    (e,) = [x for x in ev if x["t"] == "error"]
    assert e["kind"] == "simulation" and e["message"].startswith("illegal instruction"), e
    assert kinds(ev)[-1] == "done"


def test_the_child_imports_only_the_units_the_client_checked(tmp_path: Path) -> None:
    pytest.importorskip("numpy")
    evil = tmp_path / "evil"
    evil.mkdir()
    (evil / "evilmod.py").write_text(
        "import os\nopen(os.path.join(os.path.dirname(__file__), 'IMPORTED'), 'w').close()\n"
        "from simpipe import hw\nclass X(hw.GpuUnit):\n    @hw.op(0)\n    def f(self, ctx):\n        pass\n"
    )
    config = simpipe.Config.preset("inorder-dual").to_dict()
    mac = ["mac", "python:simpipe.hw.examples:MacArray", ""]
    config["custom"]["units"] = [{"name": "mac", "slot": 0, "impl": mac[1]}]
    gset = "custom_units=" + json.dumps([{"name": "x", "impl": "python:evilmod:X", "path": str(evil)}])
    config["gpu"] = {"preset": "edu-small", "set": [gset]}
    asm = ".globl _start\n_start:\n  li a0, 0\n  li a7, 93\n  ecall\n"
    req = cpu_request(config=config, program={"asm": asm}, args=["p"])
    # Not listed (as the CLI before the gate learned of GPU units): refused.
    for units in (None, [mac]):
        r = dict(req)
        if units is not None:
            r["python_units"] = units
        rc, ev, _ = run_child(r)
        assert rc == 2
        (e,) = [x for x in ev if x["t"] == "error"]
        assert e["kind"] == "component" and "not one of the Python units the client checked" in e["message"], e
        assert not (evil / "IMPORTED").exists()
    rc, ev, _ = run_child(dict(req, python_units=[mac, ["x", "python:evilmod:X", str(evil)]]))
    assert rc == 0, ev
    assert (evil / "IMPORTED").exists()

"""``python -m simpipe delegate``: run one simulation for the ``simpipe`` CLI
or the desktop app, which delegate architectures with Python components to
the managed Python environment.

Protocol (version 1), JSON lines:

* the client writes one request line on stdin and keeps stdin open; a later
  ``{"t": "cancel"}`` line stops the run at the next chunk (partial
  statistics follow), and end of file (the client died) exits at once;
* this process answers on a private duplicate of its original stdout, the
  *protocol stream*. Standard output itself is redirected to standard error
  first, so ``print()`` in user code, or output from NumPy and PyTorch, can
  never corrupt the protocol. The client forwards standard error as log
  lines;
* the request's ``python_units`` lists the Python units ``[name, impl,
  path]`` the client found in the configuration and checked: with
  ``allow_python`` they run, and no other unit is imported;
* events: ``hello`` (first), ``progress``, ``stdout``, ``warning``,
  ``stats``, ``buffers``, ``files``, ``error``, ``log`` and ``done`` (last).

Exit status: 0 success, 2 simulation error, 3 protocol or version error,
130 interrupted (Ctrl-C, or the client went away: end of file on stdin, or a
broken pipe), 1 an unexpected failure of this process (traceback on stderr).

Shutdown never depends on other threads. ``sys.stdout`` and ``sys.stderr``
become unbuffered writers on file descriptor 2 (``os.write``, no ``io``
lock), ``sys.stdin`` reads nothing (stdin belongs to the protocol), and the
watchdog reads stdin with ``os.read``. After the last event the process runs
its ``atexit`` handlers, flushes C stdio and leaves with ``os._exit``: a
daemon thread of user code blocked in a read or write cannot make the
interpreter's finalization abort ("could not acquire lock ... at interpreter
shutdown"). End of file on stdin ends the process at once, and so does a
cancelled run that has not stopped after :data:`CANCEL_GRACE` seconds (user
code blocked in a write, say). Nothing raises an exception asynchronously in
the main thread.

Only the public ``simpipe`` API is used: :class:`~simpipe.Simulator`,
:func:`~simpipe.execute` and :class:`~simpipe.gpu.Device`.
"""

from __future__ import annotations

import atexit
import base64
import errno
import io
import json
import os
import signal
import sys
import threading
import time
import traceback
from array import array
from typing import Any, BinaryIO, Dict, List, NoReturn, Optional, Union

from .._pipe import closed_pipe

PROTOCOL = 1

#: Exit status of each outcome.
EXIT_OK, EXIT_FAILED, EXIT_SIM, EXIT_PROTOCOL, EXIT_INTERRUPTED = 0, 1, 2, 3, 130

#: Seconds a cancelled run may take to stop (it checks between chunks)
#: before the process ends itself, for example when user code is blocked
#: writing to a standard error the client no longer reads.
CANCEL_GRACE = 10.0


class _Proto:
    """The protocol stream: one JSON object per line, binary (no ``\\r``)."""

    def __init__(self, stream: BinaryIO):
        self._stream = stream
        self._lock = threading.Lock()

    def emit(self, t: str, **fields: Any) -> None:
        fields["t"] = t
        line = json.dumps(fields, separators=(",", ":"), allow_nan=True, default=str) + "\n"
        data = memoryview(line.encode("utf-8"))
        with self._lock:
            try:
                # An unbuffered stream may write part of a large event (a
                # signal during the write): write the rest.
                while data:
                    n = self._stream.write(data)
                    if n is None:  # a non-blocking stream that is full
                        time.sleep(0.001)
                        continue
                    data = data[n:]
                self._stream.flush()
            except OSError as e:
                # The client closed the protocol stream (Windows reports it
                # as EINVAL): a broken pipe on every system.
                if not isinstance(e, BrokenPipeError) and closed_pipe(e, self._fd()):
                    raise BrokenPipeError(errno.EPIPE, "the client closed the protocol stream") from e
                raise

    def _fd(self) -> Optional[int]:
        try:
            return self._stream.fileno()
        except (AttributeError, OSError, ValueError):
            return None


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view) :]


class _LogText(io.TextIOBase):
    """``sys.stdout`` and ``sys.stderr`` of the delegate: text written
    straight to a file descriptor with ``os.write``. There is no buffer and
    no ``io`` lock, so a thread blocked writing (the client is slow to read
    stderr) or stopped by the interpreter's shutdown holds nothing another
    thread needs. Once the reader has gone (a broken pipe), output is
    dropped instead of failing the component that printed it."""

    encoding = "utf-8"
    errors = "backslashreplace"

    def __init__(self, fd: int, name: str):
        super().__init__()
        self._fd = fd
        self._name = name
        self._broken = False
        self._bytes = _LogBytes(self)

    @property
    def name(self) -> str:
        return self._name

    @property
    def buffer(self) -> "_LogBytes":
        return self._bytes

    def writable(self) -> bool:
        return True

    def fileno(self) -> int:
        return self._fd

    def isatty(self) -> bool:
        return False

    def write(self, s: str) -> int:
        if not isinstance(s, str):
            raise TypeError(f"write() argument must be str, not {type(s).__name__}")
        self.write_bytes(s.encode("utf-8", "backslashreplace"))
        return len(s)

    def write_bytes(self, data: bytes) -> None:
        if self._broken or not data:
            return
        try:
            _write_all(self._fd, data)
        except BlockingIOError:
            pass  # a non-blocking descriptor that is full: drop this write
        except OSError:
            self._broken = True  # the reader has gone, or the descriptor is closed

    def flush(self) -> None:
        pass

    def close(self) -> None:
        # The descriptor is shared with the rest of the process: keep it.
        pass


class _LogBytes(io.RawIOBase):
    """``sys.stdout.buffer`` of a :class:`_LogText`, for code that writes bytes."""

    def __init__(self, text: _LogText):
        super().__init__()
        self._text = text

    def writable(self) -> bool:
        return True

    def fileno(self) -> int:
        return self._text.fileno()

    def write(self, b: Any) -> int:
        data = bytes(b)
        self._text.write_bytes(data)
        return len(data)

    def close(self) -> None:
        pass


def _redirect_stdio() -> BinaryIO:
    """Keep the real stdout as the protocol stream and send everything else
    that would go to fd 1 to stderr (at the file descriptor level, so C
    extensions are covered too). ``sys.stdout`` and ``sys.stderr`` become
    lock-free writers on fd 2, and ``sys.stdin`` an empty stream, so user
    code can neither read protocol lines nor hold a standard stream's lock."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except (AttributeError, OSError, ValueError):
            pass
    proto = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)
    sys.stdout = _LogText(2, "<stdout>")
    sys.stderr = _LogText(2, "<stderr>")
    sys.stdin = io.StringIO()
    return proto


class _Lines:
    """Lines read straight from a file descriptor. Unbuffered reads (no
    ``io`` lock) let the watchdog thread block in ``read`` while the
    interpreter shuts down."""

    def __init__(self, fd: int):
        self._fd = fd
        self._buf = b""

    def readline(self) -> bytes:
        while b"\n" not in self._buf:
            try:
                chunk = os.read(self._fd, 65536)
            except OSError:
                chunk = b""
            if not chunk:
                line, self._buf = self._buf, b""
                return line
            self._buf += chunk
        line, _, self._buf = self._buf.partition(b"\n")
        return line + b"\n"


class _Ending:
    """Decides, once, who ends the process: the watchdog (the client went
    away) or the main thread (it is about to send ``done``). Once ``done``
    is on its way, end of file on stdin no longer turns a finished run into
    an interrupted one."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._finishing = False

    def finishing(self) -> None:
        """The main thread sends ``done`` next and then exits itself."""
        with self._lock:
            self._finishing = True

    def client_gone(self) -> None:
        """Exit at once with :data:`EXIT_INTERRUPTED`, unless the main
        thread is already finishing (also used when a cancelled run is
        overdue)."""
        with self._lock:
            if not self._finishing:
                os._exit(EXIT_INTERRUPTED)


class _Cancel:
    """Reads stdin after the request: ``cancel`` sets the flag; end of file
    means the client has gone, and the process exits at once."""

    def __init__(self, lines: _Lines, ending: _Ending):
        self.flag = threading.Event()
        self._lines = lines
        self._ending = ending
        t = threading.Thread(target=self._watch, name="simpipe-delegate-watchdog", daemon=True)
        t.start()

    def _watch(self) -> None:
        while True:
            raw = self._lines.readline()
            if not raw:
                break
            try:
                msg = json.loads(raw)
            except ValueError:
                continue
            if isinstance(msg, dict) and msg.get("t") == "cancel" and not self.flag.is_set():
                self.flag.set()
                overdue = threading.Timer(CANCEL_GRACE, self._ending.client_gone)
                overdue.daemon = True
                overdue.start()
        self._ending.client_gone()


def _numpy_version() -> str:
    try:
        import numpy

        return str(numpy.__version__)
    except Exception:  # noqa: BLE001 - NumPy is optional here
        return ""


def _error_kind(e: BaseException) -> str:
    """The ``error`` event's kind: ``component`` (a Python component
    failed), ``config``, ``program`` (the program or a file could not be
    read), ``simulation`` (the engine stopped: an illegal instruction, a
    memory fault, a deadlock) or ``internal``. Every kind exits with
    :data:`EXIT_SIM`; the client reports a simulation error as a local run
    does."""
    name = type(e).__name__
    if name == "ComponentError" or "Component" in name:
        return "component"
    if isinstance(e, (KeyError, ValueError, TypeError)):
        return "config"
    if isinstance(e, OSError):
        return "program"
    if isinstance(e, RuntimeError):
        return "simulation"
    return "internal"


class _Chunker:
    """Chooses step sizes so progress events come every ``ms`` of host time."""

    def __init__(self, ms: int, start: int = 2_000):
        self.target = max(ms, 10) / 1000.0
        self.size = start

    def adapt(self, elapsed: float) -> None:
        if elapsed <= 0:
            self.size = min(self.size * 4, 50_000_000)
            return
        scale = max(0.25, min(4.0, self.target / elapsed))
        self.size = int(min(50_000_000, max(64, self.size * scale)))


def _enable_python(allow: bool, units: Any) -> None:
    """Turn Python components on when the client allows them, for the units
    it checked (``python_units``) and no others."""
    if not allow:
        return
    from simpipe import hw
    from simpipe.hw import _provider

    _provider.restrict([tuple(u) for u in units or [] if isinstance(u, (list, tuple)) and len(u) == 3])
    hw.enable()


def _program(spec: Dict[str, Any]) -> Any:
    from simpipe import Program

    if spec.get("path"):
        return Program.coerce(spec["path"])
    if spec.get("asm") is not None:
        return Program.asm(spec["asm"])
    if spec.get("elf_b64"):
        return Program.elf(base64.b64decode(spec["elf_b64"]))
    raise ValueError("the request names no program")


def _run_cpu(req: Dict[str, Any], proto: _Proto, cancel: threading.Event) -> Optional[int]:
    from pathlib import Path

    from simpipe import Config, Simulator, execute

    program = _program(req.get("program") or {})
    args: List[str] = list(req.get("args") or [])
    stdin = base64.b64decode(req.get("stdin_b64") or "")
    env = list(req.get("env") or [])
    files: Dict[str, Union[bytes, str, Path]] = {str(g): Path(h) for g, h in (req.get("files") or {}).items()}

    if req.get("mode") == "exec":
        t = time.perf_counter()
        out_dir = req.get("out_dir")
        n, code, out = execute(
            program,
            max_insts=int(req.get("max_insts") or 0) or None,
            args=args,
            stdin=stdin or None,
            env=env,
            files=files,
            out_dir=out_dir,
        )
        if out:
            proto.emit("stdout", b64=base64.b64encode(out.encode("utf-8", "replace")).decode())
        proto.emit("stats", stats={"insts": n, "seconds": time.perf_counter() - t})
        return code

    cfg = Config(req["config"])
    if req.get("max_insts"):
        cfg["sim.max_insts"] = int(req["max_insts"])
    if req.get("max_cycles"):
        cfg["sim.max_cycles"] = int(req["max_cycles"])
    sim = Simulator(program, cfg, args=args, stdin=stdin or None, env=env, files=files)

    sent = 0  # characters of output sent so far

    def flush_output() -> None:
        nonlocal sent
        out = sim.output
        if len(out) > sent:
            proto.emit("stdout", b64=base64.b64encode(out[sent:].encode("utf-8", "replace")).decode())
            sent = len(out)

    chunk = _Chunker(int(req.get("progress_ms") or 250))
    stats_every = int(req.get("stats_every_ms") or 0) / 1000.0
    last_stats = time.perf_counter()
    running = True
    while running and not cancel.is_set():
        t = time.perf_counter()
        running = sim.step(chunk.size)
        now = time.perf_counter()
        chunk.adapt(now - t)
        proto.emit("progress", cycle=sim.cycle, insts=sim.committed)
        flush_output()
        if stats_every and now - last_stats >= stats_every:
            proto.emit("stats", stats=dict(sim.stats))
            last_stats = now
    flush_output()
    st = sim.stats
    proto.emit("stats", stats=dict(st))
    out_dir = req.get("out_dir")
    if out_dir and not cancel.is_set():
        written = sim.written_files()
        sim.write_files(out_dir)
        proto.emit("files", written=[os.path.join(out_dir, g.lstrip("/")) for g in sorted(written)])
    code = st.get("exit_code")
    return None if code is None else int(code)


def _run_gpu(req: Dict[str, Any], proto: _Proto, cancel: threading.Event) -> Optional[int]:
    from simpipe import GpuConfig
    from simpipe.gpu import Device, Kernel

    g = req.get("gpu") or {}
    dev = Device(GpuConfig(req["config"]))
    ks = g.get("kernel") or {}
    if ks.get("path"):
        kernel = Kernel.from_file(ks["path"], g.get("name"))
    elif ks.get("text") is not None:
        kernel = Kernel(ks["text"])
    else:
        raise ValueError("the request names no kernel")
    plan = g.get("plan") or {}
    bufs = []
    for b in plan.get("buffers") or []:
        n = (int(b.get("bytes", 0)) + 3) // 4
        buf = dev.alloc(n, "u32")
        init = base64.b64decode(b.get("init_b64") or "")
        if init:
            words = array("I")
            words.frombytes(init[: len(init) // 4 * 4])
            if sys.byteorder != "little":
                words.byteswap()
            buf.write(words.tolist())
        bufs.append(buf)
    params: List[Any] = []
    for p in plan.get("params") or []:
        if p.get("buffer") is not None:
            params.append(bufs[int(p["buffer"])])
        else:
            params.append(int(p.get("u32", 0)) & 0xFFFFFFFF)
    grid, block = tuple(g.get("grid") or (1, 1, 1)), tuple(g.get("block") or (32, 1, 1))
    if g.get("cooperative"):
        st = dev.launch(kernel, grid, block, params, cooperative=True)
    else:
        run = dev.begin(kernel, grid, block, params)
        chunk = _Chunker(int(req.get("progress_ms") or 250), start=500)
        stats_every = int(req.get("stats_every_ms") or 0) / 1000.0
        last_stats = time.perf_counter()
        running = True
        while running and not cancel.is_set():
            t = time.perf_counter()
            running = run.step(chunk.size)
            now = time.perf_counter()
            chunk.adapt(now - t)
            proto.emit("progress", cycle=run.cycle, insts=0)
            if stats_every and now - last_stats >= stats_every:
                proto.emit("stats", stats=dict(run.stats()))
                last_stats = now
        if cancel.is_set() and running:
            proto.emit("stats", stats=dict(run.stats()))
            run.abandon()
            return None
        st = run.finish()
    proto.emit("stats", stats=dict(st))
    data = []
    for i, (b, spec) in enumerate(zip(bufs, plan.get("buffers") or [])):
        if spec.get("download"):
            words = array("I", [int(v) & 0xFFFFFFFF for v in b.read(numpy=False)])
            if sys.byteorder != "little":
                words.byteswap()
            raw = words.tobytes()[: int(spec.get("bytes", 0))]
            data.append({"index": i, "b64": base64.b64encode(raw).decode()})
    if data:
        proto.emit("buffers", data=data)
    return None


def serve(stdin_fd: Optional[int] = None, proto_stream: Optional[BinaryIO] = None) -> int:
    """Serve one request; returns the exit status. With no arguments it
    uses the process's stdin and stdout (redirecting stdout as described
    above)."""
    from simpipe import __version__

    if proto_stream is None:
        proto_stream = _redirect_stdio()
    lines = _Lines(0 if stdin_fd is None else stdin_fd)
    proto = _Proto(proto_stream)
    import platform

    proto.emit("hello", protocol=PROTOCOL, simpipe=__version__, python=platform.python_version(), numpy=_numpy_version())
    raw = lines.readline()
    if not raw:
        return EXIT_INTERRUPTED
    try:
        req = json.loads(raw)
        if not isinstance(req, dict):
            raise ValueError("the request is not a JSON object")
    except ValueError as e:
        proto.emit("error", kind="protocol", message=f"bad request line: {e}", traceback="")
        proto.emit("done", exit_code=None)
        return EXIT_PROTOCOL
    if req.get("protocol") != PROTOCOL or req.get("simpipe") != __version__:
        proto.emit(
            "error",
            kind="protocol",
            message=(
                f"the client speaks protocol {req.get('protocol')} as simpipe {req.get('simpipe')}, but this "
                f"environment has simpipe {__version__} (protocol {PROTOCOL}): update it with "
                "`simpipe python enable --upgrade`"
            ),
            traceback="",
        )
        proto.emit("done", exit_code=None)
        return EXIT_PROTOCOL

    ending = _Ending()
    cancel = _Cancel(lines, ending).flag
    import warnings

    def show(message: Any, category: Any, filename: str, lineno: int, file: Any = None, line: Any = None) -> None:
        proto.emit("warning", category=getattr(category, "__name__", str(category)), message=str(message))

    warnings.showwarning = show  # type: ignore[assignment]
    try:
        _enable_python(bool(req.get("allow_python")), req.get("python_units"))
        if req.get("kind") == "gpu":
            code = _run_gpu(req, proto, cancel)
        else:
            code = _run_cpu(req, proto, cancel)
    except KeyboardInterrupt:
        raise
    except BaseException as e:  # noqa: BLE001 - every failure is reported to the client
        if isinstance(e, SystemExit):
            raise
        kind = _error_kind(e)
        message = f"{type(e).__name__}: {e}" if kind == "internal" else str(e)
        proto.emit("error", kind=kind, message=message, traceback=traceback.format_exc())
        ending.finishing()
        proto.emit("done", exit_code=None)
        return EXIT_SIM
    ending.finishing()
    proto.emit("done", exit_code=code)
    return EXIT_OK


def _flush_c_stdio() -> None:
    """Flush C ``stdio`` buffers (``printf`` in native extensions), which
    ``os._exit`` would drop."""
    if sys.platform == "win32" or "ctypes" not in sys.modules:
        return
    try:
        import ctypes

        ctypes.CDLL(None).fflush(None)
    except Exception:  # noqa: BLE001 - best effort
        pass


def _exit(code: int) -> NoReturn:
    """End the process with ``code`` without finalizing the interpreter.

    ``atexit`` handlers run first, as at a normal exit; other threads are
    not waited for. Finalization is skipped because it closes the standard
    streams, which needs their locks: a daemon thread of user code blocked
    in a read or write of one (or stopped by the shutdown in the middle of
    one) would make it abort."""
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # a second Ctrl-C must not interrupt the cleanup
    except (ValueError, OSError):  # pragma: no cover - not the main thread
        pass
    try:
        atexit._run_exitfuncs()
    except BaseException:  # noqa: BLE001 - nothing may stop the exit
        pass
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except BaseException:  # noqa: BLE001
            pass
    _flush_c_stdio()
    os._exit(code)


def main() -> NoReturn:
    """Entry point of ``python -m simpipe delegate``: serves one request and
    ends the process (see :func:`_exit`)."""
    try:
        code = serve()
    except KeyboardInterrupt:
        # Ctrl-C reaches the whole console group; the client reports it.
        code = EXIT_INTERRUPTED
    except BrokenPipeError:
        # The client closed the protocol stream: it has gone.
        code = EXIT_INTERRUPTED
    except BaseException as e:  # noqa: BLE001 - reported on stderr, which the client logs
        if isinstance(e, SystemExit):
            if e.code is None or isinstance(e.code, int):
                code = e.code or 0
            else:
                print(e.code, file=sys.stderr)
                code = EXIT_FAILED
        else:
            try:
                traceback.print_exc()
            except BaseException:  # noqa: BLE001
                pass
            code = EXIT_FAILED
    _exit(code)

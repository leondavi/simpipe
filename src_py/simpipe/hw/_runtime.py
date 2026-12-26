"""The runtime of one bound component instance.

The engine (``simpipe._core``) drives it: it gathers port operands into
the persistent scratch buffers made here, calls :meth:`Runtime.call` (CPU)
or :meth:`Runtime.gcall` (GPU) once per operation, scatters the outputs,
checks for references kept to the buffers, times every call and computes
a CRC of the outputs. This module keeps the Python half: dispatch to the
op method, return-value checks, the opt-in checks, warnings and the
summary that goes into ``stats["python_components"]``.
"""

from __future__ import annotations

import inspect
import operator
import sys
import time
import warnings
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

from ._component import CPU_SOURCES, GPU_SOURCES, Component, Context, OpSpec, Port, SgContext
from ._warnings import ComponentError, PythonComponentPerformanceWarning, PythonComponentWarning

#: Largest scratch buffer of one port (bytes).
MAX_PORT_BYTES = 64 << 20
_U64 = (1 << 64) - 1
_IO_CODE = {"in": 0, "out": 1, "inout": 2}
_TRACEBACK_FRAMES = 8


def numpy() -> Any:
    """NumPy, or :class:`ComponentError` with the install line."""
    try:
        import numpy as np
    except ImportError:
        raise ComponentError(install_hint("Python components need NumPy")) from None
    return np


def install_hint(what: str) -> str:
    try:
        from .. import __version__ as ver
    except Exception:  # pragma: no cover - the package always has a version
        ver = "X.Y.Z"
    url = f"https://github.com/leondavi/simpipe/releases/expanded_assets/v{ver}"
    return (
        f"{what}: pip install 'simpipe[components]=={ver}' -f {url} "
        "(or enable Python mode: simpipe python enable)"
    )


def peak_rss() -> int:
    """Peak resident memory of this process in bytes (0 if unknown)."""
    try:
        import resource

        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(r) if sys.platform == "darwin" else int(r) * 1024
    except ImportError:
        pass
    try:  # Windows
        import ctypes
        from ctypes import wintypes

        class _Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        c = _Counters()
        c.cb = ctypes.sizeof(c)
        k32 = ctypes.WinDLL("psapi")  # type: ignore[attr-defined]
        proc = ctypes.windll.kernel32.GetCurrentProcess()  # type: ignore[attr-defined]
        if k32.GetProcessMemoryInfo(proc, ctypes.byref(c), c.cb):
            return int(c.PeakWorkingSetSize)
    except Exception:
        pass
    return 0


class _BoundPort:
    __slots__ = ("name", "port", "dtype", "shape", "nbytes", "base", "view", "io", "at", "float")

    def __init__(self, name: str, port: Port, dtype: Any, shape: Tuple[int, ...], nbytes: int) -> None:
        self.name, self.port, self.dtype, self.shape, self.nbytes = name, port, dtype, shape, nbytes
        self.io, self.at = port.io, port.at
        self.float = dtype.kind in "fc"
        self.base: Any = None
        self.view: Any = None


class _BoundOp:
    __slots__ = (
        "func", "name", "method", "ports", "views", "positional", "kw", "outs", "queue",
        "stacked", "slow", "single_out",
    )

    def __init__(self) -> None:
        self.func = 0
        self.name = ""
        self.method: Any = None
        self.positional = False
        self.queue = 0
        self.slow = False
        self.ports: List[_BoundPort] = []
        self.views: Tuple[Any, ...] = ()
        self.kw: Dict[str, Any] = {}
        self.outs: List[_BoundPort] = []
        self.stacked: Dict[int, List[Tuple[Any, Any]]] = {}
        self.single_out: Optional[_BoundPort] = None


class Runtime:
    """One component instance bound to a simulation (CPU: one per core;
    GPU: one per device, shared by its CUs)."""

    def __init__(
        self,
        provider: Any,
        comp: Component,
        unit: Dict[str, Any],
        kind: str,
        index: int,
        sg_size: int = 0,
    ) -> None:
        np = numpy()
        self.np = np
        self.provider = provider
        self.comp = comp
        self.unit = unit
        self.kind = kind
        self.index = index
        self.sg_size = sg_size
        self.name: str = str(unit.get("name") or comp.name)
        cls = type(comp)
        # The unit's configured timing replaces the class defaults on the
        # instance, so an op can use `self.latency` (GPU: `busy` is the
        # unit's `interval`).
        timing = ("latency", "pipelined", "interval") if kind == "cpu" else ("latency", "interval")
        for key in timing:
            if key in unit:
                setattr(comp, "busy" if (kind == "gpu" and key == "interval") else key, unit[key])
        self.checks = cls.checks
        self.stateless = bool(cls.stateless)
        self.calls = 0
        self.queued_calls = 0
        self.batches = 0
        self.escapes = 0
        self.det_checks = 0
        self.det_mismatches = 0
        self.rss_growth = 0
        self.warnings: List[str] = []
        self._warned: set = set()
        self._rss0 = peak_rss()
        self._rss: Deque[int] = deque(maxlen=4)
        self._in_batch = False
        self._trace: Any = None
        self.mem: Any = None  # the engine's memory port during a CPU call
        # The eight argument registers of the call (the engine writes the bytes).
        self.args_base = np.zeros(64, dtype=np.uint8)
        self.args_scratch = self.args_base.view(np.uint64)
        self.ctx: Any = Context(self) if kind == "cpu" else SgContext(self)
        n = 124 if kind == "cpu" else 256
        self.ops: List[Optional[_BoundOp]] = [None] * n
        self._det = self.stateless and self.checks.determinism_every > 0
        for func, (attr, spec) in sorted(cls._ops.items()):
            self.ops[func] = self._bind_op(attr, spec)
        if self.checks.trace_alloc:
            import tracemalloc

            if not tracemalloc.is_tracing():
                tracemalloc.start(8)
            self._trace = tracemalloc.take_snapshot()

    # ------------------------------------------------------------ binding
    def _resolve_dim(self, d: Any, where: str) -> int:
        if isinstance(d, int):
            return d
        if d == "sg":
            if self.kind != "gpu":
                raise ComponentError(f"{where}: the dimension 'sg' (the sub-group size) is for GPU ports")
            return self.sg_size
        v = getattr(self.comp, d, None)
        try:
            v = operator.index(v)  # type: ignore[arg-type]
        except TypeError:
            raise ComponentError(
                f"{where}: shape dimension {d!r} must name an int attribute of the component (got {v!r})"
            ) from None
        if v < 1:
            raise ComponentError(f"{where}: shape dimension {d!r} = {v} must be >= 1")
        return v

    def _bind_op(self, attr: str, spec: OpSpec) -> _BoundOp:
        np = self.np
        op = _BoundOp()
        op.func, op.name, op.queue = spec.func, spec.name, spec.queue
        op.method = getattr(self.comp, attr)
        where = f"component {self.name!r} op {op.name!r}"
        for pname, p in spec.ports:
            pw = f"{where} port {pname!r}"
            dtv = p.dtype
            if isinstance(dtv, str) and dtv.isidentifier() and hasattr(self.comp, dtv):
                dtv = getattr(self.comp, dtv)  # a dtype named by an attribute of the component
            try:
                dt = np.dtype(dtv)
            except TypeError as e:
                raise ComponentError(f"{pw}: bad dtype {p.dtype!r}: {e}") from None
            if dt.hasobject or dt.itemsize == 0 or dt.fields is not None or dt.subdtype is not None:
                raise ComponentError(f"{pw}: dtype {dt} is not a plain numeric type")
            if dt.byteorder == ">" or (dt.byteorder == "=" and sys.byteorder != "little"):
                raise ComponentError(f"{pw}: dtype {dt} must be little-endian (guest memory is)")
            shape = tuple(self._resolve_dim(d, pw) for d in p.shape)
            nbytes = int(np.prod(shape, dtype=np.int64)) * dt.itemsize
            if nbytes > MAX_PORT_BYTES:
                raise ComponentError(f"{pw}: {nbytes} bytes is more than a port may hold ({MAX_PORT_BYTES})")
            bp = _BoundPort(pname, p, dt, shape, nbytes)
            bp.base, bp.view = self._buffer(bp, 1)
            op.ports.append(bp)
            if p.io != "in":
                op.outs.append(bp)
        if len(op.outs) == 1:
            op.single_out = op.outs[0]
        op.views = tuple(bp.view for bp in op.ports)
        op.kw = {bp.name: bp.view for bp in op.ports}
        op.positional = self._signature(op, where)
        op.slow = self._det or self.checks.check_finite
        return op

    def _buffer(self, bp: _BoundPort, k: int) -> Tuple[Any, Any]:
        """A fresh scratch buffer for ``k`` operands of port ``bp``: the
        byte array the engine fills and the typed view the op sees."""
        np = self.np
        base = np.zeros(bp.nbytes * k, dtype=np.uint8)
        shape = bp.shape if k == 1 else (k,) + bp.shape
        return base, base.view(bp.dtype).reshape(shape)

    def _signature(self, op: _BoundOp, where: str) -> bool:
        """Whether the op method takes its ports positionally (in declared
        order after ``ctx``; faster), else by keyword."""
        try:
            params = list(inspect.signature(op.method).parameters.values())
        except (TypeError, ValueError):
            return False
        names = [p.name for p in params]
        ports = [bp.name for bp in op.ports]
        positional = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        if len(params) >= 1 + len(ports) and names[1 : 1 + len(ports)] == ports:
            if all(p.kind in positional for p in params[: 1 + len(ports)]):
                return True
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
        missing = [n for n in ports if n not in names]
        if not params:
            raise ComponentError(f"{where}: the method must take (self, ctx, ...ports)")
        if missing and not has_var_kw:
            raise ComponentError(f"{where}: the method does not take port(s) {', '.join(map(repr, missing))}")
        return False

    def plan(self) -> List[Tuple[Any, ...]]:
        """The bind plan the engine keeps: per op ``(func, queue, ports)``,
        each port ``(at, rows, row_bytes, stride_kind, stride, io, base,
        view, name)`` (CPU) or ``(at, nbytes, io, base, view, name)`` (GPU)."""
        out: List[Tuple[Any, ...]] = []
        for op in self.ops:
            if op is None:
                continue
            ports: List[Tuple[Any, ...]] = []
            for bp in op.ports:
                io = _IO_CODE[bp.io]
                if self.kind == "cpu":
                    at = CPU_SOURCES.index(bp.at)
                    row_bytes = bp.shape[-1] * bp.dtype.itemsize
                    rows = bp.nbytes // row_bytes
                    s = bp.port.stride
                    kind, val = (0, 0) if s is None else (1, s) if isinstance(s, int) else (2, CPU_SOURCES.index(s))
                    ports.append((at, rows, row_bytes, kind, val, io, bp.base, bp.view, bp.name))
                else:
                    ports.append((GPU_SOURCES.index(bp.at), bp.nbytes, io, bp.base, bp.view, bp.name))
            out.append((op.func, op.queue, ports))
        return out

    def settings(self) -> Dict[str, Any]:
        """Engine-side settings: the thresholds it checks with its own
        timing, and whether a GPU op needs a full SG."""
        return {
            "name": self.name,
            "slow_ns": int(self.checks.slow_call_ms * 1e6),
            "p99_ns": int(self.checks.p99_ms * 1e6),
            "full_sg": bool(getattr(type(self.comp), "full_sg", False)),
        }

    def stacked(self, func: int, hart: int) -> List[Tuple[Any, Any]]:
        """The batch buffers of queued op ``func`` for hardware thread
        ``hart`` (made on its first queued call)."""
        op = self.ops[func]
        assert op is not None and op.queue
        bufs = op.stacked.get(hart)
        if bufs is None:
            bufs = [self._buffer(bp, op.queue) for bp in op.ports]
            op.stacked[hart] = bufs
        return bufs

    # -------------------------------------------------------------- calls
    def call(self, *f: int) -> Any:
        """One CPU operation: ``f = (func, rs1, rs2, pc, hart)``. Returns
        ``None`` (rd 0), the rd value, or ``(rd, latency, busy)`` with -1
        for a value the op did not set."""
        op = self.ops[f[0]]
        if op is None:
            raise ComponentError(self._no_op(f[0]))
        ctx = self.ctx
        ctx._f = f
        ctx.call_index = self.calls
        ctx._live = True
        self.calls += 1
        pre = self._pre_det(op) if self._det and self.calls % self.checks.determinism_every == 0 else None
        try:
            r = op.method(ctx, *op.views) if op.positional else op.method(ctx, **op.kw)
        except BaseException as e:
            ctx._live = False
            ctx._lat = ctx._busy = None
            raise self._failure(e, op, f) from e
        if pre is not None:
            r = self._post_det(op, pre, r)
        ctx._live = False
        if r is None:
            rd = 0
        elif type(r) is int and 0 <= r <= _U64:
            rd = r
        else:
            rd = self._result(op, r)
        if op.slow and self.checks.check_finite:
            self._finite(op)
        lat, busy = ctx._lat, ctx._busy
        if lat is None and busy is None:
            return rd
        ctx._lat = ctx._busy = None
        return (rd, -1 if lat is None else lat, -1 if busy is None else busy)

    def call_batch(self, func: int, k: int, hart: int) -> None:
        """Run ``k`` queued calls of op ``func`` of hardware thread ``hart``
        as one call on the first ``k`` rows of its batch buffers."""
        op = self.ops[func]
        assert op is not None
        bufs = op.stacked[hart]
        views = [v[:k] for _, v in bufs]
        ctx = self.ctx
        ctx._f = (func, 0, 0, 0, hart)
        ctx.call_index = self.calls
        ctx._live = True
        self.calls += 1
        self.batches += 1
        self.queued_calls += k
        self._in_batch = True
        try:
            if op.positional:
                r = op.method(ctx, *views)
            else:
                r = op.method(ctx, **{bp.name: v for bp, v in zip(op.ports, views)})
        except BaseException as e:
            raise self._failure(e, op, ctx._f) from e
        finally:
            ctx._live = False
            self._in_batch = False
            ctx._lat = ctx._busy = None
        del views
        if r is not None:
            if isinstance(r, dict):
                self._outputs(op, r, batch=k, bufs=bufs)
            else:
                raise ComponentError(
                    f"component {self.name!r} queued op {op.name!r} returned {type(r).__name__}; "
                    "a queued op returns None (outputs are written in place or returned as a dict)"
                )
        if self.checks.check_finite:
            for bp, (_, v) in zip(op.ports, bufs):
                if bp.io != "in" and bp.float and not self.np.isfinite(v[:k]).all():
                    self._warn("finite:" + bp.name, f"op {op.name!r} wrote non-finite values to port {bp.name!r}")

    def gcall(self, *f: int) -> Any:
        """One GPU SG instruction: ``f = (func, cu, sg, wg_x, wg_y, wg_z,
        active, pc, sg_size)``. Returns ``None`` or ``(latency, busy)``
        with -1 for a value the op did not set."""
        op = self.ops[f[0]]
        if op is None:
            raise ComponentError(self._no_op(f[0]))
        ctx = self.ctx
        ctx._f = f
        ctx.call_index = self.calls
        ctx._live = True
        self.calls += 1
        pre = self._pre_det(op) if self._det and self.calls % self.checks.determinism_every == 0 else None
        try:
            r = op.method(ctx, *op.views) if op.positional else op.method(ctx, **op.kw)
        except BaseException as e:
            ctx._live = False
            ctx._lat = ctx._busy = None
            raise self._failure(e, op, f) from e
        if pre is not None:
            r = self._post_det(op, pre, r)
        ctx._live = False
        if r is not None:
            self._result(op, r, gpu=True)
        if op.slow and self.checks.check_finite:
            self._finite(op)
        lat, busy = ctx._lat, ctx._busy
        if lat is None and busy is None:
            return None
        ctx._lat = ctx._busy = None
        return (-1 if lat is None else lat, -1 if busy is None else busy)

    # ----------------------------------------------------------- results
    def timing_value(self, what: str, v: Any, func: int) -> Optional[int]:
        """Check a value assigned to ``ctx.latency`` / ``ctx.busy``."""
        if self._in_batch:
            raise ComponentError(
                f"component {self.name!r}: ctx.{what} is not available for queued ops (their timing is static)"
            )
        if v is None:
            return None
        try:
            n = operator.index(v)
        except TypeError:
            raise ComponentError(
                f"component {self.name!r} op {func}: ctx.{what} must be an int, got {type(v).__name__}"
            ) from None
        lo = 1 if what == "latency" else 0
        if not lo <= n <= 1 << 30:
            raise ComponentError(f"component {self.name!r} op {func}: ctx.{what} = {n} is out of range")
        return n

    def _result(self, op: _BoundOp, r: Any, gpu: bool = False) -> int:
        """The rd value of a return value that is not a plain int in
        range, after copying returned output arrays."""
        np = self.np
        if isinstance(r, dict):
            self._outputs(op, r)
            return 0
        is_array = hasattr(r, "shape") and hasattr(r, "dtype") or hasattr(r, "__array__")
        if is_array and getattr(r, "shape", None) != () and op.single_out is not None:
            self._outputs(op, {op.single_out.name: r})
            return 0
        if gpu:
            raise ComponentError(
                f"component {self.name!r} op {op.name!r} returned {type(r).__name__}; a GPU op returns None "
                "(write the output ports in place or return a dict of them)"
            )
        if isinstance(r, (bool, np.bool_)):
            return int(r)
        if isinstance(r, (float, complex, np.floating, np.complexfloating)) or not hasattr(r, "__index__"):
            raise ComponentError(
                f"component {self.name!r} op {op.name!r} returned {type(r).__name__}; return None, an int "
                "(the rd value) or a dict of output arrays"
            )
        v = operator.index(r)
        if not -(1 << 63) <= v <= _U64:
            raise ComponentError(f"component {self.name!r} op {op.name!r} returned {v}, which does not fit in 64 bits")
        return v & _U64

    def _outputs(self, op: _BoundOp, r: Dict[str, Any], batch: int = 0, bufs: Any = None) -> None:
        np = self.np
        outs = {bp.name: (i, bp) for i, bp in enumerate(op.ports) if bp.io != "in"}
        for name, val in r.items():
            if name not in outs:
                raise ComponentError(
                    f"component {self.name!r} op {op.name!r} returned {name!r}, which is not an output port "
                    f"(outputs: {', '.join(outs) or 'none'})"
                )
            i, bp = outs[name]
            dst = bp.view if not batch else bufs[i][1][:batch]
            dev = getattr(val, "device", None)
            if dev is not None and getattr(dev, "type", "cpu") != "cpu":
                raise ComponentError(
                    f"component {self.name!r} op {op.name!r} returned a tensor on device {dev}; "
                    "Python components compute on the CPU (move it with .cpu())"
                )
            if hasattr(val, "detach") and hasattr(val, "numpy"):
                val = val.detach().numpy()
            a = np.asarray(val)
            if a.shape != dst.shape:
                raise ComponentError(
                    f"component {self.name!r} op {op.name!r} returned shape {a.shape} for port {name!r}, "
                    f"expected {dst.shape}"
                )
            try:
                np.copyto(dst, a, casting="same_kind")
            except TypeError:
                raise ComponentError(
                    f"component {self.name!r} op {op.name!r} returned dtype {a.dtype} for port {name!r}, "
                    f"which does not convert safely to {dst.dtype}"
                ) from None

    def _finite(self, op: _BoundOp) -> None:
        for bp in op.outs:
            if bp.float and not self.np.isfinite(bp.view).all():
                self._warn("finite:" + bp.name, f"op {op.name!r} wrote non-finite values (NaN/Inf) to port {bp.name!r}")

    def _pre_det(self, op: _BoundOp) -> List[Any]:
        return [v.copy() for v in op.views]

    def _post_det(self, op: _BoundOp, pre: List[Any], r: Any) -> Any:
        """Run the call again on copies of its inputs and compare."""
        np = self.np
        self.det_checks += 1
        ctx = self.ctx
        saved = (ctx._lat, ctx._busy)
        first = [bp.view.copy() for bp in op.outs]
        r1 = r
        if isinstance(r, dict) or (hasattr(r, "shape") and op.single_out is not None and getattr(r, "shape", ()) != ()):
            self._result(op, r, gpu=self.kind == "gpu")
            first = [bp.view.copy() for bp in op.outs]
            r1 = None
        tmp = [p.copy() for p in pre]
        try:
            if op.positional:
                r2 = op.method(ctx, *tmp)
            else:
                r2 = op.method(ctx, **{bp.name: t for bp, t in zip(op.ports, tmp)})
        finally:
            ctx._lat, ctx._busy = saved
        if isinstance(r2, dict):
            for k, v in r2.items():
                for i, bp in enumerate(op.ports):
                    if bp.name == k and bp.io != "in":
                        tmp[i][...] = np.asarray(v)
            r2 = None
        second = [tmp[i] for i, bp in enumerate(op.ports) if bp.io != "in"]
        same = all(a.tobytes() == b.tobytes() for a, b in zip(first, second))
        if same and r1 is not None and r2 is not None and not hasattr(r1, "shape"):
            same = r1 == r2
        if not same:
            self.det_mismatches += 1
            self._warn(
                "determinism",
                f"op {op.name!r} gave different outputs for the same inputs (call {ctx.call_index}); "
                "results are not reproducible (seed random generators, avoid clocks and global state)",
            )
        return r1

    def _no_op(self, func: int) -> str:
        have = [f"{op.func} ({op.name})" for op in self.ops if op is not None]
        return f"component {self.name!r} has no op {func} (ops: {', '.join(have) or 'none'})"

    def _failure(self, e: BaseException, op: _BoundOp, f: Sequence[int]) -> BaseException:
        """A :class:`ComponentError` describing the failed call (the
        original exception is kept for ``Simulator.run`` to chain)."""
        self.provider.last_error = e
        if isinstance(e, ComponentError) and getattr(e, "_simpipe_call", False):
            return e
        if not isinstance(e, Exception):  # KeyboardInterrupt, SystemExit
            return e
        import traceback

        tb = traceback.extract_tb(e.__traceback__)[1:][-_TRACEBACK_FRAMES:]
        frames = "".join(traceback.format_list(tb)).rstrip()
        if self.kind == "cpu":
            where = f"core {self.index}, hart {f[4]}, pc {f[3]:#x}"
        else:
            where = f"CU {f[1]}, WG ({f[3]},{f[4]},{f[5]}) SG {f[2]}, pc {f[7]}"
        shapes = ", ".join(f"{bp.name}{list(bp.shape)} {bp.dtype}" for bp in op.ports) or "no ports"
        msg = (
            f"Python component {self.name!r} op {op.name!r} (func {op.func}) failed at {where}: "
            f"{type(e).__name__}: {e}\n  ports: {shapes}"
        )
        if frames:
            msg += "\n  traceback (most recent call last):\n" + frames
        err = ComponentError(msg)
        err._simpipe_call = True  # type: ignore[attr-defined]
        self.provider.last_error = e
        return err

    # ------------------------------------------------------------ checks
    def _warn(self, key: str, msg: str, category: type = PythonComponentWarning) -> None:
        if key in self._warned:
            return
        self._warned.add(key)
        text = f"component {self.name!r}: {msg}"
        self.warnings.append(text)
        try:
            warnings.warn(text, category, stacklevel=3)
        except Exception as e:  # a filter turned the warning into an error
            self.provider.last_error = e
            raise

    def escaped(self, func: int, port: int, hart: int) -> Tuple[Any, Any]:
        """The op kept a reference to a scratch buffer (seen by the engine):
        warn once and give the engine a fresh buffer (copy-on-escape)."""
        op = self.ops[func]
        assert op is not None
        bp = op.ports[port]
        self.escapes += 1
        self._warn(
            "escape",
            f"op {op.name!r} kept a reference to port {bp.name!r} after the call; results that rely on it "
            "are stale (a fresh buffer is used from now on; copy arrays you keep: a.copy())",
        )
        if hart >= 0:
            bufs = op.stacked[hart]
            bufs[port] = self._buffer(bp, op.queue)
            return bufs[port]
        bp.base, bp.view = self._buffer(bp, 1)
        op.views = tuple(p.view for p in op.ports)
        op.kw = {p.name: p.view for p in op.ports}
        return bp.base, bp.view

    def slow(self, ns: int) -> None:
        """One call took ``ns`` (over ``slow_call_ms``)."""
        self._warn(
            "slow",
            f"one call took {ns / 1e6:.1f} ms (threshold {self.checks.slow_call_ms} ms); "
            "the simulation waits for every call",
            PythonComponentPerformanceWarning,
        )

    def p99(self, p99_ns: int, share: float) -> None:
        """The 99th-percentile call time is over ``p99_ms``."""
        self._warn(
            "p99",
            f"p99 {p99_ns / 1e6:.2f} ms per call, {100 * share:.0f}% of host time "
            "(batch calls with @hw.op(..., queue=N), or vectorize the body)",
            PythonComponentPerformanceWarning,
        )

    def sample_memory(self) -> None:
        """Sample the peak resident memory (the engine calls this every
        4096 calls, at most once per second)."""
        rss = peak_rss()
        if not rss or not self._rss0:
            return
        growth = rss - self._rss0
        self.rss_growth = max(self.rss_growth, growth)
        self._rss.append(rss)
        if (
            growth > self.checks.memory_growth_mb * (1 << 20)
            and len(self._rss) == self._rss.maxlen
            and all(a < b for a, b in zip(self._rss, list(self._rss)[1:]))
        ):
            self._warn(
                "memory",
                f"process memory grew by {growth >> 20} MiB since the component was bound and keeps growing "
                "(does it keep arrays across calls?)",
            )

    def summary(self, engine: Dict[str, Any]) -> Dict[str, Any]:
        """``stats["python_components"][name]``: the engine's timing figures
        plus the checks' counts and the warnings."""
        out = dict(engine)
        out.update(
            {
                "kind": self.kind,
                "class": f"{type(self.comp).__module__}.{type(self.comp).__qualname__}",
                "escapes": self.escapes,
                "determinism_checks": self.det_checks,
                "determinism_mismatches": self.det_mismatches,
                "rss_growth_bytes": int(self.rss_growth),
                "warnings": list(self.warnings),
            }
        )
        if self.queued_calls:
            out["queued_calls"] = self.queued_calls
            out["batches"] = self.batches
        if self._trace is not None:
            import tracemalloc

            if tracemalloc.is_tracing():
                snap = tracemalloc.take_snapshot()
                top = snap.compare_to(self._trace, "lineno")[:5]
                out["top_allocations"] = [str(s) for s in top]
        return out

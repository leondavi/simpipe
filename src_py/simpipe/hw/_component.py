"""Component base classes, ports, the ``op`` decorator and call contexts.

Nothing here imports NumPy: a component class can be defined (with dtype
strings in its ports) before NumPy is installed. NumPy is imported when
the component is bound to a simulation (see ``_runtime``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, ClassVar, Dict, Mapping, Optional, Tuple, TypeVar, Union

from ._warnings import ComponentError

__all__ = [
    "Accelerator",
    "Checks",
    "Component",
    "Context",
    "GpuUnit",
    "Port",
    "SgContext",
    "op",
]

#: Address sources of a CPU port: the instruction's two source registers
#: and the eight argument registers set with ``cx.setarg``.
CPU_SOURCES: Tuple[str, ...] = ("rs1", "rs2") + tuple(f"arg{i}" for i in range(8))
#: Operands of a GPU port.
GPU_SOURCES: Tuple[str, ...] = ("dst", "src0", "src1", "src2")
_IO = ("in", "out", "inout")

#: Functions 124..127 of a CPU slot are reserved (``cx.setarg``, ``cx.fence``).
MAX_CPU_FUNC = 123
MAX_GPU_FUNC = 255
MAX_QUEUE = 64

Dim = Union[int, str]
F = TypeVar("F", bound=Callable[..., Any])


@dataclass(frozen=True)
class Port:
    """A typed operand of an op: a NumPy array the engine fills before the
    call (``io="in"`` or ``"inout"``) and copies back after it (``"out"`` or
    ``"inout"``).

    ``shape`` is a tuple of ints, or of attribute names of the component
    resolved when it is bound (``("m", "k")``); for a GPU port ``"sg"`` is
    the sub-group size. ``dtype`` is a NumPy dtype or its name
    (``"int8"``, ``"float16"``), so a class can be defined without NumPy;
    like a dimension, it may also name an attribute of the component
    (``"acc_dtype"``) for a dtype chosen by the constructor's params.

    ``at`` is where the operand lives:

    * CPU (:class:`Accelerator`): ``"rs1"``, ``"rs2"`` or ``"arg0"`` ..
      ``"arg7"``, the register that holds its guest address. Rows (the last
      dimension) are contiguous; ``stride`` is the distance between rows in
      bytes, as an int or the name of a register that holds it (``None``
      or 0: dense, as for the built-in units).
    * GPU (:class:`GpuUnit`): ``"dst"`` (the destination registers) or
      ``"src0"`` .. ``"src2"``. The bytes are the operand's fragment image:
      lane-major 32-bit words (word ``w`` is in lane ``w // R``, register
      ``w % R``), so a row-major tile is a reshaped view and
      ``Port(("sg", R), "uint32")`` gives the raw ``(lanes, registers)``
      array.
    """

    shape: Tuple[Dim, ...]
    dtype: Any
    at: str
    stride: Union[int, str, None] = None
    io: str = "in"

    def __post_init__(self) -> None:
        shape = self.shape
        if isinstance(shape, (int, str)):
            shape = (shape,)
        shape = tuple(shape)
        object.__setattr__(self, "shape", shape)
        if not shape or any(not isinstance(d, (int, str)) or isinstance(d, bool) for d in shape):
            raise ValueError(f"Port shape must be a non-empty tuple of ints or attribute names, got {shape!r}")
        if any(isinstance(d, int) and d < 1 for d in shape):
            raise ValueError(f"Port shape dimensions must be >= 1, got {shape!r}")
        if self.at not in CPU_SOURCES + GPU_SOURCES:
            raise ValueError(f"Port at={self.at!r}: expected one of {', '.join(CPU_SOURCES + GPU_SOURCES)}")
        if self.io not in _IO:
            raise ValueError(f"Port io={self.io!r}: expected 'in', 'out' or 'inout'")
        stride = self.stride
        if stride is not None:
            if isinstance(stride, bool) or not isinstance(stride, (int, str)):
                raise ValueError(f"Port stride must be None, an int or a register name, got {stride!r}")
            if isinstance(stride, int) and stride < 0:
                raise ValueError(f"Port stride must be >= 0, got {stride}")
            if isinstance(stride, str) and stride not in CPU_SOURCES:
                raise ValueError(f"Port stride={stride!r}: expected an int or one of {', '.join(CPU_SOURCES)}")

    def __hash__(self) -> int:
        return hash((self.shape, str(self.dtype), self.at, self.stride, self.io))


@dataclass(frozen=True)
class OpSpec:
    """What ``@hw.op`` records on a method."""

    func: int
    ports: Tuple[Tuple[str, Port], ...]
    queue: int
    name: str


def op(func: int, ports: Optional[Mapping[str, Port]] = None, *, queue: int = 0) -> Callable[[F], F]:
    """Mark a method as operation ``func`` of a component.

    The method is called as ``method(self, ctx, **ports)`` with one NumPy
    array per declared :class:`Port` (writable views of persistent scratch
    buffers: write outputs in place, or return a dict of arrays, one per
    output port). A CPU op returns ``None`` (``rd = 0``) or an integer, the
    value of the destination register; a GPU op returns ``None``.

    CPU functions are 0..123 (``cx.<slot>.<func>``), GPU functions 0..255
    (``xop.<unit>.<func>``). ``queue=N`` (CPU only, 1..64) makes the op
    asynchronous: the engine collects up to ``N`` calls of one hardware
    thread and runs them as one call whose arrays have a leading batch
    dimension; the guest reads the results after ``cx.fence.<slot>``.
    """
    if isinstance(func, bool) or not isinstance(func, int) or not 0 <= func <= MAX_GPU_FUNC:
        raise ValueError(f"@hw.op: func must be an int in 0..{MAX_GPU_FUNC}, got {func!r}")
    if isinstance(queue, bool) or not isinstance(queue, int) or not 0 <= queue <= MAX_QUEUE:
        raise ValueError(f"@hw.op: queue must be an int in 0..{MAX_QUEUE}, got {queue!r}")
    items: Tuple[Tuple[str, Port], ...] = ()
    if ports:
        for k, p in ports.items():
            if not isinstance(p, Port):
                raise TypeError(f"@hw.op: port {k!r} must be an hw.Port, got {type(p).__name__}")
            if not str(k).isidentifier():
                raise ValueError(f"@hw.op: port name {k!r} is not a Python identifier")
        items = tuple((str(k), p) for k, p in ports.items())

    def deco(method: F) -> F:
        if not callable(method):
            raise TypeError("@hw.op decorates a method")
        method.__simpipe_op__ = OpSpec(func, items, queue, method.__name__)  # type: ignore[attr-defined]
        return method

    return deco


@dataclass(frozen=True)
class Checks:
    """Stability checks of a component (class attribute ``checks``).

    Always on: exceptions, return types, dtypes and shapes, references kept
    after a call, slow calls (one call over ``slow_call_ms``, or a 99th
    percentile over ``p99_ms`` after 1000 calls) and memory growth (peak
    resident memory up more than ``memory_growth_mb`` since binding and
    still rising). Opt-in: ``check_finite`` (NaN/Inf in float outputs),
    ``determinism_every=N`` (stateless components: every Nth call is run a
    second time on copies of its inputs and the outputs compared) and
    ``trace_alloc`` (``tracemalloc``; the top allocation sites go into the
    summary; slows calls down).
    """

    determinism_every: int = 0
    check_finite: bool = False
    slow_call_ms: float = 50.0
    p99_ms: float = 1.0
    memory_growth_mb: float = 256
    trace_alloc: bool = False

    def __post_init__(self) -> None:
        if self.determinism_every < 0:
            raise ValueError("Checks.determinism_every must be >= 0")
        if self.slow_call_ms <= 0 or self.p99_ms <= 0 or self.memory_growth_mb <= 0:
            raise ValueError("Checks.slow_call_ms, p99_ms and memory_growth_mb must be > 0")


def _snake(name: str) -> str:
    s = re.sub(r"(?<=[a-z0-9])([A-Z])", r"_\1", name)
    s = re.sub(r"(?<=[A-Z])([A-Z][a-z])", r"_\1", s)
    return s.lower()


class Component:
    """Base of every Python hardware component (use :class:`Accelerator`
    for a CPU unit and :class:`GpuUnit` for a GPU unit).

    Class attributes: ``name`` (default: the class name in snake case),
    ``stateless`` (outputs depend only on the inputs; enables the opt-in
    determinism re-run), ``requires`` (packages it imports; a missing one
    raises :class:`ComponentError` naming it) and ``checks``
    (:class:`Checks`). The constructor receives the unit's ``params`` as
    keyword arguments.
    """

    name: ClassVar[str] = "component"
    stateless: ClassVar[bool] = False
    requires: ClassVar[Tuple[str, ...]] = ("numpy",)
    checks: ClassVar[Checks] = Checks()
    #: "cpu" or "gpu" (set by the two subclasses).
    _kind: ClassVar[str] = ""
    _ops: ClassVar[Dict[int, Tuple[str, OpSpec]]] = {}

    def __init_subclass__(cls, **kw: Any) -> None:
        super().__init_subclass__(**kw)
        if "name" not in cls.__dict__:
            cls.name = _snake(cls.__name__)
        ops: Dict[int, Tuple[str, OpSpec]] = {}
        for klass in reversed(cls.__mro__):
            for attr, v in vars(klass).items():
                spec = getattr(v, "__simpipe_op__", None)
                if isinstance(spec, OpSpec):
                    # A subclass may override an op under the same name.
                    for f in [f for f, (a, _) in ops.items() if a == attr]:
                        del ops[f]
                    if spec.func in ops and ops[spec.func][0] != attr:
                        raise ValueError(
                            f"{cls.__name__}: methods {ops[spec.func][0]!r} and {attr!r} are both op {spec.func}"
                        )
                    ops[spec.func] = (attr, spec)
        cls._ops = ops
        if cls._kind:
            for f, (attr, spec) in ops.items():
                _check_spec(cls, attr, spec)

    def __repr__(self) -> str:
        return f"<{type(self).__name__} component {self.name!r}>"


def _check_spec(cls: type, attr: str, spec: OpSpec) -> None:
    where = f"{cls.__name__}.{attr}"
    kind = getattr(cls, "_kind", "")
    if kind == "cpu":
        if spec.func > MAX_CPU_FUNC:
            raise ValueError(f"{where}: CPU op functions are 0..{MAX_CPU_FUNC} (124..127 are reserved), got {spec.func}")
        for n, p in spec.ports:
            if p.at not in CPU_SOURCES:
                raise ValueError(f"{where}: port {n!r} at={p.at!r}; a CPU port is at rs1, rs2 or arg0..arg7")
            if spec.queue and p.io == "inout":
                raise ValueError(
                    f"{where}: a queued op cannot have inout ports ({n!r}): calls of one batch would read stale data"
                )
    else:
        if spec.queue:
            raise ValueError(f"{where}: queue= is for CPU ops (a GPU op runs once per SG instruction)")
        seen = set()
        for n, p in spec.ports:
            if p.at not in GPU_SOURCES:
                raise ValueError(f"{where}: port {n!r} at={p.at!r}; a GPU port is at dst or src0..src2")
            if p.stride is not None:
                raise ValueError(f"{where}: port {n!r}: a GPU port has no stride (operands are registers)")
            if p.at == "dst" and p.io == "in":
                raise ValueError(f"{where}: port {n!r} at dst must be io='out' or 'inout'")
            if p.at != "dst" and p.io != "in":
                raise ValueError(f"{where}: port {n!r} at {p.at} is a source: io must be 'in'")
            if p.at in seen:
                raise ValueError(f"{where}: two ports at {p.at}")
            seen.add(p.at)


class Accelerator(Component):
    """A CPU custom unit reached by the RISC-V custom-0 instructions
    ``cx.<slot>.<func> rd, rs1, rs2`` (or the ``SIMPIPE_CX`` system call).

    ``latency``, ``pipelined`` and ``interval`` are the defaults of the
    unit's static timing (``custom.units[i]``); once bound, the instance
    holds the unit's configured values. An op may set ``ctx.latency`` /
    ``ctx.busy`` per call.
    """

    _kind: ClassVar[str] = "cpu"
    latency: ClassVar[int] = 1
    pipelined: ClassVar[bool] = True
    interval: ClassVar[int] = 0


class GpuUnit(Component):
    """A GPU custom unit reached by ``xop.<name>[.<func>] D, A[, B[, C]]``,
    one instance per device (every CU calls the same object, one SG
    instruction at a time, in a deterministic order).

    ``latency`` (result latency) and ``busy`` (cycles the unit is occupied
    per SG instruction) are the defaults of ``custom_units[i].latency`` and
    ``interval``. With ``full_sg = True`` the op needs every lane of the SG
    active, as ``tmac`` does; otherwise (the default) ``ctx.active`` tells
    which lanes are, and the inactive lanes of the destination keep their
    registers whatever the op writes.
    """

    _kind: ClassVar[str] = "gpu"
    latency: ClassVar[int] = 8
    busy: ClassVar[int] = 1
    full_sg: ClassVar[bool] = False


class Context:
    """The call context of a CPU op (valid only during the call).

    Read: ``func``, ``rs1``, ``rs2``, ``args`` (the eight argument
    registers), ``core``, ``hart``, ``pc``, ``call_index``. Set
    ``latency`` (cycles until ``rd`` is ready) and ``busy`` (cycles the
    unit stays occupied) to override the static timing of this call (not
    for queued ops). ``read``, ``read_array`` and ``write`` access the
    calling hardware thread's memory directly (slower than ports).
    """

    __slots__ = ("_rt", "_f", "_lat", "_busy", "_live", "call_index")

    def __init__(self, rt: Any) -> None:
        self._rt = rt
        self._f: Tuple[int, ...] = (0, 0, 0, 0, 0)
        self._lat: Optional[int] = None
        self._busy: Optional[int] = None
        self._live = False
        self.call_index = 0

    def _check(self) -> None:
        if not self._live:
            raise ComponentError("the call context is only valid during the call that received it")

    @property
    def func(self) -> int:
        return self._f[0]

    @property
    def rs1(self) -> int:
        return self._f[1]

    @property
    def rs2(self) -> int:
        return self._f[2]

    @property
    def pc(self) -> int:
        return self._f[3]

    @property
    def hart(self) -> int:
        return self._f[4]

    @property
    def core(self) -> int:
        return int(self._rt.index)

    @property
    def args(self) -> Tuple[int, ...]:
        return tuple(int(x) for x in self._rt.args_scratch.tolist())

    @property
    def latency(self) -> Optional[int]:
        return self._lat

    @latency.setter
    def latency(self, v: Optional[int]) -> None:
        if type(v) is int and 0 < v <= 1 << 30 and self._live and not self._rt._in_batch:
            self._lat = v  # the common case, checked inline
            return
        self._check()
        self._lat = self._rt.timing_value("latency", v, self._f[0])

    @property
    def busy(self) -> Optional[int]:
        return self._busy

    @busy.setter
    def busy(self, v: Optional[int]) -> None:
        self._check()
        self._busy = self._rt.timing_value("busy", v, self._f[0])

    def read(self, addr: int, n: int) -> bytes:
        """``n`` bytes of guest memory at ``addr``."""
        self._check()
        return bytes(self._rt.mem.read(int(addr), int(n)))

    def read_array(self, addr: int, shape: Union[int, Tuple[int, ...]], dtype: Any) -> Any:
        """A NumPy array of ``shape`` and ``dtype`` read from guest memory
        at ``addr`` (dense, row-major)."""
        import numpy as np

        dt = np.dtype(dtype)
        shp = (shape,) if isinstance(shape, int) else tuple(shape)
        n = int(np.prod(shp, dtype=np.int64)) * dt.itemsize
        return np.frombuffer(self.read(addr, n), dtype=dt).reshape(shp).copy()

    def write(self, addr: int, data: Any) -> None:
        """Write ``data`` (bytes or an array, written as its raw bytes) to
        guest memory at ``addr``."""
        self._check()
        raw = data.tobytes() if hasattr(data, "tobytes") else bytes(data)
        self._rt.mem.write(int(addr), raw)

    def __repr__(self) -> str:
        if not self._live:
            return "<Context (expired)>"
        return f"<Context func={self.func} rs1={self.rs1:#x} rs2={self.rs2:#x} hart={self.hart} pc={self.pc:#x}>"


class SgContext:
    """The call context of a GPU op (valid only during the call).

    Read: ``func``, ``cu``, ``sg`` (the SG's index in its WG), ``wg`` (the
    WG's id, 3 ints), ``sg_size``, ``pc`` and ``active`` (a bool array of
    ``sg_size`` lanes) or ``active_mask`` (an int). Set ``latency`` and
    ``busy`` to override the unit's timing for this instruction.
    """

    __slots__ = ("_rt", "_f", "_lat", "_busy", "_live", "call_index")

    def __init__(self, rt: Any) -> None:
        self._rt = rt
        self._f: Tuple[int, ...] = (0,) * 9
        self._lat: Optional[int] = None
        self._busy: Optional[int] = None
        self._live = False
        self.call_index = 0

    def _check(self) -> None:
        if not self._live:
            raise ComponentError("the call context is only valid during the call that received it")

    @property
    def func(self) -> int:
        return self._f[0]

    @property
    def cu(self) -> int:
        return self._f[1]

    @property
    def sg(self) -> int:
        return self._f[2]

    @property
    def wg(self) -> Tuple[int, int, int]:
        return (self._f[3], self._f[4], self._f[5])

    @property
    def active_mask(self) -> int:
        return self._f[6]

    @property
    def pc(self) -> int:
        return self._f[7]

    @property
    def sg_size(self) -> int:
        return self._f[8]

    @property
    def active(self) -> Any:
        import numpy as np

        m = self._f[6]
        return np.array([(m >> i) & 1 == 1 for i in range(self._f[8])], dtype=bool)

    @property
    def latency(self) -> Optional[int]:
        return self._lat

    @latency.setter
    def latency(self, v: Optional[int]) -> None:
        if type(v) is int and 0 < v <= 1 << 30 and self._live and not self._rt._in_batch:
            self._lat = v  # the common case, checked inline
            return
        self._check()
        self._lat = self._rt.timing_value("latency", v, self._f[0])

    @property
    def busy(self) -> Optional[int]:
        return self._busy

    @busy.setter
    def busy(self, v: Optional[int]) -> None:
        self._check()
        self._busy = self._rt.timing_value("busy", v, self._f[0])

    def __repr__(self) -> str:
        if not self._live:
            return "<SgContext (expired)>"
        return f"<SgContext func={self.func} cu={self.cu} wg={self.wg} sg={self.sg} active={self.active_mask:#x}>"

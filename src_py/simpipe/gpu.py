"""SIMT GPU simulation.

An open, contemporary-GPU-style SIMT GPU for research and teaching::

    from simpipe import gpu
    dev = gpu.Device("edu-small")
    x = dev.array([1.0, 2.0, 3.0, 4.0], "f32")
    y = dev.zeros(4, "f32")
    k = gpu.Kernel(open("examples/gpu/saxpy.simt").read())
    stats = dev.launch(k, grid=1, block=32, args=[x, y, 4, 2.0])
    print(y.read(), stats.cycles)

``grid`` counts Work-Groups (WGs) and ``block`` is the WG size in threads.
Threads run in Sub-Groups (SGs) of ``warp_size`` lanes on Compute Units (CUs).
NumPy arrays are accepted and returned when NumPy is installed; NumPy arrays
and other buffer-protocol objects (``array.array``, ``memoryview``) are
copied as a whole, without converting element by element.
"""

from __future__ import annotations

import array
import json
import numbers
import struct
import sys
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from . import _core
from .config import GpuConfig
from .sim import _hw_call, _hw_provider, _named
from .stats import GpuStats, Record

Dim = Union[int, Tuple[int, ...], List[int]]

_DTYPES = {"f32": "f", "u32": "I", "i32": "i"}
#: The little-endian NumPy type of each buffer type.
_NP_DTYPES = {"f32": "<f4", "u32": "<u4", "i32": "<i4"}
_LITTLE = sys.byteorder == "little"


def _dim3(d: Dim) -> Tuple[int, int, int]:
    if isinstance(d, int):
        return (d, 1, 1)
    t = tuple(int(x) for x in d)
    if not 1 <= len(t) <= 3:
        raise ValueError(f"a grid or WG size has 1 to 3 dimensions, got {len(t)}: {d!r}")
    return (t + (1, 1, 1))[:3]  # type: ignore[return-value]


def _numpy() -> Any:
    """The NumPy module, or None when it is not installed."""
    try:
        import numpy

        return numpy
    except ModuleNotFoundError:
        return None


def _is_buffer(values: Any) -> bool:
    """Whether ``values`` supports the buffer protocol (bytes, bytearray,
    ``array.array``, ``memoryview``, NumPy arrays)."""
    try:
        memoryview(values).release()
        return True
    except TypeError:
        return False


def _fast_bytes(values: Any, dtype: str) -> Optional[Tuple[bytes, int]]:
    """``values`` as the little-endian bytes of ``dtype`` and their count,
    copied as a whole (no element-by-element conversion) when ``values`` is
    a NumPy array or a buffer-protocol object; None for other values (and
    for conversions whose element-by-element result could differ, which
    then take the list path). Arrays of any shape are taken in C order;
    ``bytes`` and ``bytearray`` give one value per byte."""
    np = _numpy()
    if np is not None and (isinstance(values, np.ndarray) or _is_buffer(values)):
        a = values if isinstance(values, np.ndarray) else np.asarray(memoryview(values))
        a = a.reshape(-1)
        kind = a.dtype.kind
        if dtype == "f32":
            if kind == "f":
                with np.errstate(over="ignore"):
                    out = a.astype(_NP_DTYPES[dtype])
            elif kind in "biu":
                # Through float64, as float(v) then f32 does.
                out = a.astype(np.float64).astype(_NP_DTYPES[dtype])
            else:
                return None
        elif kind not in "biu":
            return None
        elif dtype == "u32":
            # Wraps modulo 2**32, as int(v) & 0xFFFFFFFF does.
            out = a.astype(_NP_DTYPES[dtype])
        else:
            if a.size and (a.dtype.itemsize > 4 or kind == "u") and not (-(2**31) <= int(a.min()) and int(a.max()) < 2**31):
                return None  # out of range: the list path raises
            out = a.astype(_NP_DTYPES[dtype])
        return out.tobytes(), int(out.size)
    if np is None and _is_buffer(values) and _LITTLE:
        mv = memoryview(values)
        if mv.c_contiguous and mv.format in (_DTYPES[dtype], "@" + _DTYPES[dtype]) and mv.itemsize == 4:
            return mv.tobytes(), mv.nbytes // 4
    return None


def _decode(raw: bytes, dtype: str, numpy: Optional[bool]) -> Any:
    """Little-endian ``dtype`` values: a NumPy array (a writable copy) when
    NumPy is installed and ``numpy`` is not False, else a list."""
    if numpy is not False:
        np = _numpy()
        if np is not None:
            native = {"f32": np.float32, "u32": np.uint32, "i32": np.int32}[dtype]
            return np.frombuffer(raw, dtype=_NP_DTYPES[dtype]).astype(native)
        if numpy:
            raise ModuleNotFoundError("No module named 'numpy'", name="numpy")
    vals = array.array(_DTYPES[dtype])
    vals.frombytes(raw)
    if not _LITTLE:
        vals.byteswap()
    return vals.tolist()


class Kernel:
    """A GPU kernel.

    Kernels can be written in three ways:

    * SIMT assembly: ``Kernel(source)`` or ``Kernel.from_file("k.simt")``
      (see ``examples/gpu/README.md`` for the ISA);
    * OpenCL C: ``Kernel.from_opencl(source)`` or ``Kernel.from_file("k.cl")``.
      The kernel is compiled to SPIR-V with an open-source clang and
      translated to SIMT. ``simpipe opencl enable`` sets the compiler up (the
      ziglang package, in a private environment); ``pip install ziglang`` in
      this environment, or ``SIMPIPE_CLANG``, work too. Without one, the
      error says why it is needed and how to get it;
    * SPIR-V: ``Kernel.from_spirv(data)`` or ``Kernel.from_file("k.spv")``.

    ``simt_source`` returns the SIMT assembly that actually runs, and
    ``disasm()`` the listing with automatically computed reconvergence points.
    """

    #: The bundled file and kernel name of a kernel read with
    #: :meth:`from_file` (for the launch plan hint).
    _file: Optional[Tuple[str, Optional[str]]] = None

    def __init__(self, source: str):
        """Assemble a kernel from SIMT assembly ``source``."""
        self._k = _core.Kernel(source)
        self.source = source

    @classmethod
    def _wrap(cls, core_kernel, source: str) -> "Kernel":
        k = cls.__new__(cls)
        k._k = core_kernel
        k.source = source
        return k

    def _hint(self) -> str:
        """The launch plan hint of a kernel read from a bundled file."""
        f = getattr(self, "_file", None)
        h = _core.plan_hint(f[0], f[1]) if f else None
        return f"; hint: {h}" if h else ""

    @classmethod
    def from_opencl(cls, source: str, name: Optional[str] = None) -> "Kernel":
        """Compile an OpenCL C kernel (``name`` selects one of several)."""
        return cls._wrap(_core.Kernel.from_opencl(source, name), source)

    @classmethod
    def from_spirv(cls, data: bytes, name: Optional[str] = None) -> "Kernel":
        """Translate a SPIR-V module produced from OpenCL C."""
        k = _core.Kernel.from_spirv(bytes(data), name)
        return cls._wrap(k, k.simt_source)

    @classmethod
    def from_file(cls, path: str, name: Optional[str] = None) -> "Kernel":
        """Load ``.simt`` (assembly), ``.cl`` (OpenCL C) or ``.spv`` (SPIR-V).
        A path that is not a file here names a bundled example
        (``"gpu/saxpy.simt"``, ``"opencl/saxpy.cl"``), as ``simpipe gpu`` does."""
        k = _core.Kernel.from_file(str(path), name)
        out = cls._wrap(k, k.simt_source)
        out._file = (str(path), name)
        return out

    @property
    def name(self) -> str:
        """The kernel's name (its ``.kernel`` directive)."""
        return self._k.name

    @property
    def regs_used(self) -> int:
        """Registers per thread; with the WG size it limits occupancy."""
        return self._k.regs_used

    @property
    def shared_bytes(self) -> int:
        """Local memory per WG in bytes (the kernel's ``.local`` size)."""
        return self._k.shared_bytes

    @property
    def param_kinds(self) -> List[str]:
        """The kind of every parameter, ``"buffer"`` (a ``__global`` pointer)
        or ``"scalar"``, when the kernel declares them: OpenCL and SPIR-V
        kernels always do, a SIMT kernel with ``.params buffer, scalar, ...``.
        Empty otherwise. :meth:`Device.launch` checks ``args`` against it."""
        return list(self._k.param_kinds)

    def bind(self, buffers: Sequence[Any], scalars: Sequence[Any] = ()) -> List[Any]:
        """Launch arguments from buffers and scalars given apart, as
        ``simpipe gpu --buffer ... --scalar ...`` and the app take them: by
        kind into the declared parameters (see :attr:`param_kinds`), each
        in order, whatever order the kernel declares them in; without
        declared kinds, the buffers first and the scalars after them::

            k = gpu.Kernel.from_file("examples/gpu/opencl/saxpy.cl")  # (int n, float a, x, y)
            dev.launch(k, grid=16, block=256, args=k.bind([x, y], [4096, 2.0]))
        """
        kinds = self.param_kinds
        if not kinds:
            return [*buffers, *scalars]
        nb = kinds.count("buffer")
        if (len(buffers), len(scalars)) != (nb, len(kinds) - nb):
            raise ValueError(
                f"kernel `{self.name}` takes {nb} buffer(s) and {len(kinds) - nb} scalar(s) "
                f"(parameters: {', '.join(kinds)}), but {len(buffers)} and {len(scalars)} were given"
                + self._hint()
            )
        b, s = iter(buffers), iter(scalars)
        return [next(b) if k == "buffer" else next(s) for k in kinds]

    @property
    def simt_source(self) -> str:
        """The SIMT assembly that runs on the simulated GPU."""
        return self._k.simt_source

    def disasm(self) -> str:
        """Listing with automatically computed reconvergence points."""
        return self._k.disasm()

    def __repr__(self) -> str:
        return repr(self._k)


def opencl_available() -> bool:
    """Whether an OpenCL C compiler (clang with SPIR-V support) was found.

    ``simpipe opencl enable`` (or the app's Settings > OpenCL support) sets
    one up; ``simpipe opencl status`` shows which one is used."""
    return bool(_core.opencl_available())


class Buffer:
    """A typed device buffer."""

    def __init__(self, device: "Device", addr: int, count: int, dtype: str):
        """A view of ``count`` values of ``dtype`` at device address ``addr``
        (use :meth:`Device.alloc` or :meth:`Device.array` to make one)."""
        if dtype not in _DTYPES:
            raise ValueError(f"dtype must be one of {sorted(_DTYPES)}")
        self.device, self.addr, self.count, self.dtype = device, addr, count, dtype

    @property
    def nbytes(self) -> int:
        """Size in bytes."""
        return 4 * self.count

    def write(self, values: Any) -> "Buffer":
        """Write ``values`` (at most ``count``) from the start of the buffer;
        returns the buffer.

        ``values`` is a sequence of numbers, a NumPy array (any shape, in C
        order) or another buffer-protocol object such as ``array.array``.
        Arrays and buffers are copied as a whole, which is much faster than
        a list for large buffers; ``bytes`` and ``bytearray`` give one
        value per byte. To write raw little-endian data, give a typed view:
        ``buf.write(memoryview(data).cast("f"))``."""
        fast = _fast_bytes(values, self.dtype)
        if fast is not None:
            data, n = fast
            if n > self.count:
                raise ValueError(f"{n} values do not fit in a buffer of {self.count}")
            self.device._gpu.write(self.addr, data)
            return self
        vals = list(values.tolist() if hasattr(values, "tolist") else values)
        if len(vals) > self.count:
            raise ValueError(f"{len(vals)} values do not fit in a buffer of {self.count}")
        g = self.device._gpu
        if self.dtype == "f32":
            g.write_f32(self.addr, [float(v) for v in vals])
        elif self.dtype == "u32":
            g.write_u32(self.addr, [int(v) & 0xFFFFFFFF for v in vals])
        else:
            g.write_i32(self.addr, [int(v) for v in vals])
        return self

    def read(self, n: Optional[int] = None, numpy: Optional[bool] = None) -> Any:
        """Read the first ``n`` values (default: all). Returns a NumPy array
        (a writable copy) when NumPy is installed (``numpy=True`` requires
        it; ``numpy=False``: always a list)."""
        n = self.count if n is None else int(n)
        if not 0 <= n <= self.count:
            raise ValueError(f"cannot read {n} values from a buffer of {self.count}")
        return _decode(self.device._gpu.read(self.addr, 4 * n), self.dtype, numpy)

    def __repr__(self) -> str:
        return f"Buffer({self.dtype}[{self.count}] @ {self.addr:#x})"


class Device:
    """A simulated GPU (global memory + timing model)."""

    def __init__(
        self,
        config: Union[GpuConfig, str, None] = None,
        python_components: Optional[bool] = None,
        components: Optional[Mapping[str, Any]] = None,
        **overrides: Any,
    ):
        """A device from a :class:`GpuConfig`, a ``simpipe.arch`` GPU
        architecture or a name (default ``edu-small``): a GPU preset or a
        GPU architecture of :mod:`simpipe.arch.library`; keyword
        overrides use ``__`` for dots (``Device("edu-small",
        l1__hit_latency=20)``).

        A configuration with Python custom units (``python:`` in
        ``custom_units``, reached by ``xop``) needs
        ``python_components=True`` (or :func:`simpipe.hw.enable`); they run
        on one host thread. ``components`` maps unit names to component
        classes defined in memory."""
        if isinstance(config, str):
            config = _named(config, gpu=True)
        if config is not None and not isinstance(config, (GpuConfig, str)) and hasattr(config, "to_config"):
            from .sim import _arch_components

            components = _arch_components(config, components)
            config = config.to_config()  # a simpipe.arch architecture
        if config is None:
            cfg = GpuConfig.preset("edu-small")
        elif isinstance(config, str):
            cfg = GpuConfig.preset(config)
        else:
            cfg = config.copy()
        cfg.update({k.replace("__", "."): v for k, v in overrides.items()})
        self.config = cfg
        tree = cfg.to_dict()
        self._hw = _hw_provider(tree, python_components, components, gpu=True)
        if self._hw is None:
            self._gpu = _core.Gpu(cfg.to_json(indent=None))
        else:
            if int(tree.get("host_threads", 0)) > 1:
                import warnings

                from .hw import PythonComponentPerformanceWarning

                warnings.warn(
                    f"host_threads = {tree['host_threads']} ignored: Python components run on one host thread",
                    PythonComponentPerformanceWarning,
                    stacklevel=2,
                )
            self._gpu = _hw_call(self._hw, _core.Gpu, cfg.to_json(indent=None), hw=self._hw)
        self.last_stats: Optional[GpuStats] = None

    def alloc(self, count: int, dtype: str = "f32") -> Buffer:
        """Allocate a buffer of ``count`` values of ``dtype`` (``f32``,
        ``u32`` or ``i32``)."""
        return Buffer(self, self._gpu.alloc(4 * int(count)), int(count), dtype)

    def zeros(self, count: int, dtype: str = "f32") -> Buffer:
        """Allocate a zero-filled buffer (fresh device memory is zero)."""
        return self.alloc(count, dtype)

    def array(self, values: Any, dtype: Optional[str] = None) -> Buffer:
        """Allocate a buffer initialized with ``values`` (a sequence, a NumPy
        array or a buffer-protocol object, see :meth:`Buffer.write`). The
        type defaults to the array's (floats: ``f32``, unsigned: ``u32``,
        signed: ``i32``), else ``f32`` if any value is a float, else ``i32``."""
        if dtype is None:
            kind = getattr(getattr(values, "dtype", None), "kind", None)
            dtype = {"f": "f32", "u": "u32", "i": "i32"}.get(kind or "", None)
        if dtype is None and not hasattr(values, "dtype") and _is_buffer(values):
            dtype = "f32" if memoryview(values).format.lstrip("@=<>!") in ("e", "f", "d") else "i32"
        if dtype is not None:
            if dtype not in _DTYPES:
                raise ValueError(f"dtype must be one of {sorted(_DTYPES)}")
            fast = _fast_bytes(values, dtype)
            if fast is not None:
                data, n = fast
                buf = self.alloc(n, dtype)
                self._gpu.write(buf.addr, data)
                return buf
        vals = values.tolist() if hasattr(values, "tolist") else list(values)
        if dtype is None:
            # Any float makes the buffer f32 (an int first must not truncate the rest).
            dtype = "f32" if not vals or any(isinstance(v, float) for v in vals) else "i32"
        return self.alloc(len(vals), dtype).write(vals)

    def free_all(self) -> None:
        """Free every buffer; their addresses may be reused."""
        self._gpu.free_all()

    def occupancy(self, kernel: Kernel, block: Dim) -> Tuple[int, str, float]:
        """``(WGs per CU, limiting_resource, occupancy_fraction)`` for WG size ``block``.

        ``limiting_resource`` is ``"SGs"`` (``"thread contexts"`` under
        ``exec_model = "mimd"``), ``"WGs"``, ``"registers"`` or ``"local memory"``.
        """
        return tuple(self._gpu.occupancy(kernel._k, _dim3(block)))  # type: ignore[return-value]

    def launch(
        self,
        kernel: Union[Kernel, str],
        grid: Dim,
        block: Dim,
        args: Sequence[Any] = (),
        cooperative: bool = False,
    ) -> GpuStats:
        """Launch ``kernel`` on ``grid`` WGs of ``block`` threads each.

        ``args`` may mix buffers, ints and floats. With ``cooperative=True``
        every WG of the grid is resident at once, so the kernel may
        synchronize the whole grid with ``grid.sync``; a grid larger than
        the device holds at once raises ``ValueError``. Ctrl-C raises
        ``KeyboardInterrupt`` within about 50 ms of host time and abandons
        the launch (device memory keeps what it wrote so far).
        """
        k = kernel if isinstance(kernel, Kernel) else Kernel(kernel)
        js = _hw_call(
            self._hw, self._gpu.launch, k._k, _dim3(grid), _dim3(block), _params(args, k), bool(cooperative)
        )
        self.last_stats = GpuStats.from_json(js)
        return self.last_stats

    def begin(self, kernel: Union[Kernel, str], grid: Dim, block: Dim, args: Sequence[Any] = ()) -> "LaunchRun":
        """Start a launch that advances step by step (see :class:`LaunchRun`),
        to watch its statistics or memory while it runs::

            run = dev.begin(k, grid=8, block=256, args=[x, y, n])
            while run.step(1000):
                print(run.cycle, run.stats().ipc)
            stats = run.finish()

        Running it to the end, in steps of any size, gives exactly the
        results of :meth:`launch`. Until the run is finished (or abandoned)
        the device belongs to it: other device calls raise ``RuntimeError``.
        """
        k = kernel if isinstance(kernel, Kernel) else Kernel(kernel)
        run = _hw_call(self._hw, self._gpu.begin_launch, k._k, _dim3(grid), _dim3(block), _params(args, k))
        return LaunchRun(self, run)

    @property
    def busy(self) -> bool:
        """Whether a stepped launch (:meth:`begin`) holds the device."""
        return bool(self._gpu.busy)

    def copy_cycles(self, nbytes: int) -> int:
        """Cycles a copy of ``nbytes`` takes on the idle host link
        (``host_link.latency + ceil(nbytes * clock_ghz / host_link.bandwidth_gbs)``)."""
        return int(self._gpu.copy_cycles(int(nbytes)))

    def run_plan(self, plan: "Plan") -> "PlanResult":
        """Run a :class:`Plan` of copies, launches and events on streams.
        Ctrl-C raises ``KeyboardInterrupt`` and abandons the plan (device
        memory keeps what it wrote so far)."""
        cmds, blobs, kernels = plan._encode()
        text, data = _hw_call(self._hw, self._gpu.run_plan, json.dumps(cmds), blobs, [k._k for k in kernels])
        res = PlanResult(json.loads(text), list(data), plan._downloads)
        if res.kernels:
            self.last_stats = res.kernels[-1]
        return res

    def run_plan_file(self, path: str) -> "PlanResult":
        """Run a TOML launch plan file (see ``simpipe gpu --plan``); Ctrl-C
        abandons it as for :meth:`run_plan`."""
        text, data, bufs = _hw_call(self._hw, self._gpu.run_plan_file, str(path))
        by_addr = {b["addr"]: b for b in json.loads(bufs)}
        res = json.loads(text)
        downloads: List[Tuple[str, int]] = []
        for c in res["commands"]:
            if c["kind"] == "download":
                b = by_addr.get(int(c["label"].split()[0], 16))
                downloads.append((b["type"], b["count"]) if b else ("u32", 0))
        return PlanResult(res, list(data), downloads)

    def __repr__(self) -> str:
        return f"Device(config={self.config.name or self.config.get('name', '?')!r})"


class LaunchRun:
    """A GPU launch in progress, started by :meth:`Device.begin`.

    Advance it with :meth:`step`; between steps read :attr:`cycle`,
    :meth:`stats` (statistics of the cycles so far) and buffers
    (:meth:`read`). :meth:`finish` runs to the end and returns the final
    :class:`GpuStats`; :meth:`abandon` stops where it is (memory keeps what
    was written so far). Used as a context manager, the run is abandoned on
    exit unless it was finished.
    """

    def __init__(self, device: Device, core_run: Any):
        """Wrap the engine's run (use :meth:`Device.begin` to make one)."""
        self.device = device
        self._run = core_run

    def step(self, cycles: int = 1000) -> bool:
        """Advance at most ``cycles`` cycles; ``True`` while unfinished.
        A kernel error (fault, deadlock, ``max_cycles``) raises here. Ctrl-C
        raises ``KeyboardInterrupt`` and leaves the launch where it stopped."""
        return _hw_call(self.device._hw, self._run.step, int(cycles))

    @property
    def cycle(self) -> int:
        """Cycles simulated so far."""
        return self._run.cycle

    @property
    def done(self) -> bool:
        """Whether the launch has ended (or is over)."""
        return self._run.done

    def stats(self) -> GpuStats:
        """Statistics of the cycles simulated so far (the final statistics'
        fields; timeline windows still open are left out)."""
        return GpuStats.from_json(self._run.stats())

    def cores(self, cu: Union[int, Sequence[int], None] = None) -> Dict[str, Any]:
        """The compute units at this point of the launch, as a dict.

        Every CU carries its counts, pipelines, L1 and totals; the WGs and
        SGs of the CUs selected by ``cu`` (an index or a list of them; all
        when ``None``) are included too. Taking it does not change the
        launch. After the launch ended (:meth:`step` returned ``False``) it
        gives the final state, until :meth:`finish` or :meth:`abandon`.

        Keys of the result: ``cycle``, ``done``, ``kernel``, ``exec_model``,
        the per-CU limits (``max_sgs_per_cu``, ``max_wgs_per_cu``,
        ``regs_per_cu``, ``local_mem_per_cu``, ...), ``wgs_total`` /
        ``wgs_dispatched`` / ``wgs_done``, ``instrs`` (``{pc: text}`` of
        the instructions referred to) and ``cus``. Each CU has ``id``,
        ``resident_wgs``, ``live_sgs``, ``occupancy``, ``regs_used``,
        ``local_mem_used``, ``states`` (SG counts by state and stall
        reason), ``issued_now``, ``pipes`` (``name``, ``units``,
        ``busy_now``, ``busy_cycles``), ``l1``, ``insts``,
        ``active_cycles``, ``wgs_done``, ``schedulers`` and ``wgs``. A
        scheduler has ``index``, ``resident``, ``now`` and ``total`` (issue
        slots by reason), ``last_issued`` and ``sgs``. A WG has ``id``,
        ``pos``, ``sgs``, ``live_sgs``, ``resident_cycles``, ``issued`` and
        ``barriers`` (``kind``, ``id``, ``arrived``, ``expected``, ``waiting``:
        named barriers, the WG collective and the grid barrier). An SG
        has ``slot``, ``scheduler``, ``wg``, ``index_in_wg``, ``state``
        (``ready``, ``issued``, ``stalled``, ``barrier`` or ``done``),
        ``stall`` (``scoreboard``, ``memory``, ``pipeline``, ``throttle``,
        ``barrier``, ``wg_collective``, ``grid``, ``collective`` or
        ``None``), ``wait`` (what a waiting SG waits at: ``kind`` -
        ``barrier``, ``collective`` or ``grid`` -, ``id``, ``arrived``,
        ``expected``), ``ready_in``, ``pc``,
        ``instr`` (the text at ``pc``), ``active_mask``, ``active_lanes``,
        ``live_mask``, ``barrier``, ``issued``, ``last_issue``,
        ``recent_pcs`` (oldest first), ``paths`` (divergence: the SIMT
        reconvergence stack or the ITS lane groups) and ``convergence``
        (ITS convergence barriers). Under MIMD every SG is one thread and
        every scheduler one core.
        """
        if cu is None:
            sel: Optional[List[int]] = None
        elif isinstance(cu, int):
            sel = [cu]
        else:
            sel = [int(c) for c in cu]
        snap: Dict[str, Any] = json.loads(self._run.cores(sel))
        texts = {i["pc"]: i["text"] for i in snap.get("instrs", [])}
        snap["instrs"] = texts
        for c in snap["cus"]:
            for sc in c["schedulers"]:
                for sg in sc["sgs"]:
                    sg["instr"] = texts.get(sg["pc"]) if sg["pc"] is not None else None
        return snap

    def read(self, buf: Buffer, n: Optional[int] = None, numpy: Optional[bool] = None) -> Any:
        """Read the first ``n`` values of ``buf`` as the launch has written
        them so far (like :meth:`Buffer.read`)."""
        n = buf.count if n is None else int(n)
        if not 0 <= n <= buf.count:
            raise ValueError(f"cannot read {n} values from a buffer of {buf.count}")
        return _decode(self._run.read(buf.addr, 4 * n), buf.dtype, numpy)

    def barrier_waits(self) -> List[Record]:
        """The Sub-Groups (SGs) that wait at a work-group barrier now, CU by
        CU. Each entry has ``cu``, ``sg_slot``, ``wg_slot``, ``sg_in_wg``,
        the barrier ``id`` and ``pc``, ``since`` (arrival cycle),
        ``release_at`` (``None`` while the barrier waits for arrivals, else
        the cycle the SG resumes after the fence drain and release latency),
        ``arrived`` and ``need``."""
        return [Record.wrap(w) for w in json.loads(self._run.barrier_waits())]

    def run_with(self, callback: Callable[["LaunchRun"], Optional[bool]], every: int = 1000) -> GpuStats:
        """Run to the end, calling ``callback(run)`` every ``every`` cycles;
        returning ``False`` from it abandons the launch (the statistics so
        far are returned). Otherwise returns :meth:`finish`'s statistics."""
        every = int(every)
        if every <= 0:
            raise ValueError("every must be a positive number of cycles")
        while self.step(every):
            if callback(self) is False:
                st = self.stats()
                self.abandon()
                return st
        return self.finish()

    def finish(self) -> GpuStats:
        """Run to the end and return the final statistics, exactly those of
        :meth:`Device.launch` (also stored as ``device.last_stats``). The
        device is free again afterwards. Ctrl-C raises ``KeyboardInterrupt``
        and leaves the launch where it stopped: call :meth:`finish` again to
        go on, or :meth:`abandon`."""
        st = GpuStats.from_json(_hw_call(self.device._hw, self._run.finish))
        self.device.last_stats = st
        return st

    def abandon(self) -> None:
        """Stop the launch here and free the device (no-op if it is over)."""
        self._run.abandon()

    def __enter__(self) -> "LaunchRun":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.abandon()

    def __repr__(self) -> str:
        return f"LaunchRun(cycle={self.cycle if not self.done else 'done'}, done={self.done})"


def _params(args: Sequence[Any], kernel: Optional[Kernel] = None) -> List[int]:
    """Kernel parameters as 32-bit words: buffers by address, integers and
    floats by value. When ``kernel`` declares its parameters' kinds, a
    buffer must go to a buffer parameter, a float to a scalar one, and every
    parameter must be given."""
    kinds = kernel.param_kinds if kernel is not None else []
    if kernel is not None and kinds:
        if len(args) != len(kinds):
            raise ValueError(
                f"kernel `{kernel.name}` takes {len(kinds)} argument(s) ({', '.join(kinds)}), got {len(args)}"
                + kernel._hint()
            )
        for i, (a, kind) in enumerate(zip(args, kinds)):
            if isinstance(a, Buffer) and kind == "scalar":
                raise TypeError(f"kernel argument {i} is a buffer, but parameter {i} is a scalar")
            if kind == "buffer" and not isinstance(a, (Buffer, numbers.Integral)):
                raise TypeError(f"kernel argument {i} ({a!r}) is not a buffer, but parameter {i} is a buffer")
    params: List[int] = []
    for i, a in enumerate(args):
        if isinstance(a, Buffer):
            params.append(a.addr & 0xFFFFFFFF)
        elif isinstance(a, numbers.Integral):  # int, bool, NumPy integers
            v = int(a)
            if not -(2**31) <= v < 2**32:
                raise ValueError(f"kernel argument {i} ({v}) does not fit in 32 bits")
            params.append(v & 0xFFFFFFFF)
        elif isinstance(a, numbers.Real):  # float, NumPy floats
            params.append(struct.unpack("<I", struct.pack("<f", float(a)))[0])
        else:
            raise TypeError(f"unsupported kernel argument {i}: {a!r}")
    return params


def _pack(values: Any, dtype: str) -> bytes:
    fast = _fast_bytes(values, dtype)
    if fast is not None:
        return fast[0]
    vals = values.tolist() if hasattr(values, "tolist") else list(values)
    if dtype == "f32":
        return struct.pack(f"<{len(vals)}f", *[float(v) for v in vals])
    if dtype == "u32":
        return struct.pack(f"<{len(vals)}I", *[int(v) & 0xFFFFFFFF for v in vals])
    return struct.pack(f"<{len(vals)}i", *[int(v) for v in vals])


class Plan:
    """Copies, kernel launches and events on streams, run on one clock::

        plan = gpu.Plan()
        plan.upload(x, host_values)            # stream 0
        plan.launch(k, grid=4, block=256, args=[x, y, n])
        plan.download(y)
        plan.upload(z, other_values, stream=1) # overlaps with stream 0
        res = dev.run_plan(plan)
        print(res.cycles, res.downloads[0][:4], res.commands)

    Commands of one stream run in order; different streams overlap.
    ``record(name, stream)`` marks a point of a stream and ``wait(name,
    stream)`` holds another stream until it. Copies go over the device's
    host link (``host_link`` in the GPU configuration).
    """

    def __init__(self) -> None:
        self._cmds: List[dict] = []
        self._blobs: List[bytes] = []
        self._kernels: List[Kernel] = []
        self._downloads: List[Tuple[str, int]] = []

    def upload(self, buf: Buffer, values: Any, stream: int = 0) -> int:
        """Copy host ``values`` to ``buf``. Returns the command index."""
        data = _pack(values, buf.dtype)
        if len(data) > buf.nbytes:
            raise ValueError(f"{len(data) // 4} values do not fit in a buffer of {buf.count}")
        self._blobs.append(data)
        return self._push({"op": "upload", "stream": stream, "addr": buf.addr, "blob": len(self._blobs) - 1})

    def download(self, buf: Buffer, stream: int = 0) -> int:
        """Copy ``buf`` back to the host; its values are in ``PlanResult.downloads``."""
        self._downloads.append((buf.dtype, buf.count))
        return self._push({"op": "download", "stream": stream, "addr": buf.addr, "len": buf.nbytes})

    def launch(
        self, kernel: Union[Kernel, str], grid: Dim, block: Dim, args: Sequence[Any] = (), stream: int = 0
    ) -> int:
        """Launch ``kernel`` (see :meth:`Device.launch`) on ``stream``."""
        k = kernel if isinstance(kernel, Kernel) else Kernel(kernel)
        self._kernels.append(k)
        return self._push(
            {
                "op": "launch",
                "stream": stream,
                "kernel": len(self._kernels) - 1,
                "grid": list(_dim3(grid)),
                "block": list(_dim3(block)),
                "params": _params(args, k),
            }
        )

    def record(self, event: str, stream: int = 0) -> int:
        """Record ``event`` at this point of ``stream``."""
        return self._push({"op": "record", "stream": stream, "event": event})

    def wait(self, event: str, stream: int = 0) -> int:
        """Hold ``stream`` until the most recent earlier record of ``event``."""
        return self._push({"op": "wait", "stream": stream, "event": event})

    def _push(self, c: dict) -> int:
        if not 0 <= int(c["stream"]) < 64:
            raise ValueError("stream must be in 0..63")
        self._cmds.append(c)
        return len(self._cmds) - 1

    def _encode(self) -> Tuple[List[dict], List[bytes], List[Kernel]]:
        return self._cmds, self._blobs, self._kernels

    def __len__(self) -> int:
        return len(self._cmds)


class PlanResult:
    """The outcome of :meth:`Device.run_plan`.

    ``cycles`` is the plan's total time, ``commands`` the timing of every
    command (stream, kind, label, submit, start, end, bytes), ``kernels``
    the statistics of every launch, ``downloads`` the values of every
    download (in plan order), ``events`` the cycle of every recorded event
    and ``link`` the host-link counters.
    """

    def __init__(self, res: dict, data: List[bytes], downloads: List[Tuple[str, int]]):
        self.raw = res
        self.cycles: int = res["cycles"]
        self.commands: List[dict] = res["commands"]
        self.kernels: List[GpuStats] = [GpuStats.from_json(json.dumps(k)) for k in res["kernels"]]
        self.events: dict = res["events"]
        self.link: dict = res["link"]
        self.downloads: List[List[Any]] = []
        for (dtype, _), d in zip(downloads, data):
            self.downloads.append(_decode(d, dtype, numpy=False))

    def elapsed(self, start: str, end: str) -> int:
        """Cycles between the records of two events."""
        return int(self.events[end] - self.events[start])

    def __repr__(self) -> str:
        return f"PlanResult(cycles={self.cycles}, commands={len(self.commands)}, kernels={len(self.kernels)})"

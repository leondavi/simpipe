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
NumPy arrays are accepted and returned when NumPy is installed.
"""

from __future__ import annotations

import numbers
import struct
from typing import Any, List, Optional, Sequence, Tuple, Union

from . import _core
from .config import GpuConfig
from .stats import GpuStats

Dim = Union[int, Tuple[int, ...], List[int]]

_DTYPES = {"f32": "f", "u32": "I", "i32": "i"}


def _dim3(d: Dim) -> Tuple[int, int, int]:
    if isinstance(d, int):
        return (d, 1, 1)
    t = tuple(int(x) for x in d)
    return (t + (1, 1, 1))[:3]  # type: ignore[return-value]


class Kernel:
    """A GPU kernel.

    Kernels can be written in three ways:

    * SIMT assembly: ``Kernel(source)`` or ``Kernel.from_file("k.simt")``
      (see ``examples/gpu/README.md`` for the ISA);
    * OpenCL C: ``Kernel.from_opencl(source)`` or ``Kernel.from_file("k.cl")``.
      The kernel is compiled to SPIR-V with an open-source clang
      (``pip install ziglang``, or set ``SIMPIPE_CLANG``) and translated to SIMT;
    * SPIR-V: ``Kernel.from_spirv(data)`` or ``Kernel.from_file("k.spv")``.

    ``simt_source`` returns the SIMT assembly that actually runs, and
    ``disasm()`` the listing with automatically computed reconvergence points.
    """

    def __init__(self, source: str):
        self._k = _core.Kernel(source)
        self.source = source

    @classmethod
    def _wrap(cls, core_kernel, source: str) -> "Kernel":
        k = cls.__new__(cls)
        k._k = core_kernel
        k.source = source
        return k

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
        """Load ``.simt`` (assembly), ``.cl`` (OpenCL C) or ``.spv`` (SPIR-V)."""
        k = _core.Kernel.from_file(str(path), name)
        return cls._wrap(k, k.simt_source)

    @property
    def name(self) -> str:
        return self._k.name

    @property
    def regs_used(self) -> int:
        return self._k.regs_used

    @property
    def shared_bytes(self) -> int:
        """Local memory per WG in bytes (the kernel's ``.shared`` size)."""
        return self._k.shared_bytes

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
    """Whether an OpenCL C compiler (clang with SPIR-V support) was found."""
    return bool(_core.opencl_available())


class Buffer:
    """A typed device buffer."""

    def __init__(self, device: "Device", addr: int, count: int, dtype: str):
        if dtype not in _DTYPES:
            raise ValueError(f"dtype must be one of {sorted(_DTYPES)}")
        self.device, self.addr, self.count, self.dtype = device, addr, count, dtype

    @property
    def nbytes(self) -> int:
        return 4 * self.count

    def write(self, values: Any) -> "Buffer":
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
        n = self.count if n is None else int(n)
        if not 0 <= n <= self.count:
            raise ValueError(f"cannot read {n} values from a buffer of {self.count}")
        g = self.device._gpu
        vals = {"f32": g.read_f32, "u32": g.read_u32, "i32": g.read_i32}[self.dtype](self.addr, n)
        if numpy is not False:
            try:
                import numpy as np

                return np.array(vals, dtype={"f32": np.float32, "u32": np.uint32, "i32": np.int32}[self.dtype])
            except ModuleNotFoundError:
                if numpy:
                    raise
        return vals

    def __repr__(self) -> str:
        return f"Buffer({self.dtype}[{self.count}] @ {self.addr:#x})"


class Device:
    """A simulated GPU (global memory + timing model)."""

    def __init__(self, config: Union[GpuConfig, str, None] = None, **overrides: Any):
        if config is None:
            cfg = GpuConfig.preset("edu-small")
        elif isinstance(config, str):
            cfg = GpuConfig.preset(config)
        else:
            cfg = config.copy()
        for k, v in overrides.items():
            cfg.set(k.replace("__", "."), v)
        self.config = cfg
        self._gpu = _core.Gpu(cfg.to_json(indent=None))
        self.last_stats: Optional[GpuStats] = None

    def alloc(self, count: int, dtype: str = "f32") -> Buffer:
        return Buffer(self, self._gpu.alloc(4 * int(count)), int(count), dtype)

    def zeros(self, count: int, dtype: str = "f32") -> Buffer:
        return self.alloc(count, dtype)

    def array(self, values: Any, dtype: Optional[str] = None) -> Buffer:
        """Allocate a buffer initialized with ``values`` (list or NumPy array)."""
        if dtype is None:
            kind = getattr(getattr(values, "dtype", None), "kind", None)
            dtype = {"f": "f32", "u": "u32", "i": "i32"}.get(kind or "", None)
        vals = values.tolist() if hasattr(values, "tolist") else list(values)
        if dtype is None:
            # Any float makes the buffer f32 (an int first must not truncate the rest).
            dtype = "f32" if not vals or any(isinstance(v, float) for v in vals) else "i32"
        return self.alloc(len(vals), dtype).write(vals)

    def free_all(self) -> None:
        self._gpu.free_all()

    def occupancy(self, kernel: Kernel, block: Dim) -> Tuple[int, str, float]:
        """``(WGs per CU, limiting_resource, occupancy_fraction)`` for WG size ``block``.

        ``limiting_resource`` is ``"SGs"``, ``"WGs"``, ``"registers"`` or
        ``"local memory"``.
        """
        return tuple(self._gpu.occupancy(kernel._k, _dim3(block)))  # type: ignore[return-value]

    def launch(self, kernel: Union[Kernel, str], grid: Dim, block: Dim, args: Sequence[Any] = ()) -> GpuStats:
        """Launch ``kernel`` on ``grid`` WGs of ``block`` threads each.

        ``args`` may mix buffers, ints and floats.
        """
        k = kernel if isinstance(kernel, Kernel) else Kernel(kernel)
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
        self.last_stats = GpuStats.from_json(self._gpu.launch(k._k, _dim3(grid), _dim3(block), params))
        return self.last_stats

    def __repr__(self) -> str:
        return f"Device(config={self.config.name or self.config.get('name', '?')!r})"

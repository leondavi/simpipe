"""Example Python hardware components.

CPU (:class:`~simpipe.hw.Accelerator`, reached by ``cx.<slot>.<func>``):

* :class:`MacArray`: an M x N MAC array, ``C += A @ B`` on int8 (int32
  accumulation) or float32 tiles in guest memory; the same ops, ports and
  latency formula as ``builtin:mac_array``.
* :class:`DotUnit`: a dot product of two vectors in guest memory, the
  interface of ``builtin:dot``.

GPU (:class:`~simpipe.hw.GpuUnit`, reached by ``xop.<unit>[.<func>]``):

* :class:`TileMma`: an SG-wide tile multiply-accumulate on fragments in the
  ``tmac`` layout, the interface of ``builtin:tile_mma``.
* :class:`SgDot`: an SG-wide dot product per register, the interface of
  ``builtin:sg_dot``.
* :class:`TorchTileMma`: :class:`TileMma` computed with PyTorch (needs
  ``torch``; imported only when the unit is bound).

Importing this module needs NumPy.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from . import Accelerator, Context, GpuUnit, Port, SgContext, op

__all__ = ["DotUnit", "MacArray", "SgDot", "TileMma", "TorchTileMma"]

_MAC_DTYPES = {"i8": ("int8", "int32"), "f32": ("float32", "float32")}
_TILE_INPUTS = {
    "f16": ("float16", "float32"),
    "s8": ("int8", "int32"),
    "i8": ("int8", "int32"),
    "u8": ("uint8", "int32"),
}


def _busy(unit: Accelerator, passes: int) -> Optional[int]:
    """The occupancy of a call that keeps the unit's compute busy for
    ``passes`` cycles, as the built-ins: ``max(passes, interval)`` for a
    pipelined unit or one with an issue interval (so it never exceeds its
    declared rate); ``None`` (the whole latency) for a non-pipelined one."""
    if unit.pipelined or unit.interval > 0:
        return max(passes, unit.interval, 1)
    return None


class MacArray(Accelerator):
    """M x N MAC array: ``C += A (M x K) @ B (K x N)``.

    ``dtype="i8"``: int8 inputs, int32 accumulation (wrapping);
    ``dtype="f32"``: float32 throughout. Ops (as ``builtin:mac_array``):

    * ``cx.<slot>.0 rd, rs1, rs2`` (``mma``): A at ``rs1`` with row stride
      ``arg0``, B at ``rs2`` with stride ``arg1``, C at ``arg2`` with stride
      ``arg3`` (strides in bytes; 0 = dense rows). Latency ``latency +
      ceil(m*n*k / macs_per_cycle)``; the array is busy for the
      ``ceil(m*n*k / macs_per_cycle)`` passes (see :func:`_busy`). f32 sums
      the products in k order, bit for bit as the built-in.
    * ``cx.<slot>.1 rd, rs1, rs2`` (``zero``): C at ``rs1`` with stride
      ``rs2`` set to zero.
    * ``cx.<slot>.2 rd`` (``peak``, not in the built-in): ``rd`` = MACs per
      cycle.
    """

    latency = 4
    pipelined = True
    stateless = True

    def __init__(self, m: int = 4, n: int = 4, k: int = 16, dtype: str = "i8", macs_per_cycle: int = 64) -> None:
        if dtype not in _MAC_DTYPES:
            raise ValueError(f"MacArray dtype must be 'i8' or 'f32', got {dtype!r}")
        if min(m, n, k, macs_per_cycle) < 1:
            raise ValueError("MacArray m, n, k and macs_per_cycle must be >= 1")
        self.m, self.n, self.k, self.macs_per_cycle = m, n, k, macs_per_cycle
        self.dtype = dtype
        self.in_dtype, self.acc_dtype = _MAC_DTYPES[dtype]
        self._passes = -(-m * n * k // macs_per_cycle)

    @op(0, ports={
        "a": Port(("m", "k"), "in_dtype", at="rs1", stride="arg0"),
        "b": Port(("k", "n"), "in_dtype", at="rs2", stride="arg1"),
        "c": Port(("m", "n"), "acc_dtype", at="arg2", stride="arg3", io="inout"),
    })
    def mma(self, ctx: Context, a: Any, b: Any, c: Any) -> None:
        if self.dtype == "i8" and self.k <= 1024:
            # float32 BLAS is exact for these products (|sum| < 2**24) and
            # faster than NumPy's integer matmul.
            c += (a.astype(np.float32) @ b.astype(np.float32)).astype(np.int32)
        elif self.dtype == "i8":
            c += a.astype(np.int32) @ b.astype(np.int32)
        else:
            # The built-in sums the products in k order in f32 (one rounding
            # per product and per addition), then adds the sum to C.
            acc = np.zeros(c.shape, np.float32)
            for kk in range(self.k):
                acc += np.multiply.outer(a[:, kk], b[kk, :])
            c += acc
        ctx.latency = self.latency + self._passes  # the unit's configured latency
        busy = _busy(self, self._passes)
        if busy is not None:
            ctx.busy = busy

    @op(1, ports={"c": Port(("m", "n"), "acc_dtype", at="rs1", stride="rs2", io="out")})
    def zero(self, ctx: Context, c: Any) -> None:
        c[...] = 0

    @op(2)
    def peak(self, ctx: Context) -> int:
        return self.macs_per_cycle


class DotUnit(Accelerator):
    """Dot product of two vectors: ``rd = sum(a[i] * b[i])`` with ``a`` at
    ``rs1``, ``b`` at ``rs2`` and the length in ``arg0`` (``cx.setarg``).
    ``dtype``: ``"i32"`` (64-bit wrapping sum), ``"f32"`` or ``"f64"`` (rd
    holds the float's bits; summed in element order in that precision, as
    ``builtin:dot``). Latency ``latency + ceil(len / lanes)``; the
    lanes are busy for the ``ceil(len / lanes)`` passes (see :func:`_busy`)."""

    latency = 2
    stateless = True

    def __init__(self, dtype: str = "i32", lanes: int = 8) -> None:
        if dtype not in ("i32", "f32", "f64"):
            raise ValueError(f"DotUnit dtype must be 'i32', 'f32' or 'f64', got {dtype!r}")
        if lanes < 1:
            raise ValueError("DotUnit lanes must be >= 1")
        self.dtype, self.lanes = dtype, lanes
        self._np = {"i32": np.int32, "f32": np.float32, "f64": np.float64}[dtype]

    @op(0)
    def dot(self, ctx: Context) -> int:
        n = ctx.args[0]
        if n > 1 << 24:
            raise ValueError(f"vector length {n} is too large")
        passes = -(-n // self.lanes)
        ctx.latency = self.latency + passes
        busy = _busy(self, passes)
        if busy is not None:
            ctx.busy = busy
        if n == 0:
            return 0
        a = ctx.read_array(ctx.rs1, n, self._np)
        b = ctx.read_array(ctx.rs2, n, self._np)
        if self.dtype == "i32":
            return int(np.sum(a.astype(np.int64) * b.astype(np.int64), dtype=np.int64)) & ((1 << 64) - 1)
        # In element order, rounding each product and each partial sum to
        # the dtype, as `builtin:dot` does: bit-identical results (np.dot
        # sums in BLAS order, which can differ in the last bits).
        s = np.cumsum(np.multiply(a, b, dtype=self._np), dtype=self._np)[-1]
        return int(np.asarray(s, dtype=self._np).view(np.uint32 if self.dtype == "f32" else np.uint64))


class TileMma(GpuUnit):
    """SG-wide ``D = A (M x K) @ B (K x N) + C`` on fragments in the
    ``tmac`` layout: ``xop.<unit> D, A, B, C``.

    ``input="f16"``: float16 inputs, float32 accumulation (results may
    differ from ``tmac`` in the last bits: NumPy does not accumulate with
    one fused multiply-add per term); ``"s8"`` (or ``"i8"``) / ``"u8"``: 8-bit inputs,
    int32 accumulation, bit-exact with ``tmac``. ``m``, ``n``, ``k`` give
    the tile (16 x 16 x 16 by default).
    """

    latency = 8
    busy = 4
    stateless = True
    full_sg = True

    def __init__(self, m: int = 16, n: int = 16, k: int = 16, input: str = "f16") -> None:
        if input not in _TILE_INPUTS:
            raise ValueError(f"TileMma input must be one of {', '.join(_TILE_INPUTS)}, got {input!r}")
        self.m, self.n, self.k, self.input = m, n, k, input
        self.in_dtype, self.acc_dtype = _TILE_INPUTS[input]
        self._float = input == "f16"

    @op(0, ports={
        "d": Port(("m", "n"), "acc_dtype", at="dst", io="out"),
        "a": Port(("m", "k"), "in_dtype", at="src0"),
        "b": Port(("k", "n"), "in_dtype", at="src1"),
        "c": Port(("m", "n"), "acc_dtype", at="src2"),
    })
    def mma(self, ctx: SgContext, d: Any, a: Any, b: Any, c: Any) -> None:
        if self._float:
            np.matmul(a.astype(np.float32), b.astype(np.float32), out=d)
        else:
            np.matmul(a.astype(np.int32), b.astype(np.int32), out=d)
        d += c


class SgDot(GpuUnit):
    """SG-wide dot product per register: ``D[lane][r] = sum over the active
    lanes l of A[l][r] * B[l][r]`` (float32), given to every active lane:
    ``xop.<unit> D, A, B`` with ``regs`` registers per operand."""

    latency = 6
    busy = 2
    stateless = True
    full_sg = False

    def __init__(self, regs: int = 1) -> None:
        if regs < 1:
            raise ValueError("SgDot regs must be >= 1")
        self.regs = regs

    @op(0, ports={
        "d": Port(("sg", "regs"), "float32", at="dst", io="out"),
        "a": Port(("sg", "regs"), "float32", at="src0"),
        "b": Port(("sg", "regs"), "float32", at="src1"),
    })
    def dot(self, ctx: SgContext, d: Any, a: Any, b: Any) -> None:
        act = ctx.active
        d[act] = (a[act] * b[act]).sum(axis=0, dtype=np.float32)


class TorchTileMma(TileMma):
    """:class:`TileMma` computed with PyTorch (CPU tensors sharing the port
    buffers, no copies). Needs ``torch``; for small tiles NumPy is faster
    (PyTorch's per-call dispatch is a few microseconds)."""

    requires = ("numpy", "torch")

    def __init__(self, m: int = 16, n: int = 16, k: int = 16, input: str = "f16") -> None:
        super().__init__(m, n, k, input)
        import torch  # type: ignore[import-not-found,unused-ignore]

        self._torch = torch

    @op(0, ports={
        "d": Port(("m", "n"), "acc_dtype", at="dst", io="out"),
        "a": Port(("m", "k"), "in_dtype", at="src0"),
        "b": Port(("k", "n"), "in_dtype", at="src1"),
        "c": Port(("m", "n"), "acc_dtype", at="src2"),
    })
    def mma(self, ctx: SgContext, d: Any, a: Any, b: Any, c: Any) -> None:
        t = self._torch
        acc = t.float32 if self._float else t.int32
        out = t.from_numpy(d)
        t.matmul(t.from_numpy(a).to(acc), t.from_numpy(b).to(acc), out=out)
        out += t.from_numpy(c)

"""Custom hardware units: built-in (Rust) or Python (``simpipe.hw``).

A CPU unit is reached by the RISC-V custom-0 instructions of its ``slot``
(``cx.<slot>.<func>``); a GPU unit by the SIMT instruction ``xop.<name>``::

    >>> from simpipe.arch import CustomUnit, GpuCustomUnit
    >>> mac = CustomUnit.builtin("mac_array", name="mac", latency=4, m=4, n=4, k=16)
    >>> mac.impl, dict(mac.params)
    ('builtin:mac_array', {'k': 16, 'm': 4, 'n': 4})
    >>> GpuCustomUnit.builtin("tile_mma").impl
    'builtin:tile_mma'

Python units (``CustomUnit.python(MyAccelerator)``) need Python components
to be enabled when the architecture runs (``python_components=True``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, Optional, Union

from ._fields import ArchError, FrozenMap, Node, fld

__all__ = ["CustomUnit", "GpuCustomUnit", "CPU_BUILTINS", "GPU_BUILTINS"]

CPU_BUILTINS = ("mac_array", "dot")
GPU_BUILTINS = ("tile_mma", "sg_dot")
_NAME = re.compile(r"^[a-z][a-z0-9_]{0,15}$")
_PY_IMPL = re.compile(r"^python:[A-Za-z_][\w.]*:[A-Za-z_][\w.]*$")


def impl_string(impl: Union[str, type]) -> str:
    """The config form of ``impl``: a class becomes ``python:<module>:<qualname>``.

    A class defined inside a function (``f.<locals>.Mac``) is named by the
    part after ``<locals>``: it cannot be imported by name, so it runs from
    memory (``components=``) and the string only identifies it.
    """
    if isinstance(impl, type):
        qualname = impl.__qualname__.rpartition("<locals>.")[2]
        return f"python:{impl.__module__}:{qualname}"
    return impl


def _snake(name: str) -> str:
    s = re.sub(r"(?<=[a-z0-9])([A-Z])", r"_\1", name).lower()
    s = re.sub(r"[^a-z0-9_]", "_", s).strip("_") or "unit"
    if not s[0].isalpha():
        s = "u" + s
    return s[:16]


def _component_name(component: Any) -> Optional[str]:
    """The ``name`` class attribute of a component class, if it sets one."""
    n = getattr(component, "name", None) if isinstance(component, type) else None
    return n if isinstance(n, str) and n else None


def _check_impl(impl: Union[str, type], builtins: tuple, owner: str) -> None:
    if isinstance(impl, type):
        return
    if not isinstance(impl, str):
        raise ArchError(f"must be 'builtin:<kind>', 'python:<module>:<Class>' or a component class (got {impl!r})", ["impl"], owner)
    if impl.startswith("builtin:"):
        kind = impl[len("builtin:"):]
        if kind not in builtins:
            raise ArchError(f"has unknown built-in `{kind}` (available: {', '.join(builtins)})", ["impl"], owner)
    elif not _PY_IMPL.match(impl):
        raise ArchError(f"must be 'builtin:<kind>' or 'python:<module>:<Class>' (got {impl!r})", ["impl"], owner)


def _check_name(name: str, owner: str) -> None:
    if not _NAME.match(name):
        raise ArchError(
            f"must be 1 to 16 characters: a lowercase letter, then lowercase letters, digits or '_' (got {name!r})",
            ["name"],
            owner,
        )


@dataclass(frozen=True, repr=False)
class CustomUnit(Node):
    """A CPU custom unit (``custom.units[i]``).

    ``impl`` is ``"builtin:<kind>"`` (:data:`CPU_BUILTINS`),
    ``"python:<module>:<Class>"``, or an ``hw.Accelerator`` subclass.
    ``params`` (a dict) goes to the implementation. ``count`` units per
    core, each with result ``latency`` and issue ``interval`` (0: 1 if
    ``pipelined``, else the latency); ``serialize`` makes the instruction
    wait like a fence; ``mem`` is ``"cached"`` (the unit's memory accesses
    go through the core's L1D) or ``"bandwidth"`` (only a bandwidth term,
    ``mem_bytes_per_cycle``). ``energy_pj`` per call (0: 50 pJ).
    """

    name: str = fld("unit")
    slot: int = fld(0, max=3, doc="funct3 of custom-0 (0 to 3)")
    impl: Union[str, type] = fld("")
    params: FrozenMap = fld(FrozenMap())
    path: str = fld("", doc="python only: directory added to sys.path (relative to the architecture file)")
    count: int = fld(1, min=1, max=64)
    latency: int = fld(1, unit="cycles", min=1)
    pipelined: bool = fld(True)
    interval: int = fld(0, unit="cycles")
    serialize: bool = fld(False)
    mem: str = fld("cached", choices=("cached", "bandwidth"))
    mem_bytes_per_cycle: float = fld(0.0)
    energy_pj: float = fld(0.0)

    def _normalize(self) -> None:
        _check_name(self.name, "CustomUnit")
        _check_impl(self.impl, CPU_BUILTINS, "CustomUnit")
        if not self.impl:
            raise ArchError("must name an implementation", ["impl"], "CustomUnit")

    @property
    def is_python(self) -> bool:
        """True for a Python implementation."""
        return impl_string(self.impl).startswith("python:")

    @property
    def impl_name(self) -> str:
        """``impl`` in config form (``python:<module>:<Class>`` for a class)."""
        return impl_string(self.impl)

    @classmethod
    def builtin(cls, kind: str, *, name: Optional[str] = None, slot: int = 0, count: int = 1, latency: int = 1,
                pipelined: bool = True, interval: int = 0, serialize: bool = False, mem: str = "cached",
                mem_bytes_per_cycle: float = 0.0, energy_pj: float = 0.0, **params: Any) -> "CustomUnit":
        """A built-in unit: ``kind`` is one of :data:`CPU_BUILTINS`; other
        keyword arguments are its ``params`` (``m=4, n=4, k=16``)."""
        return cls(name=name or kind[:16], slot=slot, impl=f"builtin:{kind}", params=FrozenMap(params), count=count,
                   latency=latency, pipelined=pipelined, interval=interval, serialize=serialize, mem=mem,
                   mem_bytes_per_cycle=mem_bytes_per_cycle, energy_pj=energy_pj)

    @classmethod
    def python(cls, component: Union[type, str], *, name: Optional[str] = None, slot: int = 0, path: str = "",
               count: int = 1, latency: Optional[int] = None, pipelined: Optional[bool] = None,
               interval: Optional[int] = None, serialize: bool = False, mem: str = "cached",
               mem_bytes_per_cycle: float = 0.0, energy_pj: float = 0.0, **params: Any) -> "CustomUnit":
        """A Python unit: ``component`` is an ``hw.Accelerator`` subclass (or
        ``"python:<module>:<Class>"``); other keyword arguments are its
        ``params``. ``latency``, ``pipelined`` and ``interval`` default to
        the component's class attributes; ``name`` defaults to the
        component's ``name`` attribute, else its class name in snake case."""
        cname = component.__name__ if isinstance(component, type) else component.rsplit(":", 1)[-1].rsplit(".", 1)[-1]
        impl = component if isinstance(component, type) or component.startswith("python:") else f"python:{component}"

        def attr(key: str, given: Any, default: Any) -> Any:
            if given is not None:
                return given
            return getattr(component, key, default) if isinstance(component, type) else default

        return cls(name=name or _component_name(component) or _snake(cname), slot=slot, impl=impl,
                   params=FrozenMap(params), path=path, count=count, latency=attr("latency", latency, 1),
                   pipelined=attr("pipelined", pipelined, True), interval=attr("interval", interval, 0),
                   serialize=serialize, mem=mem, mem_bytes_per_cycle=mem_bytes_per_cycle, energy_pj=energy_pj)

    def _to_tree(self) -> Dict[str, Any]:
        t = super()._to_tree()
        t["impl"] = impl_string(self.impl)
        return t


@dataclass(frozen=True, repr=False)
class GpuCustomUnit(Node):
    """A GPU custom unit (``custom_units[i]``), reached by ``xop.<name>``.

    ``impl`` is ``"builtin:<kind>"`` (:data:`GPU_BUILTINS`),
    ``"python:<module>:<Class>"``, or an ``hw.GpuUnit`` subclass. ``units``
    per CU (shared among the CU's schedulers), each with result ``latency``
    and issue ``interval``; ``energy_pj`` per call.
    """

    name: str = fld("unit")
    impl: Union[str, type] = fld("")
    params: FrozenMap = fld(FrozenMap())
    path: str = fld("")
    units: int = fld(1, min=1)
    latency: int = fld(8, unit="cycles", min=1)
    interval: int = fld(1, unit="cycles", min=1)
    energy_pj: float = fld(0.0)

    def _normalize(self) -> None:
        _check_name(self.name, "GpuCustomUnit")
        _check_impl(self.impl, GPU_BUILTINS, "GpuCustomUnit")
        if not self.impl:
            raise ArchError("must name an implementation", ["impl"], "GpuCustomUnit")

    @property
    def is_python(self) -> bool:
        """True for a Python implementation."""
        return impl_string(self.impl).startswith("python:")

    @property
    def impl_name(self) -> str:
        """``impl`` in config form."""
        return impl_string(self.impl)

    @classmethod
    def builtin(cls, kind: str, *, name: Optional[str] = None, units: int = 1, latency: int = 8, interval: int = 1,
                energy_pj: float = 0.0, **params: Any) -> "GpuCustomUnit":
        """A built-in unit: ``kind`` is one of :data:`GPU_BUILTINS`."""
        return cls(name=name or kind[:16], impl=f"builtin:{kind}", params=FrozenMap(params), units=units,
                   latency=latency, interval=interval, energy_pj=energy_pj)

    @classmethod
    def python(cls, component: Union[type, str], *, name: Optional[str] = None, path: str = "", units: int = 1,
               latency: Optional[int] = None, interval: Optional[int] = None, energy_pj: float = 0.0,
               **params: Any) -> "GpuCustomUnit":
        """A Python unit (an ``hw.GpuUnit`` subclass); ``latency`` and
        ``interval`` default to the component's class attributes
        (``latency``, ``busy``)."""
        cname = component.__name__ if isinstance(component, type) else component.rsplit(":", 1)[-1].rsplit(".", 1)[-1]
        impl = component if isinstance(component, type) or component.startswith("python:") else f"python:{component}"
        is_cls = isinstance(component, type)
        lat = latency if latency is not None else getattr(component, "latency", 8) if is_cls else 8
        # hw.GpuUnit names the issue interval `busy`.
        itv = interval if interval is not None else (
            getattr(component, "interval", None) or getattr(component, "busy", 1) if is_cls else 1)
        return cls(name=name or _component_name(component) or _snake(cname), impl=impl,
                   params=FrozenMap(params), path=path, units=units, latency=lat, interval=itv, energy_pj=energy_pj)

    def _to_tree(self) -> Dict[str, Any]:
        t = super()._to_tree()
        t["impl"] = impl_string(self.impl)
        return t

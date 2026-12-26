"""Embedded hardware components written in Python.

A CPU component subclasses :class:`Accelerator` and is reached by the
RISC-V custom-0 instruction ``cx.<slot>.<func>``; a GPU component subclasses
:class:`GpuUnit` and is reached by the SIMT instruction ``xop.<name>``.
Operations are methods decorated with :func:`op`; their typed
:class:`Port` declarations let the engine gather operands into persistent
NumPy scratch arrays, so a call allocates nothing::

    import numpy as np
    from simpipe import hw

    class MacArray(hw.Accelerator):
        latency = 4

        def __init__(self, m=4, n=4, k=16):
            self.m, self.n, self.k = m, n, k

        @hw.op(0, ports={
            "a": hw.Port(("m", "k"), np.int8, at="rs1", stride="arg0"),
            "b": hw.Port(("k", "n"), np.int8, at="rs2", stride="arg1"),
            "c": hw.Port(("m", "n"), np.int32, at="arg2", stride="arg3", io="inout"),
        })
        def mma(self, ctx, a, b, c):
            c += a.astype(np.int32) @ b.astype(np.int32)

Python components are disabled by default: pass ``python_components=True``
to a run, or call :func:`enable` (or use ``with hw.enabled():``). They are
slower than simpipe's Rust models (each call costs about a microsecond plus
the body), and they run your code: only enable architectures you trust.

The engine checks every component: exceptions stop the run with a
:class:`ComponentError` (chained from the original exception), wrong return
types, dtypes and shapes are errors, and references kept to port arrays,
slow calls, memory growth, non-finite outputs and non-determinism give a
:class:`PythonComponentWarning` (each once per component and run). The
figures go into ``stats.python_components``.

Importing this module does not import NumPy; binding a component does.
Ready-made components are in :mod:`simpipe.hw.examples` (needs NumPy).
"""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, List

from ._component import Accelerator, Checks, Component, Context, GpuUnit, Port, SgContext, op
from ._provider import available, disable, enable, enabled, is_enabled
from ._warnings import ComponentError, PythonComponentPerformanceWarning, PythonComponentWarning

__all__ = [
    "Accelerator",
    "Checks",
    "Component",
    "ComponentError",
    "Context",
    "GpuUnit",
    "Port",
    "PythonComponentPerformanceWarning",
    "PythonComponentWarning",
    "SgContext",
    "available",
    "check_determinism",
    "disable",
    "enable",
    "enabled",
    "is_enabled",
    "op",
]

#: Statistics fields that depend on the host, not on the simulation.
_HOST_FIELDS = ("host_seconds", "kips", "python_components")


def _strip(v: Any) -> Any:
    if isinstance(v, dict):
        return {k: _strip(x) for k, x in v.items() if k not in _HOST_FIELDS}
    if isinstance(v, list):
        return [_strip(x) for x in v]
    return v


def _crcs(v: Any, out: Dict[str, Any], at: str = "") -> None:
    if isinstance(v, dict):
        for name, rec in (v.get("python_components") or {}).items():
            if isinstance(rec, dict) and "crc32" in rec:
                out[f"{at}{name}"] = (rec.get("calls"), rec["crc32"])
        for k, x in v.items():
            if k != "python_components":
                _crcs(x, out, f"{at}{k}.")
    elif isinstance(v, list):
        for i, x in enumerate(v):
            _crcs(x, out, f"{at}{i}.")


def _diff(a: Any, b: Any, at: str, out: List[str]) -> None:
    if len(out) >= 10:
        return
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            _diff(a.get(k), b.get(k), f"{at}.{k}" if at else str(k), out)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            _diff(x, y, f"{at}[{i}]", out)
    elif a != b:
        out.append(at or "(stats)")


def check_determinism(fn: Callable[[], Any], runs: int = 2) -> bool:
    """Run ``fn`` (which builds and runs a simulation and returns its
    statistics: :class:`simpipe.Stats`, :class:`simpipe.GpuStats`, a list
    of them or a dict) ``runs`` times and compare the results, host fields
    excluded, and the CRC32 of every Python component's outputs.

    Returns ``True`` when every run matched; otherwise warns with
    :class:`PythonComponentWarning`, naming the first differing fields, and
    returns ``False``. Use it for stateful components, whose calls cannot be
    re-run one by one (see :class:`Checks`)."""
    import warnings

    if runs < 2:
        raise ValueError("check_determinism needs runs >= 2")

    def norm(r: Any) -> Any:
        return json.loads(json.dumps(r, default=lambda o: dict(o) if isinstance(o, dict) else str(o)))

    first = norm(fn())
    ref, ref_crc = _strip(first), {}  # type: ignore[var-annotated]
    _crcs(first, ref_crc)
    for i in range(1, runs):
        r = norm(fn())
        crc: Dict[str, Any] = {}
        _crcs(r, crc)
        diffs: List[str] = []
        _diff(ref, _strip(r), "", diffs)
        diffs += [f"{k} (output CRC32)" for k in sorted(set(ref_crc) | set(crc)) if ref_crc.get(k) != crc.get(k)]
        if diffs:
            warnings.warn(
                f"run {i + 1} of {runs} differs from run 1 in: {', '.join(diffs[:10])}; the simulation is not "
                "deterministic (seed random generators in components, avoid clocks and global state)",
                PythonComponentWarning,
                stacklevel=2,
            )
            return False
    return True

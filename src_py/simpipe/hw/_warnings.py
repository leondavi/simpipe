"""Errors and warnings of Python hardware components.

This module imports nothing beyond the standard library (no NumPy), so the
classes can be named in warning filters before NumPy is installed, for
example ``-W error::simpipe.hw.PythonComponentWarning``.
"""

from __future__ import annotations

__all__ = ["ComponentError", "PythonComponentWarning", "PythonComponentPerformanceWarning"]


class ComponentError(RuntimeError):
    """A Python hardware component failed or is misconfigured.

    Raised for an exception inside a component (chained from it with
    ``raise ... from``), a return value of the wrong type, dtype or shape,
    a port that does not fit its operand, a missing package (NumPy, or a
    package named in ``requires``) and an architecture that needs Python
    components while they are off.
    """


class PythonComponentWarning(UserWarning):
    """A Python hardware component behaves in a way that can make results
    wrong or unstable: it kept a reference to a port array after the call,
    produced non-finite values, gave different outputs for the same inputs,
    or its memory keeps growing. Each issue is reported once per component
    and run."""


class PythonComponentPerformanceWarning(PythonComponentWarning):
    """A Python hardware component slows the simulation down noticeably (a
    slow call, a high 99th-percentile call time), or a setting was lowered
    because Python components run on one host thread."""

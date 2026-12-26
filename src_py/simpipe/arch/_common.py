"""Classes shared by CPU and GPU architectures."""

from __future__ import annotations

from dataclasses import dataclass

from ._engine import CPU
from ._fields import FrozenMap, Node, fld

__all__ = ["Energy"]

_E = CPU["energy"]


@dataclass(frozen=True, repr=False)
class Energy(Node):
    """The energy and power model (``energy.*``, CPU and GPU).

    ``vdd`` scales dynamic energy with (vdd / 0.8)² and static power with
    vdd / 0.8; ``dynamic_scale`` and ``static_scale`` multiply them.
    ``overrides`` replaces parameters of the table by name (see ``simpipe
    config --energy-table``); ``table`` names a file of replacements.

    >>> Energy(vdd=0.7, overrides={"clock_pj": 0.0}).overrides["clock_pj"]
    0.0
    """

    vdd: float = fld(_E["vdd"], min=0.0)
    dynamic_scale: float = fld(_E["dynamic_scale"])
    static_scale: float = fld(_E["static_scale"])
    overrides: FrozenMap = fld(FrozenMap(_E["overrides"]))
    table: str = fld(_E["table"])

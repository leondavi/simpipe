"""Units for sizes and frequencies.

Size and frequency fields of :mod:`simpipe.arch` take a plain number in the
field's own unit (``Cache.size_kb`` counts KiB, ``GpuArch.local_mem_per_cu``
counts bytes, ``CpuArch.freq_ghz`` counts GHz), a string with a unit, or a
quantity built from the constants below. The constants carry their
dimension, so the same expression works for every field::

    >>> from simpipe.arch import Cache, GpuArch
    >>> from simpipe.arch.units import KiB, MiB, MHz
    >>> Cache(size_kb=2 * MiB).size_kb            # KiB field
    2048
    >>> GpuArch(local_mem_per_cu=64 * KiB).local_mem_per_cu   # bytes field
    65536
    >>> GpuArch(clock_ghz=1500 * MHz).clock_ghz
    1.5

Strings: ``"512KiB"``, ``"1 MiB"``, ``"4GiB"``, ``"64B"`` (``K``, ``KB``,
``M``, ``MB``, ``G``, ``GB`` are binary multiples too, as is usual for
caches), ``"3.2GHz"``, ``"800MHz"``.
"""

from __future__ import annotations

import re
from typing import Union

__all__ = ["B", "KiB", "MiB", "GiB", "Hz", "kHz", "MHz", "GHz", "Quantity", "parse_size", "parse_freq"]


class Quantity:
    """A size (in bytes) or a frequency (in Hz) with its dimension.

    Quantities scale by numbers (``2 * MiB``, ``MiB * 3``, ``GHz / 2``),
    add when their dimensions agree, and are converted to a field's unit
    when given to a field. ``str(q)`` gives a readable form (``"2MiB"``).
    """

    __slots__ = ("value", "dim")

    def __init__(self, value: float, dim: str):
        if dim not in ("size", "freq"):
            raise ValueError(f"unknown dimension {dim!r}")
        self.value = value
        self.dim = dim

    def __mul__(self, k: float) -> "Quantity":
        if isinstance(k, (int, float)) and not isinstance(k, bool):
            return Quantity(self.value * k, self.dim)
        return NotImplemented

    __rmul__ = __mul__

    def __truediv__(self, k: float) -> "Quantity":
        if isinstance(k, (int, float)) and not isinstance(k, bool):
            return Quantity(self.value / k, self.dim)
        return NotImplemented

    def __add__(self, other: "Quantity") -> "Quantity":
        if isinstance(other, Quantity) and other.dim == self.dim:
            return Quantity(self.value + other.value, self.dim)
        return NotImplemented

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Quantity) and (other.value, other.dim) == (self.value, self.dim)

    def __hash__(self) -> int:
        return hash((self.value, self.dim))

    def to(self, unit: str) -> float:
        """The value in ``unit`` (``"B"``, ``"KiB"``, ``"MiB"``, ``"GiB"``,
        ``"Hz"``, ``"kHz"``, ``"MHz"``, ``"GHz"``)."""
        scale = _SIZE.get(unit) if self.dim == "size" else _FREQ.get(unit)
        if scale is None:
            raise ValueError(f"cannot express a {self.dim} in {unit!r}")
        return self.value / scale

    def __repr__(self) -> str:
        return f"Quantity({self})"

    def __str__(self) -> str:
        table = _SIZE_NAMES if self.dim == "size" else _FREQ_NAMES
        for name, scale in table:
            if abs(self.value) >= scale and (self.value / scale) == int(self.value / scale):
                return f"{int(self.value / scale)}{name}"
        name, scale = table[-1]
        return f"{self.value / scale:g}{name}"


_SIZE = {"B": 1, "KiB": 1 << 10, "MiB": 1 << 20, "GiB": 1 << 30}
_FREQ = {"Hz": 1.0, "kHz": 1e3, "MHz": 1e6, "GHz": 1e9}
_SIZE_NAMES = [("GiB", 1 << 30), ("MiB", 1 << 20), ("KiB", 1 << 10), ("B", 1)]
_FREQ_NAMES = [("GHz", 1e9), ("MHz", 1e6), ("kHz", 1e3), ("Hz", 1.0)]
# Spellings accepted in strings, case-insensitive.
_SIZE_SUFFIX = {
    "b": 1, "": 1,
    "k": 1 << 10, "kb": 1 << 10, "kib": 1 << 10,
    "m": 1 << 20, "mb": 1 << 20, "mib": 1 << 20,
    "g": 1 << 30, "gb": 1 << 30, "gib": 1 << 30,
}
_FREQ_SUFFIX = {"hz": 1.0, "khz": 1e3, "mhz": 1e6, "ghz": 1e9}
_NUM = re.compile(r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*([A-Za-z]*)\s*$")

B = Quantity(1, "size")
KiB = Quantity(1 << 10, "size")
MiB = Quantity(1 << 20, "size")
GiB = Quantity(1 << 30, "size")
Hz = Quantity(1.0, "freq")
kHz = Quantity(1e3, "freq")
MHz = Quantity(1e6, "freq")
GHz = Quantity(1e9, "freq")

Number = Union[int, float]


def parse_size(value: Union[str, Number, Quantity], unit: str = "KiB") -> float:
    """A size in ``unit`` (``"B"``, ``"KiB"``, ...) from a number (already in
    ``unit``), a string such as ``"512KiB"`` or a :class:`Quantity`.

    >>> parse_size("1MiB")
    1024
    >>> parse_size(48 * KiB, "B")
    49152
    """
    x = _parse_size(value, unit)
    return int(x) if x.is_integer() else x


def _parse_size(value: Union[str, Number, Quantity], unit: str) -> float:
    if isinstance(value, Quantity):
        if value.dim != "size":
            raise ValueError(f"expected a size, got the frequency {value}")
        return value.to(unit)
    if isinstance(value, bool):
        raise ValueError(f"expected a size, got {value!r}")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        m = _NUM.match(value)
        if m and m.group(2).lower() in _SIZE_SUFFIX:
            # A bare number in a string is in the field's unit.
            scale = _SIZE_SUFFIX[m.group(2).lower()] if m.group(2) else _SIZE[unit]
            return float(m.group(1)) * scale / _SIZE[unit]
        raise ValueError(f"cannot read the size {value!r} (examples: '64B', '32KiB', '1MiB', '2GiB')")
    raise ValueError(f"expected a size, got {type(value).__name__} {value!r}")


def parse_freq(value: Union[str, Number, Quantity], unit: str = "GHz") -> float:
    """A frequency in ``unit`` from a number (already in ``unit``), a string
    such as ``"3.2GHz"`` or ``"800MHz"``, or a :class:`Quantity`.

    >>> parse_freq("800MHz")
    0.8
    >>> parse_freq(1500 * MHz)
    1.5
    """
    if isinstance(value, Quantity):
        if value.dim != "freq":
            raise ValueError(f"expected a frequency, got the size {value}")
        return value.to(unit)
    if isinstance(value, bool):
        raise ValueError(f"expected a frequency, got {value!r}")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        m = _NUM.match(value)
        if m and (m.group(2) == "" or m.group(2).lower() in _FREQ_SUFFIX):
            scale = _FREQ_SUFFIX[m.group(2).lower()] if m.group(2) else _FREQ[unit]
            return float(m.group(1)) * scale / _FREQ[unit]
        raise ValueError(f"cannot read the frequency {value!r} (examples: '3GHz', '1.4GHz', '800MHz')")
    raise ValueError(f"expected a frequency, got {type(value).__name__} {value!r}")

"""Memory hierarchy: caches, prefetchers, DRAM, coherence and the NoC.

Field names are the engine's config keys (``mem.*``; the GPU's ``l1``,
``l2`` and ``dram``). Defaults are those of the ``ooo-medium`` preset::

    >>> from simpipe.arch import Cache, Dram, Memory, Noc, Prefetcher
    >>> l2 = Cache(size_kb="1MiB", assoc=16, hit_latency=14, prefetcher=Prefetcher.stream())
    >>> mem = Memory(l2=l2, l3=None, dram=Dram.preset("ddr5-4800", channels=2))
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

from . import _engine
from ._engine import CPU
from ._fields import ArchError, FrozenMap, Node, fld, preset_constructor, to_plain

__all__ = ["Prefetcher", "Cache", "Dram", "Coherence", "Noc", "Memory"]

_M = CPU["mem"]


# --------------------------------------------------------------------- prefetcher
@dataclass(frozen=True, repr=False)
class Prefetcher(Node):
    """A cache prefetcher: ``kind`` and its parameters.

    Use the constructors: :meth:`none`, :meth:`next_line`, :meth:`stride`,
    :meth:`stream`, :meth:`best_offset`, or ``Prefetcher(kind, params)`` for
    a prefetcher registered in the engine under another name. It is written
    as the table ``{kind = ..., <params>}``.

    >>> Prefetcher.stride(degree=4)
    Prefetcher(kind='stride', params={'degree': 4, 'table': 64})
    """

    kind: str = "none"
    params: FrozenMap = fld(FrozenMap())

    @classmethod
    def none(cls) -> "Prefetcher":
        """No prefetching."""
        return cls("none")

    @classmethod
    def next_line(cls, degree: int = 1) -> "Prefetcher":
        """Tagged next-line: fetch the next ``degree`` lines (1 to 64) on a
        miss or on the first hit to a prefetched line."""
        return cls("next_line", FrozenMap({"degree": degree}))

    @classmethod
    def stride(cls, degree: int = 2, table: int = 64) -> "Prefetcher":
        """PC-indexed stride prefetcher: ``degree`` 1 to 8, ``table`` entries."""
        return cls("stride", FrozenMap({"degree": degree, "table": table}))

    @classmethod
    def stream(cls, degree: int = 4, distance: int = 16, streams: int = 16) -> "Prefetcher":
        """Stream prefetcher: ``streams`` trackers, ``degree`` prefetches per
        trigger, up to ``distance`` lines ahead of the demand stream."""
        return cls("stream", FrozenMap({"degree": degree, "distance": distance, "streams": streams}))

    @classmethod
    def best_offset(cls, degree: int = 1) -> "Prefetcher":
        """Best-offset prefetcher: ``degree`` lines (1 to 8) at multiples of
        the learned offset."""
        return cls("best_offset", FrozenMap({"degree": degree}))

    def _normalize(self) -> None:
        if not self.kind:
            raise ArchError("must not be empty", ["kind"], "Prefetcher")
        if "kind" in self.params:
            raise ArchError("must not contain `kind` (give it as Prefetcher.kind)", ["params"], "Prefetcher")

    def _to_tree(self) -> Dict[str, Any]:
        return {"kind": self.kind, **self.params.thaw()}

    @classmethod
    def _from_tree(cls, tree: Mapping[str, Any], path: str = "", **extra: Any) -> "Prefetcher":
        if not isinstance(tree, Mapping) or "kind" not in tree:
            raise ArchError("must be a table with a `kind`", [path] if path else [])
        rest = {k: v for k, v in tree.items() if k != "kind"}
        return cls(str(tree["kind"]), FrozenMap(rest))


# --------------------------------------------------------------------------- cache
@dataclass(frozen=True, repr=False)
class Cache(Node):
    """One cache level (``mem.l1i``, ``mem.l1d``, ``mem.l2``, ``mem.l3``, GPU
    ``l1``/``l2``).

    ``size_kb`` accepts ``"1MiB"`` or ``2 * MiB``. ``name`` defaults to the
    level it is placed at (``"l2"`` in ``Memory.l2``).

    >>> Cache(size_kb="1MiB", assoc=16).size_kb
    1024
    """

    name: str = fld("", doc="statistics name; empty: the level's name")
    size_kb: int = fld(32, unit="KiB", min=1)
    assoc: int = fld(8, min=1)
    line_bytes: int = fld(64, unit="B", min=4)
    hit_latency: int = fld(4, unit="cycles")
    mshrs: int = fld(8, min=1)
    ports: int = fld(2, min=1)
    replacement: str = fld("lru", doc="lru, plru, srrip, random, drrip, ship, or a registered policy")
    prefetcher: Prefetcher = fld(Prefetcher())
    write_miss: str = fld("fetch", choices=("fetch", "validate", "no_allocate"))
    prefetch_throttle: bool = fld(True)
    inclusion: str = fld("non_inclusive", choices=("non_inclusive", "inclusive", "exclusive"))

    def _normalize(self) -> None:
        if self.line_bytes & (self.line_bytes - 1):
            raise ArchError(f"must be a power of two (got {self.line_bytes})", ["line_bytes"], "Cache")


def _cache(tree: Dict[str, Any]) -> Cache:
    return Cache._from_tree(tree)


def named(c: Optional[Cache], level: str) -> Optional[Cache]:
    """``c`` with its empty name set to ``level``."""
    if c is not None and not c.name:
        return dataclasses.replace(c, name=level)
    return c


# ---------------------------------------------------------------------------- dram
_D = _M["dram"]


@dataclass(frozen=True, repr=False)
class Dram(Node):
    """The DRAM (``mem.dram``, GPU ``dram``). Timings are in cycles of
    ``clock_ghz``.

    ``Dram.preset("ddr5-4800", channels=2)`` selects a DRAM technology
    (:func:`simpipe.dram_presets`) with overrides. DRAM timings depend on the
    core clock, so the technology is loaded when the DRAM is placed in an
    architecture, at that architecture's clock (and again when the clock
    changes), and the overrides are applied after it.
    """

    preset: str = fld(_D["preset"], doc="technology name, or 'custom'")
    clock_ghz: float = fld(_D["clock_ghz"], unit="GHz")
    t_cas: int = fld(_D["t_cas"], unit="cycles")
    t_rcd: int = fld(_D["t_rcd"], unit="cycles")
    t_rp: int = fld(_D["t_rp"], unit="cycles")
    t_ras: int = fld(_D["t_ras"], unit="cycles")
    t_rrd: int = fld(_D["t_rrd"], unit="cycles")
    t_rrd_l: int = fld(_D["t_rrd_l"], unit="cycles")
    t_faw: int = fld(_D["t_faw"], unit="cycles")
    t_ccd: int = fld(_D["t_ccd"], unit="cycles")
    t_ccd_l: int = fld(_D["t_ccd_l"], unit="cycles")
    t_wtr: int = fld(_D["t_wtr"], unit="cycles")
    t_wtr_l: int = fld(_D["t_wtr_l"], unit="cycles")
    t_rtw: int = fld(_D["t_rtw"], unit="cycles")
    t_cwl: int = fld(_D["t_cwl"], unit="cycles")
    t_wr: int = fld(_D["t_wr"], unit="cycles")
    t_rtp: int = fld(_D["t_rtp"], unit="cycles")
    t_refi: int = fld(_D["t_refi"], unit="cycles")
    t_rfc: int = fld(_D["t_rfc"], unit="cycles")
    banks: int = fld(_D["banks"], min=1)
    bank_groups: int = fld(_D["bank_groups"], min=1)
    row_bytes: int = fld(_D["row_bytes"], unit="B", min=1)
    bytes_per_cycle: float = fld(_D["bytes_per_cycle"])
    channels: int = fld(_D["channels"], min=1)
    interleave_bytes: int = fld(_D["interleave_bytes"], unit="B", min=1)
    mapping: str = fld(_D["mapping"], choices=("linear", "bank_hash", "wide"))
    overhead: int = fld(_D["overhead"], unit="cycles")
    write_queue: int = fld(_D["write_queue"])
    scheduler: str = fld(_D["scheduler"], choices=("fcfs", "fr_fcfs"))
    frfcfs_cap: int = fld(_D["frfcfs_cap"])
    page_policy: str = fld(_D["page_policy"], choices=("open", "closed", "timeout"))
    page_timeout: int = fld(_D["page_timeout"], unit="cycles")
    # Bookkeeping of a technology preset: the fields given explicitly (applied
    # after the preset) and the core clock it was loaded at (None: not yet).
    _overrides: Optional[Tuple[str, ...]] = fld(None, compare=False, repr=False)
    _ghz: Optional[float] = fld(None, compare=False, repr=False)

    def _normalize(self) -> None:
        if self.preset not in _engine.dram_presets():
            raise ArchError(
                f"must be one of {', '.join(_engine.dram_presets())} (got {self.preset!r})",
                ["preset"],
                "Dram",
            )

    @classmethod
    def from_preset(cls, name: str, /, **overrides: Any) -> "Dram":
        """DRAM technology ``name`` with ``overrides`` (the same as
        ``Dram.preset(name, ...)``)."""
        return cls(preset=name, **overrides, _overrides=tuple(sorted(overrides)))

    def _replace(self, changes: Dict[str, Any]) -> "Dram":
        if self.preset != "custom" or changes.get("preset", "custom") != "custom":
            # From a custom DRAM only the fields changed now override the
            # technology; otherwise the earlier overrides stay.
            kept = set(self._explicit()) if self.preset != "custom" else set()
            explicit = kept | {k for k in changes if k != "preset" and not k.startswith("_")}
            ghz = None if "preset" in changes else self._ghz
            changes = {**changes, "_overrides": tuple(sorted(explicit)), "_ghz": ghz}
        return dataclasses.replace(self, **changes)

    def _explicit(self) -> Tuple[str, ...]:
        if self._overrides is not None:
            return self._overrides
        base = Dram()
        return tuple(
            f.name for f in dataclasses.fields(self)
            if not f.name.startswith("_") and f.name != "preset" and getattr(self, f.name) != getattr(base, f.name)
        )

    def resolved(self, core_ghz: float) -> "Dram":
        """This DRAM with its technology loaded at core clock ``core_ghz``
        (itself for a ``custom`` DRAM, or when already loaded at that clock)."""
        if self.preset == "custom" or self._ghz == core_ghz:
            return self
        explicit = self._explicit()
        tree = _engine.apply_dram_preset(self._to_tree(), self.preset, core_ghz)
        for k in explicit:
            tree[k] = to_plain(getattr(self, k))
        return Dram._from_tree(tree, _overrides=explicit, _ghz=core_ghz)

    @classmethod
    def _loaded(cls, tree: Mapping[str, Any], core_ghz: float, path: str = "") -> "Dram":
        """A complete DRAM tree, recording which fields override its preset."""
        d = cls._from_tree(tree, path)
        if d.preset == "custom":
            return d
        ref = _engine.apply_dram_preset(dict(tree), d.preset, core_ghz)
        explicit = tuple(sorted(k for k, v in tree.items() if k != "preset" and ref.get(k) != v))
        return dataclasses.replace(d, _overrides=explicit, _ghz=core_ghz)


# --------------------------------------------------------------------- coherence, noc
_C = _M["coherence"]
_NOC = _M["noc"]


@dataclass(frozen=True, repr=False)
class Coherence(Node):
    """Cache coherence of multithreaded runs on several cores (``mem.coherence``)."""

    protocol: str = fld(_C["protocol"], choices=("mesi", "moesi", "none"))
    dir_latency: int = fld(_C["dir_latency"], unit="cycles")
    directory_entries: int = fld(_C["directory_entries"], doc="0: unbounded")
    directory_assoc: int = fld(_C["directory_assoc"], min=1)


@dataclass(frozen=True, repr=False)
class Noc(Node):
    """The on-chip interconnect and L3 slices (``mem.noc``).

    >>> Noc(topology="mesh", mesh_columns=4, l3_slices=16, mc_placement="edges").topology
    'mesh'
    """

    topology: str = fld(_NOC["topology"], choices=("none", "crossbar", "ring", "mesh"))
    l3_slices: int = fld(_NOC["l3_slices"], doc="0: one per core")
    hop_latency: int = fld(_NOC["hop_latency"], unit="cycles")
    link_bytes: int = fld(_NOC["link_bytes"], unit="B")
    mesh_columns: int = fld(_NOC["mesh_columns"], doc="0: automatic")
    mc_placement: str = fld(_NOC["mc_placement"], choices=("none", "corners", "edges"))


# -------------------------------------------------------------------------- memory
@dataclass(frozen=True, repr=False)
class Memory(Node):
    """The CPU memory hierarchy (``mem.*``). ``l2`` and ``l3`` may be
    ``None`` (removed).

    >>> Memory(l3=None).l3 is None
    True
    """

    perfect: bool = fld(_M["perfect"], doc="every access hits with L1 latency")
    l1i: Cache = fld(_cache(_M["l1i"]))
    l1d: Cache = fld(_cache(_M["l1d"]))
    l2: Optional[Cache] = fld(_cache(_M["l2"]))
    l3: Optional[Cache] = fld(_cache(_M["l3"]))
    dram: Dram = fld(Dram._from_tree(_M["dram"]))
    phys_alloc: str = fld(_M["phys_alloc"], choices=("identity", "random_4k"))
    coherence: Coherence = fld(Coherence())
    noc: Noc = fld(Noc())

    def _normalize(self) -> None:
        for level in ("l1i", "l1d", "l2", "l3"):
            c = getattr(self, level)
            n = named(c, level)
            if n is not c:
                object.__setattr__(self, level, n)

    @classmethod
    def preset(cls, name: str, /, **changes: Any) -> "Memory":
        """The memory of CPU preset ``name`` (``__`` reaches nested fields)."""
        tree = _engine.cpu_tree(name)
        m = memory_from_tree(tree["mem"], float(tree["freq_ghz"]))
        return m.evolve(**changes) if changes else m


preset_constructor(Dram)


def memory_from_tree(tree: Mapping[str, Any], core_ghz: float, path: str = "mem") -> Memory:
    """A complete ``mem`` tree as :class:`Memory` (DRAM preset bookkeeping
    included)."""
    t = dict(tree)
    dram = t.pop("dram", None)
    m = Memory._from_tree(t, path)
    if dram is not None:
        m = dataclasses.replace(m, dram=Dram._loaded(dram, core_ghz, f"{path}.dram"))
    return m

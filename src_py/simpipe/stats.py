"""Statistics containers with attribute access and analysis helpers."""

from __future__ import annotations

import html
import json
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


class Record(dict):
    """A dict whose keys are also attributes (recursively)."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as e:
            raise AttributeError(name) from e

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value

    @classmethod
    def wrap(cls, v: Any) -> Any:
        """Convert nested dicts (and dicts in lists) to records."""
        if isinstance(v, dict):
            return cls({k: cls.wrap(x) for k, x in v.items()})
        if isinstance(v, list):
            return [cls.wrap(x) for x in v]
        return v

    def flat(self, prefix: str = "") -> Dict[str, float]:
        """Flatten numeric leaves into ``a.b.c`` keys (lists by ``name`` or index)."""
        out: Dict[str, float] = {}

        def walk(p: str, v: Any) -> None:
            if isinstance(v, bool):
                out[p] = float(v)
            elif isinstance(v, (int, float)):
                out[p] = float(v)
            elif isinstance(v, dict):
                for k, x in v.items():
                    if k in ("samples", "profile", "threads", "timeline", "meta", "pc_profile"):
                        continue
                    walk(f"{p}.{k}" if p else k, x)
            elif isinstance(v, list):
                for i, x in enumerate(v):
                    key = x.get("name", str(i)) if isinstance(x, dict) else str(i)
                    walk(f"{p}.{key}", x)

        walk(prefix, self)
        return out


class _EnergyMixin:
    """Helpers over the ``energy`` record (first-order energy model)."""

    def energy_breakdown(self) -> Dict[str, float]:
        """Total energy (J) of every component (``fetch``, ``rob``,
        ``fu.alu``, ``l1d``, ``dram``, ...), largest first."""
        comps = self.get("energy", {}).get("components", [])  # type: ignore[attr-defined]
        rows = {c["name"]: c["dynamic_j"] + c["static_j"] for c in comps}
        return dict(sorted(rows.items(), key=lambda kv: -kv[1]))

    def energy_share(self, name: str) -> float:
        """Fraction of the total energy spent in component ``name`` (and
        its per-core or per-instance variants ``name.N``)."""
        e = self.get("energy", {})  # type: ignore[attr-defined]
        total = e.get("total_j", 0.0)
        if not total:
            return 0.0
        part = sum(
            v for k, v in self.energy_breakdown().items() if k == name or k.startswith(name + ".")
        )
        return part / total


class Stats(_EnergyMixin, Record):
    """Results of a CPU simulation.

    Common fields: ``cycles``, ``insts``, ``ipc``, ``cores`` (per-core
    details incl. ``topdown``, ``bpred``, ``stalls``), ``caches``, ``dram``,
    ``samples`` (time series), ``profile`` (hot PCs) and ``energy`` (total
    energy, average power, energy per instruction, EDP and a per-component
    breakdown from the first-order energy model).
    """

    @classmethod
    def from_json(cls, text: str) -> "Stats":
        """Statistics from the engine's JSON (as written by ``--json``)."""
        return cls(Record.wrap(json.loads(text)))

    @classmethod
    def load(cls, path: Any) -> "Stats":
        """Statistics from a JSON file written by ``simpipe run --json``."""
        with open(path) as f:
            return cls.from_json(f.read())

    @property
    def core(self) -> Record:
        """Statistics of core 0."""
        return self["cores"][0]

    def cache(self, name: str) -> Optional[Record]:
        """Statistics of the cache named ``name`` exactly (with several
        cores, private caches are named ``l1d.0``, ``l1d.1``, ...)."""
        for c in self["caches"]:
            if c["name"] == name:
                return c
        return None

    def level_miss_rate(self, level: str) -> Optional[float]:
        """Miss rate of a cache level over all its instances: ``"l1d"``
        covers ``l1d`` (one core) or ``l1d.0``, ``l1d.1``, ... (one per
        core). ``None`` if the level does not exist."""
        acc = miss = 0
        found = False
        for c in self["caches"]:
            if c["name"] == level or c["name"].startswith(level + "."):
                found = True
                acc += c["accesses"]
                miss += c["misses"]
        if not found:
            return None
        return miss / acc if acc else 0.0

    def branch_mpki(self) -> float:
        """Branch mispredictions per 1000 instructions over all cores."""
        mp = sum(c["bpred"]["mispredicts"] for c in self["cores"])
        return mp * 1000.0 / self["insts"] if self["insts"] else 0.0

    def topdown(self, core: int = 0) -> Dict[str, float]:
        """Top-down level-1/2 fractions of issue slots."""
        td = self["cores"][core]["topdown"]
        slots = max(td["slots"], 1)
        return {k: td[k] / slots for k in ("retiring", "bad_speculation", "frontend_bound", "backend_memory", "backend_core")}

    def topdown_level2(self, core: int = 0) -> Dict[str, float]:
        """Top-down level-2 fractions of issue slots (out-of-order cores):
        backend memory by level (``memory_l1``, ``memory_l2``,
        ``memory_l3``, ``memory_dram``, ``memory_store``) and frontend
        latency / bandwidth. They sum to ``backend_memory`` and
        ``frontend_bound``."""
        td = self["cores"][core]["topdown"]
        slots = max(td["slots"], 1)
        keys = ("memory_l1", "memory_l2", "memory_l3", "memory_dram", "memory_store", "frontend_latency", "frontend_bandwidth")
        return {k: td.get(k, 0) / slots for k in keys}

    PROFILE_SORT_KEYS = ("cycles", "count", "stall", "misses", "l2_misses", "l3_misses", "mispredicts", "load_latency", "bad_spec")

    def profile_table(self, sort: str = "cycles", n: Optional[int] = None) -> List[Record]:
        """Per-PC profile entries (run with ``sim.profile = true``) sorted by
        a column, largest first: ``cycles`` (executions + head stall
        cycles), ``count``, ``stall``, ``misses`` (L1D), ``l2_misses``,
        ``l3_misses``, ``mispredicts``, ``load_latency`` (total) or
        ``bad_spec``. ``n`` keeps the first entries only."""
        def key(p: Record) -> float:
            if sort == "cycles":
                return p["count"] + p["stall_cycles"]
            if sort == "stall":
                return p["stall_cycles"]
            if sort == "misses":
                return p.get("l1d_misses", 0)
            if sort == "load_latency":
                return p.get("avg_load_latency", 0.0) * p.get("loads", 0)
            if sort == "bad_spec":
                return p.get("bad_spec_cycles", 0)
            return p.get(sort, 0)

        if sort not in self.PROFILE_SORT_KEYS:
            raise ValueError(f"unknown profile column {sort!r} (valid: {', '.join(self.PROFILE_SORT_KEYS)})")
        rows = sorted(self.get("profile", []), key=lambda p: (-key(p), p["pc"]))
        return rows if n is None else rows[:n]

    def summary(self) -> str:
        """One line: configuration, instructions, cycles, IPC, branch MPKI
        and the L1D miss rate."""
        parts = [
            f"{self['config_name']}: {self['insts']} insts, {self['cycles']} cycles, IPC {self['ipc']:.3f}",
            f"branch MPKI {self.branch_mpki():.2f}",
        ]
        l1d = self.level_miss_rate("l1d")
        if l1d is not None:
            parts.append(f"L1D miss {100 * l1d:.1f}%")
        e = self.get("energy") or {}
        if e.get("total_j"):
            parts.append(f"{e['avg_power_w']:.2f} W, {e['energy_per_inst_nj']:.3f} nJ/inst")
        return ", ".join(parts)

    def to_pandas_samples(self):
        """Time-series samples as a pandas DataFrame (requires pandas)."""
        import pandas as pd

        return pd.DataFrame(self["samples"])

    def plot_topdown(self, ax=None, core: int = 0):
        """Horizontal stacked bar of the top-down breakdown (requires matplotlib)."""
        import matplotlib.pyplot as plt

        fr = self.topdown(core)
        ax = ax or plt.gca()
        left = 0.0
        colors = ["#2ca02c", "#d62728", "#1f77b4", "#9467bd", "#ff7f0e"]
        for (k, v), col in zip(fr.items(), colors):
            ax.barh([0], [v], left=left, color=col, label=k)
            left += v
        ax.set_xlim(0, 1)
        ax.set_yticks([])
        ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize="small")
        ax.set_title(f"Top-down: {self['config_name']}")
        return ax

    def __repr__(self) -> str:
        return f"Stats({self.summary()})"

    def _repr_html_(self) -> str:
        """A compact HTML summary for notebooks: headline numbers, the
        top-down breakdown of core 0 and the cache miss rates."""
        rows: List[Tuple[str, str]] = [
            ("Configuration", str(self.get("config_name", ""))),
            ("Instructions", f"{self.get('insts', 0):,}"),
            ("Cycles", f"{self.get('cycles', 0):,}"),
            ("IPC", f"{self.get('ipc', 0.0):.3f}"),
            ("Branch MPKI", f"{self.branch_mpki():.2f}"),
        ]
        if self.get("exit_code") is not None:
            rows.append(("Exit code", str(self["exit_code"])))
        parts = [_html_table("simpipe CPU results", rows)]
        try:
            td = self.topdown()
        except (KeyError, IndexError, TypeError):
            td = {}
        if td:
            parts.append(_html_table("Top-down (core 0)", [(k.replace("_", " "), f"{100 * v:.1f}%") for k, v in td.items()], bars=list(td.values())))
        caches = [
            (str(c.get("name", "?")), f"{c.get('accesses', 0):,} accesses, {100 * c['misses'] / c['accesses']:.2f}% miss" if c.get("accesses") else "no accesses")
            for c in self.get("caches", [])
        ]
        if caches:
            parts.append(_html_table("Caches", caches))
        return _html_box(parts)


class GpuStats(_EnergyMixin, Record):
    """Results of a GPU kernel launch.

    Common fields: ``cycles``, ``thread_insts``, ``ipc`` (issue IPC),
    ``thread_ipc``, ``simd_efficiency``, ``issue_utilization``,
    ``coalescing_efficiency``, ``l1_hit_rate``, ``l1``, ``l2``, ``dram``,
    ``stalls`` and ``timeline``.

    Besides the launch totals it holds the kernel profile: ``pc_profile``
    (one entry per instruction: executions, active lanes, stalled issue
    slots by reason, global sectors and transactions, bank conflicts),
    ``flops`` (operations by precision), ``mem_bytes`` (bytes per memory
    level) and ``roofline``.

    ``energy`` holds the launch's energy estimate; its energy per
    instruction is per SG instruction.
    """

    @classmethod
    def from_json(cls, text: str) -> "GpuStats":
        """Statistics from the engine's JSON (as written by ``simpipe gpu --json``)."""
        return cls(Record.wrap(json.loads(text)))

    def hot_instructions(self, n: int = 10) -> List[Record]:
        """The ``n`` instructions that took the most issue slots (issued
        plus stalled), most expensive first; each entry gains ``slots``."""
        rows = []
        for p in self.get("pc_profile", []):
            st = p["stalls"]
            slots = p["execs"] + sum(st.values())
            if slots:
                r = Record(p)
                r["slots"] = slots
                rows.append(r)
        rows.sort(key=lambda r: (-r["slots"], r["pc"]))
        return rows[:n]

    def profile_table(self, n: int = 10) -> str:
        """Plain-text table of :meth:`hot_instructions`."""
        cols = ["line", "text", "slots", "execs", "scoreboard", "memory", "pipeline", "barrier", "sectors"]
        rows = []
        for r in self.hot_instructions(n):
            st = r["stalls"]
            rows.append({"line": r["line"], "text": r["text"], "slots": r["slots"], "execs": r["execs"],
                         "scoreboard": st["scoreboard"], "memory": st["memory"], "pipeline": st["pipeline"],
                         "barrier": st["barrier"], "sectors": r["sectors"]})
        return table(rows, cols)

    def bound(self) -> str:
        """``"memory"``, ``"compute"`` or ``"none"``, from the roofline."""
        return self.get("roofline", {}).get("bound", "none")

    def plot_roofline(self, ax=None):
        """Log-log roofline of the launch (requires matplotlib)."""
        import matplotlib.pyplot as plt

        r = self["roofline"]
        ax = ax or plt.gca()
        bw, peak = r["peak_dram_bytes_per_cycle"], r["peak_ops_per_cycle"]
        ridge = peak / bw if bw else 1.0
        ai = r["arithmetic_intensity"]
        lo = min(ridge / 100.0, ai / 4.0 if ai > 0 else ridge / 100.0)
        hi = max(ridge * 100.0, ai * 4.0)
        xs = [lo * (hi / lo) ** (i / 64) for i in range(65)]
        ax.loglog(xs, [min(x * bw, peak) for x in xs], color="0.4", label=f"roof ({r['class'] or 'ops'})")
        if ai > 0 and r["achieved_ops_per_cycle"] > 0:
            ax.loglog([ai], [r["achieved_ops_per_cycle"]], "o", label=f"{self.get('kernel', 'kernel')} ({r['bound']})")
        ax.set_xlabel("operations per DRAM byte")
        ax.set_ylabel("operations per cycle")
        ax.legend(fontsize="small")
        return ax

    def __repr__(self) -> str:
        cyc = self.get("cycles")
        ipc = self.get("ipc")
        return f"GpuStats(cycles={cyc}, ipc={ipc})"

    def _repr_html_(self) -> str:
        """A compact HTML summary for notebooks."""

        def pct(key: str) -> str:
            v = self.get(key)
            return f"{100 * v:.1f}%" if isinstance(v, (int, float)) else "-"

        def num(key: str, fmt: str = ",") -> str:
            v = self.get(key)
            return format(v, fmt) if isinstance(v, (int, float)) else "-"

        rows = [
            ("Kernel", str(self.get("kernel", ""))),
            ("Execution model", str(self.get("exec_model", ""))),
            ("Grid x WG", f"{self.get('grid', '')} x {self.get('block', '')}"),
            ("cycles", num("cycles")),
            ("Thread instructions", num("thread_insts")),
            ("Thread IPC", num("thread_ipc", ".2f")),
            ("Issue IPC", num("ipc", ".2f")),
            ("SIMD efficiency", pct("simd_efficiency")),
            ("Issue-slot utilization", pct("issue_utilization")),
            ("Coalescing efficiency", pct("coalescing_efficiency")),
            ("L1 hit rate", pct("l1_hit_rate")),
        ]
        return _html_box([_html_table("simpipe GPU launch", rows)])


def _html_table(title: str, rows: Sequence[Tuple[str, str]], bars: Optional[Sequence[float]] = None) -> str:
    """A two-column HTML table with escaped text, optionally with a bar per
    row showing a fraction."""
    out = [f'<table style="border-collapse:collapse;margin:4px 0"><caption style="text-align:left;font-weight:bold">{html.escape(title)}</caption>']
    for i, (k, v) in enumerate(rows):
        bar = ""
        if bars is not None:
            w = max(0.0, min(1.0, float(bars[i]))) * 120
            bar = f'<td><div style="width:{w:.0f}px;height:0.8em;background:#4a78b5"></div></td>'
        out.append(
            f'<tr><td style="padding:1px 12px 1px 0">{html.escape(k)}</td>'
            f'<td style="padding:1px 8px;text-align:right;font-family:monospace">{html.escape(v)}</td>{bar}</tr>'
        )
    out.append("</table>")
    return "".join(out)


def _html_box(parts: Sequence[str]) -> str:
    return '<div style="display:flex;flex-wrap:wrap;gap:24px;align-items:flex-start">' + "".join(parts) + "</div>"


def to_dataframe(rows: Iterable[Dict[str, Any]]):
    """Convert sweep rows to a pandas DataFrame (requires pandas)."""
    import pandas as pd

    return pd.DataFrame(list(rows))


def table(rows: List[Dict[str, Any]], columns: Optional[List[str]] = None) -> str:
    """Render rows as a plain-text table (no dependencies)."""
    if not rows:
        return ""
    cols = columns or list(rows[0].keys())

    def fmt(v: Any) -> str:
        if isinstance(v, float):
            return f"{v:.4g}"
        return str(v)

    widths = [max(len(c), *(len(fmt(r.get(c, ""))) for r in rows)) for c in cols]
    line = "  ".join(c.ljust(w) for c, w in zip(cols, widths))
    sep = "  ".join("-" * w for w in widths)
    body = "\n".join("  ".join(fmt(r.get(c, "")).ljust(w) for c, w in zip(cols, widths)) for r in rows)
    return f"{line}\n{sep}\n{body}"

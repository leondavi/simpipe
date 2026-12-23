"""Statistics containers with attribute access and analysis helpers."""

from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List, Optional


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
                    if k in ("samples", "profile", "threads", "timeline", "meta"):
                        continue
                    walk(f"{p}.{k}" if p else k, x)
            elif isinstance(v, list):
                for i, x in enumerate(v):
                    key = x.get("name", str(i)) if isinstance(x, dict) else str(i)
                    walk(f"{p}.{key}", x)

        walk(prefix, self)
        return out


class Stats(Record):
    """Results of a CPU simulation.

    Common fields: ``cycles``, ``insts``, ``ipc``, ``cores`` (per-core
    details incl. ``topdown``, ``bpred``, ``stalls``), ``caches``, ``dram``,
    ``samples`` (time series) and ``profile`` (hot PCs).
    """

    @classmethod
    def from_json(cls, text: str) -> "Stats":
        return cls(Record.wrap(json.loads(text)))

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

    def summary(self) -> str:
        parts = [
            f"{self['config_name']}: {self['insts']} insts, {self['cycles']} cycles, IPC {self['ipc']:.3f}",
            f"branch MPKI {self.branch_mpki():.2f}",
        ]
        l1d = self.level_miss_rate("l1d")
        if l1d is not None:
            parts.append(f"L1D miss {100 * l1d:.1f}%")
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


class GpuStats(Record):
    """Results of a GPU kernel launch."""

    @classmethod
    def from_json(cls, text: str) -> "GpuStats":
        return cls(Record.wrap(json.loads(text)))

    def __repr__(self) -> str:
        cyc = self.get("cycles")
        ipc = self.get("ipc")
        return f"GpuStats(cycles={cyc}, ipc={ipc})"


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

"""Multicore results: per-thread and per-core tables, coherence and
interconnect summaries, and core-count scaling sweeps.

The tables read the ``threading``, ``cores``, ``caches``, ``coherence`` and
``noc`` records of a multithreaded run (``sim.multithreaded``). They copy
every field a record holds, so fields that newer engines add appear as
extra columns::

    import simpipe as sp

    st = sp.run("par-matmul", "ooo-medium", args=["par-matmul", "4", "48"],
                cores=4, sim__multithreaded=True)
    print(st.cores_table())          # IPC, instructions, coherence misses
    print(st.threads_table())        # per software thread
    print(st.coherence_summary())

    res = sp.sweep_cores("par-matmul", cores=[1, 2, 4, 8], args=["{n}", "48"])
    print(res)                       # speedup and parallel efficiency
    print(res.amdahl())              # serial fraction fitted to the speedups

Every table is a :class:`Table`: a list of :class:`~simpipe.stats.Record`
rows that prints as plain text, renders as HTML in notebooks and converts
to a pandas DataFrame with :meth:`Table.to_pandas` (or ``frame=True``).
"""

from __future__ import annotations

import html
import math
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Union

from .config import Config
from .stats import Record, table

if TYPE_CHECKING:  # pragma: no cover
    from .arch._base import Arch

#: Arguments of a scaling run: a list (``"{n}"`` in an item becomes the
#: core count) or a function of the core count returning the list.
ArgsLike = Union[Sequence[str], Callable[[int], Sequence[str]], None]


class Table(list):
    """Rows of a multicore table: a list of records with the same columns.

    ``str(t)`` is a plain-text table, ``t._repr_html_()`` an HTML table for
    notebooks, :meth:`to_pandas` a DataFrame, and :meth:`column` one column
    as a list.
    """

    def __init__(self, rows: Iterable[Mapping[str, Any]] = (), title: str = ""):
        """A table of ``rows`` (mappings) with an optional ``title``."""
        super().__init__(Record(r) for r in rows)
        self.title = title

    @property
    def columns(self) -> List[str]:
        """Column names, in first-seen order over all rows."""
        cols: List[str] = []
        for r in self:
            for k in r:
                if k not in cols:
                    cols.append(k)
        return cols

    def column(self, name: str) -> List[Any]:
        """The values of column ``name`` (``None`` where a row lacks it)."""
        return [r.get(name) for r in self]

    def to_pandas(self) -> Any:
        """The rows as a pandas DataFrame (requires pandas)."""
        import pandas as pd

        return pd.DataFrame(list(self), columns=self.columns)

    def __str__(self) -> str:
        """Plain-text table (lists in cells are joined with commas)."""
        rows = [{k: _cell(v) for k, v in r.items()} for r in self]
        body = table(rows, self.columns) if rows else "(no rows)"
        return f"{self.title}\n{body}" if self.title else body

    def __repr__(self) -> str:
        return f"Table({self.title or 'untitled'}: {len(self)} rows x {len(self.columns)} columns)"

    def _repr_html_(self) -> str:
        """An HTML table with escaped cells."""
        cols = self.columns
        head = "".join(f'<th style="padding:2px 8px;text-align:right">{html.escape(c)}</th>' for c in cols)
        body = []
        for r in self:
            cells = "".join(
                f'<td style="padding:1px 8px;text-align:right;font-family:monospace">{html.escape(_cell(r.get(c, "")))}</td>' for c in cols
            )
            body.append(f"<tr>{cells}</tr>")
        cap = f'<caption style="text-align:left;font-weight:bold">{html.escape(self.title)}</caption>' if self.title else ""
        return f'<table style="border-collapse:collapse;margin:4px 0">{cap}<tr>{head}</tr>{"".join(body)}</table>'


class Summary(Record):
    """A summary record (a dict with attribute access) that prints as
    ``key: value`` lines and renders as an HTML table in notebooks."""

    def __str__(self) -> str:
        """``key: value`` lines (nested lists summarized)."""
        return "\n".join(f"{k}: {_cell(v)}" for k, v in self.items())

    def _repr_html_(self) -> str:
        """A two-column HTML table with escaped cells."""
        rows = "".join(
            f'<tr><td style="padding:1px 12px 1px 0">{html.escape(str(k))}</td>'
            f'<td style="padding:1px 8px;text-align:right;font-family:monospace">{html.escape(_cell(v))}</td></tr>'
            for k, v in self.items()
        )
        return f'<table style="border-collapse:collapse;margin:4px 0">{rows}</table>'


def _cell(v: Any) -> str:
    if isinstance(v, dict):
        # Records in a list: "line=0x1000c40 misses=26" (addresses in hex).
        return " ".join(f"{k}={x:#x}" if k == "line" and isinstance(x, int) else f"{k}={_cell(x)}" for k, x in v.items())
    if isinstance(v, (list, tuple)) and v and isinstance(v[0], dict):
        more = f"; +{len(v) - 4}" if len(v) > 4 else ""
        return "; ".join(_cell(x) for x in v[:4]) + more
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, (list, tuple)):
        return ",".join(_cell(x) for x in v) if len(v) <= 8 else ",".join(_cell(x) for x in v[:8]) + f",+{len(v) - 8}"
    if v is None:
        return "-"
    return str(v)


def _frame(t: Table, frame: bool) -> Any:
    return t.to_pandas() if frame else t


def _ratio(a: float, b: float) -> float:
    return a / b if b else 0.0


_STATES = ("running", "ready", "preempted", "futex", "join", "sleep")


def threads_table(stats: Mapping[str, Any], frame: bool = False) -> Any:
    """One row per software thread of a multithreaded run, in creation
    order: every field of the engine's per-thread record (``tid``,
    ``insts``, ``dispatches``, ``migrations``, ``preemptions``, ``yields``,
    ``futex_waits``, ``futex_timeouts``, ``futex_wait_cycles``, ``sleeps``,
    ``time``, ``created_cycle``, ``exit_cycle``, ``context_cycles``,
    ``history``, ``affinity``, ``exit_code``), plus:

    - ``share``: the thread's fraction of all instructions;
    - ``ipc``: its instructions per cycle while on a hardware context;
    - ``cores``: the cores it ran on, in first-use order;
    - ``running_cycles``, ``ready_cycles``, ``preempted_cycles``,
      ``futex_cycles``, ``join_cycles``, ``sleep_cycles`` and ``os_cycles``:
      its cycles by state (``time``), and ``blocked_cycles``, their futex,
      join and sleep part;
    - ``lifetime``: its cycles from creation to exit (or the end).

    Empty for runs without threads. ``frame=True`` returns a pandas
    DataFrame."""
    th = stats.get("threading") or {}
    total = stats.get("insts", 0) or sum(t.get("insts", 0) for t in th.get("threads", []))
    ncores = len(stats.get("cores", [])) or 1
    rows = []
    for t in th.get("threads", []):
        r = dict(t)
        r["share"] = _ratio(t.get("insts", 0), total)
        tm = t.get("time") or {}
        r["ipc"] = _ratio(t.get("insts", 0), tm.get("running", 0))
        ctxs = [h.get("ctx", 0) for h in t.get("history", [])]
        ctxs += [k for k, c in enumerate(t.get("context_cycles", [])) if c]
        seen: List[int] = []
        for c in ctxs:
            if c % ncores not in seen:
                seen.append(c % ncores)
        r["cores"] = seen
        for k in _STATES + ("os",):
            r[f"{k}_cycles"] = tm.get(k, 0)
        r["blocked_cycles"] = sum(tm.get(k, 0) for k in ("futex", "join", "sleep"))
        r["lifetime"] = sum(tm.get(k, 0) for k in _STATES)
        rows.append(r)
    return _frame(Table(rows, "threads"), frame)


def cores_table(stats: Mapping[str, Any], frame: bool = False) -> Any:
    """One row per core: ``core``, ``model``, ``ipc``, ``insts``,
    ``share`` (of all instructions), ``cycles``, ``l1d_miss_rate`` and
    ``l2_miss_rate`` (the core's private caches), ``coherence_misses``
    (multithreaded runs on several cores), ``context_insts`` (instructions
    of each of the core's hardware contexts, multithreaded runs) and
    ``hw_thread_insts`` (instructions of each hardware thread as the core
    counts them). ``frame=True`` returns a pandas DataFrame."""
    cores = stats.get("cores", [])
    n = len(cores)
    total = stats.get("insts", 0)
    caches = {c.get("name"): c for c in stats.get("caches", [])}
    coh = (stats.get("coherence") or {}).get("core_coherence_misses", [])
    ctx = (stats.get("threading") or {}).get("context_insts", [])
    rows = []
    for k, c in enumerate(cores):
        r: Dict[str, Any] = {
            "core": c.get("core", k),
            "model": c.get("model", ""),
            "ipc": c.get("ipc", 0.0),
            "insts": c.get("insts", 0),
            "share": _ratio(c.get("insts", 0), total),
            "cycles": c.get("cycles", 0),
        }
        for level in ("l1d", "l2"):
            cache = caches.get(level if n == 1 else f"{level}.{k}")
            if cache is not None:
                r[f"{level}_miss_rate"] = _ratio(cache.get("misses", 0), cache.get("accesses", 0))
        if k < len(coh):
            r["coherence_misses"] = coh[k]
        if ctx:
            r["context_insts"] = [ctx[i] for i in range(k, len(ctx), max(n, 1))]
        hw = c.get("threads", [])
        if hw:
            r["hw_thread_insts"] = [t.get("insts", 0) for t in hw]
        rows.append(r)
    return _frame(Table(rows, "cores"), frame)


def coherence_summary(stats: Mapping[str, Any]) -> Optional[Summary]:
    """The coherence counters of a multithreaded run on several cores, with
    rates per 1000 instructions (``coherence_mpki``, ``c2c_pki``,
    ``invalidations_pki``), the false-sharing fraction of the coherence
    misses, and ``false_sharing_lines`` as ``{"line": address, "misses":
    n}`` records, most first. ``None`` without coherence."""
    c = stats.get("coherence")
    if not c:
        return None
    insts = stats.get("insts", 0)
    out = Summary({k: v for k, v in c.items() if k not in ("false_sharing_lines",)})
    out["coherence_mpki"] = _ratio(1000.0 * c.get("coherence_misses", 0), insts)
    out["c2c_pki"] = _ratio(1000.0 * c.get("c2c_transfers", 0), insts)
    out["invalidations_pki"] = _ratio(1000.0 * c.get("invalidations", 0), insts)
    out["false_sharing_fraction"] = _ratio(c.get("false_sharing_misses", 0), c.get("coherence_misses", 0))
    out["false_sharing_lines"] = [Record(line=int(a), misses=int(m)) for a, m in c.get("false_sharing_lines", [])]
    return out


def noc_summary(stats: Mapping[str, Any], top: int = 4) -> Optional[Summary]:
    """The interconnect counters of a run with ``mem.noc.topology``, with
    averages per message (``avg_hops``, ``avg_latency``,
    ``avg_contention``), ``data_fraction`` (messages carrying a line),
    ``flits_per_kinst``, ``max_link_utilization`` (the busiest link's flits
    per cycle) and ``hot_links``, the ``top`` busiest links as ``{"link":
    index, "flits": n}`` records. ``None`` without an interconnect."""
    n = stats.get("noc")
    if not n:
        return None
    msgs = n.get("messages", 0)
    links = n.get("link_flits", [])
    out = Summary({k: v for k, v in n.items() if k != "link_flits"})
    out["avg_hops"] = _ratio(n.get("hops", 0), msgs)
    out["avg_latency"] = _ratio(n.get("latency_cycles", 0), msgs)
    out["avg_contention"] = _ratio(n.get("contention_cycles", 0), msgs)
    out["data_fraction"] = _ratio(n.get("data_messages", 0), msgs)
    out["flits_per_kinst"] = _ratio(1000.0 * n.get("flits", 0), stats.get("insts", 0))
    out["max_link_utilization"] = _ratio(max(links, default=0), stats.get("cycles", 0))
    hot = sorted(range(len(links)), key=lambda i: (-links[i], i))[: max(top, 0)]
    out["hot_links"] = [Record(link=i, flits=links[i]) for i in hot if links[i]]
    return out


class Scaling(Table):
    """Results of :func:`sweep_cores`: one row per core count with
    ``cores``, ``cycles`` (whole run), ``roi_cycles`` (the region of
    interest, when the program marks one), ``time`` (the cycles the
    speedup is computed from), ``speedup`` (over the first core count),
    ``efficiency`` (speedup x first count / cores), ``karp_flatt`` (the
    experimentally determined serial fraction, when the first count is 1),
    ``insts``, ``ipc``, ``coherence_misses``, ``c2c_transfers``,
    ``invalidations``, ``noc_messages``, ``noc_flits``, ``output`` and, with
    ``keep_stats``, ``stats``."""

    def amdahl(self) -> Summary:
        """Amdahl's law fitted to the speedups (least squares on 1 /
        speedup, assuming the first row is one core): ``serial_fraction``
        f, ``max_speedup`` 1 / f, the ``predicted`` speedup at each core
        count from S(n) = 1 / (f + (1 - f) / n), and ``rms_error``, the
        root-mean-square difference between predicted and measured
        speedups. A large error means the law does not describe the
        program: contention or communication that grows with the core
        count slows it down beyond any fixed serial fraction (f is then
        clamped to 1)."""
        num = den = 0.0
        for r in self:
            n, s = r["cores"], r["speedup"]
            if n > 1 and s > 0:
                x = 1.0 - 1.0 / n
                num += (1.0 / s - 1.0 / n) * x
                den += x * x
        f = min(max(num / den, 0.0), 1.0) if den else 0.0
        predicted = [1.0 / (f + (1.0 - f) / r["cores"]) for r in self]
        err = math.sqrt(sum((p - r["speedup"]) ** 2 for p, r in zip(predicted, self)) / max(len(self), 1))
        return Summary(
            serial_fraction=f,
            max_speedup=(1.0 / f) if f > 0 else float("inf"),
            predicted=predicted,
            rms_error=err,
        )

    def __str__(self) -> str:
        """The scaling table without the program output and statistics."""
        cols = [c for c in self.columns if c not in ("output", "stats")]
        rows = [{k: _cell(r.get(k)) for k in cols} for r in self]
        body = table(rows, cols) if rows else "(no rows)"
        return f"{self.title}\n{body}" if self.title else body


def _args_for(program: str, args: ArgsLike, n: int) -> List[str]:
    if args is None:
        rest: Sequence[str] = [str(n)]
    elif callable(args):
        rest = args(n)
    else:
        rest = [str(a).replace("{n}", str(n)) for a in args]
    return [Path(program).name] + [str(a) for a in rest]


def sweep_cores(
    program: Any,
    cores: Sequence[int] = (1, 2, 4, 8),
    config: Union[Config, str, Dict[str, Any], "Arch", None] = "ooo-medium",
    args: ArgsLike = None,
    region: str = "auto",
    jobs: Optional[int] = None,
    keep_stats: bool = False,
    params: Optional[Mapping[str, Any]] = None,
    **overrides: Any,
) -> Scaling:
    """Run a multithreaded program on each core count of ``cores`` and
    return its speedup and parallel efficiency over the first count
    (normally one core: speedup t1 / tn, efficiency speedup / n).

    Each run sets ``cores`` and ``sim.multithreaded = true`` on ``config``
    (a preset name, a :class:`~simpipe.config.Config`, a partial dict or a
    :class:`simpipe.arch.CpuArch`),
    then applies ``params`` (``{"mem.noc.topology": "mesh"}``) and keyword
    ``overrides`` (``mem__noc__topology="mesh"``). ``args`` are the
    program's arguments after its name: by default the core count (the
    thread count of the bundled ``par-*`` and ``mt-*`` programs); in a list,
    ``"{n}"`` stands for the core count; a function gets the core count.

    ``region`` chooses the cycles the speedup uses: ``"roi"`` the region of
    interest (the program's ``simpipe_roi`` markers), ``"program"`` the
    whole run, ``"auto"`` (default) the region when every run has one. The
    runs go in parallel on ``jobs`` host threads (default: one per core
    count, up to the host's CPUs); the results do not depend on it.

    >>> res = sweep_cores("par-matmul", [1, 2, 4], args=["{n}", "32"])  # doctest: +SKIP
    >>> [round(r.speedup, 2) for r in res]                               # doctest: +SKIP
    """
    from ._pool import Runs, pool_map
    from .sim import Simulator, _cfg

    if region not in ("auto", "roi", "program"):
        raise ValueError(f"region must be 'auto', 'roi' or 'program', not {region!r}")
    counts = [int(n) for n in cores]
    if not counts or min(counts) < 1:
        raise ValueError("cores must list positive core counts")
    if hasattr(config, "_full_tree"):  # a simpipe.arch architecture
        config = config.to_config()  # type: ignore[union-attr]
    base = _cfg(config, {**overrides, **{k.replace(".", "__"): v for k, v in (params or {}).items()}})
    kind = getattr(program, "kind", None)
    name = str(kind.get("path", "program")) if isinstance(kind, dict) else str(program) if isinstance(program, (str, Path)) else "program"

    runs = Runs()

    def one(n: int) -> Dict[str, Any]:
        cfg = base.copy()
        cfg.set("cores", n)
        cfg.set("sim.multithreaded", True)
        sim = Simulator(program, cfg, _args_for(name, args, n))
        st = runs.run(sim)
        coh = st.get("coherence") or {}
        noc = st.get("noc") or {}
        roi = st.get("roi")
        row: Dict[str, Any] = {
            "cores": n,
            "cycles": st["cycles"],
            "roi_cycles": roi["cycles"] if roi else None,
            "insts": st["insts"],
            "ipc": st["ipc"],
            "coherence_misses": coh.get("coherence_misses", 0),
            "c2c_transfers": coh.get("c2c_transfers", 0),
            "invalidations": coh.get("invalidations", 0),
            "noc_messages": noc.get("messages", 0),
            "noc_flits": noc.get("flits", 0),
            "exit_code": st.get("exit_code"),
            "output": sim.output,
        }
        if keep_stats:
            row["stats"] = st
        return row

    workers = jobs or min(len(counts), os.cpu_count() or 4) or 1
    if workers <= 1:
        rows = [one(n) for n in counts]
    else:
        rows = pool_map(one, counts, workers, runs)
    use_roi = region == "roi" or (region == "auto" and all(r["roi_cycles"] for r in rows))
    if region == "roi" and not all(r["roi_cycles"] for r in rows):
        raise ValueError("region='roi': a run has no region of interest (the program needs simpipe_roi markers)")
    for r in rows:
        r["time"] = r["roi_cycles"] if use_roi else r["cycles"]
    t0, n0 = rows[0]["time"], rows[0]["cores"]
    for r in rows:
        # Over the first core count (normally one core).
        s = _ratio(t0, r["time"])
        n = r["cores"]
        r["speedup"] = s
        r["efficiency"] = _ratio(s * n0, n)
        r["karp_flatt"] = (1.0 / s - 1.0 / n) / (1.0 - 1.0 / n) if n0 == 1 and n > 1 and s > 0 else None
    order = ["cores", "cycles", "roi_cycles", "time", "speedup", "efficiency", "karp_flatt", "insts", "ipc",
             "coherence_misses", "c2c_transfers", "invalidations", "noc_messages", "noc_flits", "exit_code", "output"]
    if keep_stats:
        order.append("stats")
    region_name = "region of interest" if use_roi else "whole program"
    return Scaling(({k: r[k] for k in order} for r in rows), f"{name}: scaling ({region_name} cycles)")

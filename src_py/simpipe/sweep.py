"""Design-space exploration: parallel parameter sweeps.

The engine releases the GIL while simulating, so sweeps run truly in
parallel on a thread pool::

    rows = sweep("prog.elf", "ooo-medium",
                 {"ooo.rob_size": [64, 128, 256], "bpred.kind": ["gshare", "tage"]})
    print(table(rows, ["ooo.rob_size", "bpred.kind", "ipc"]))
"""

from __future__ import annotations

import itertools
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from ._pool import Runs, pool_map
from ._text import read_bytes
from .config import Config, _kind_first
from .sim import ProgramLike, Simulator, _argv, _named
from .stats import Stats

if TYPE_CHECKING:  # pragma: no cover
    from .arch._base import Arch

Metric = Union[str, Callable[[Stats], Any]]

DEFAULT_METRICS: Dict[str, Metric] = {
    "cycles": "cycles",
    "insts": "insts",
    "ipc": "ipc",
    # Over all cores (every core's branches, every private L1D and L2), so
    # multi-core points match the CLI's `simpipe sweep` columns.
    "branch_mpki": lambda s: s.branch_mpki(),
    "l1d_miss_rate": lambda s: s.level_miss_rate("l1d") or 0.0,
    "l2_miss_rate": lambda s: s.level_miss_rate("l2") or 0.0,
}


def grid(params: Mapping[str, Sequence[Any]]) -> List[Dict[str, Any]]:
    """Cartesian product of parameter values (each a list of values; a
    single string is refused, as it would be split into characters)."""
    keys = list(params)
    for k in keys:
        if isinstance(params[k], (str, bytes)):
            raise TypeError(f"sweep values of {k!r} must be a list, not a string: {[params[k]]!r}?")
    return [dict(zip(keys, combo)) for combo in itertools.product(*(params[k] for k in keys))]


def _metric(stats: Stats, m: Metric) -> Any:
    if callable(m):
        return m(stats)
    v: Any = stats
    for part in m.split("."):
        v = v[int(part)] if isinstance(v, list) else v[part]
    return v


def sweep(
    program: ProgramLike,
    config: Union[Config, str, Dict[str, Any], "Arch", None],
    params: Union[Mapping[str, Sequence[Any]], Iterable[Mapping[str, Any]]],
    metrics: Optional[Mapping[str, Metric]] = None,
    jobs: Optional[int] = None,
    keep_stats: bool = False,
    args: Sequence[str] = (),
    on_result: Optional[Callable[[Dict[str, Any]], None]] = None,
    stdin: Union[bytes, str, None] = None,
    env: Union[Dict[str, str], Sequence[str], None] = None,
    files: Optional[Dict[str, Union[bytes, str, Path]]] = None,
    out_dir: Union[str, Path, None] = None,
) -> List[Dict[str, Any]]:
    """Run ``program`` for every parameter point and collect metrics.

    ``params`` is either ``{"path": [values...]}`` (cartesian product) or an
    explicit list of ``{"path": value}`` points. Each row contains the
    parameters, the requested metrics (default: cycles, insts, IPC, branch
    MPKI, L1D/L2 miss rates), ``error`` (if the run failed) and optionally the
    full ``stats``. ``args``, ``stdin``, ``env`` and ``files`` are given to
    every run, as in :func:`simpipe.run`. With ``out_dir``, the files each
    run created or changed are written under ``out_dir/<i>``, ``i`` being the
    point's index in the returned list.

    ``config`` may also be a :mod:`simpipe.arch` architecture; its points
    then use the architecture's field paths (``"core.rob_size"``) with the
    fields' units (``"1MiB"``), as :meth:`simpipe.arch.CpuArch.sweep`.
    """
    points = grid(params) if isinstance(params, Mapping) else [dict(p) for p in params]
    args = _argv(args)
    return _run_points(program, points, _config_maker(config), metrics, jobs, keep_stats, args, on_result,
                       stdin, env, files, out_dir)


def _config_maker(
    config: Any, sim: Optional[Mapping[str, Any]] = None, overrides: Optional[Mapping[str, Any]] = None
) -> Callable[[Dict[str, Any]], Config]:
    """A function from a sweep point to the point's configuration
    (``overrides``: config paths set on every point of an architecture)."""
    if isinstance(config, str):
        config = _named(config)  # a preset name, or an architecture's
    if hasattr(config, "_full_tree") and hasattr(config, "evolve"):
        arch = config

        def from_arch(point: Dict[str, Any]) -> Config:
            return arch_point(arch, point, sim, overrides)

        return from_arch
    base = config if isinstance(config, Config) else Config.preset(config) if isinstance(config, str) else Config.from_dict(config or {})

    def from_config(point: Dict[str, Any]) -> Config:
        return base.copy().update(point)

    return from_config


def arch_point(
    arch: Any,
    point: Mapping[str, Any],
    sim: Optional[Mapping[str, Any]] = None,
    overrides: Optional[Mapping[str, Any]] = None,
) -> Config:
    """The configuration of sweep ``point`` on architecture ``arch``: keys
    that start with a field of the architecture change it through
    ``evolve`` (``"core.rob_size"``); other keys are config paths set on the
    resulting configuration (``"sim.profile"``), after the ``overrides``
    common to every point (``{"sim__multithreaded": True}``)."""
    fields = set(getattr(arch, "__dataclass_fields__", {}))
    changes = {k.replace(".", "__"): v for k, v in point.items() if k.split(".")[0] in fields}
    a = arch.evolve(**changes) if changes else arch
    cfg: Config = a.to_config()
    for k, v in (sim or {}).items():
        if v is not None:
            cfg.set(f"sim.{k}", v)
    # The common overrides and the point's config paths apply together, a
    # prefetcher's kind first (as `simpipe sweep -s ... --param ...`).
    sets = [(k.replace("__", "."), v) for k, v in (overrides or {}).items()]
    sets += [(k, v) for k, v in point.items() if k.split(".")[0] not in fields]
    for k, v in _kind_first(sets):
        cfg.set(k, v)
    return cfg


def _run_points(
    program: ProgramLike,
    points: List[Dict[str, Any]],
    make_config: Callable[[Dict[str, Any]], Config],
    metrics: Optional[Mapping[str, Metric]],
    jobs: Optional[int],
    keep_stats: bool,
    args: Sequence[str],
    on_result: Optional[Callable[[Dict[str, Any]], None]],
    stdin: Union[bytes, str, None],
    env: Union[Dict[str, str], Sequence[str], None],
    files: Optional[Dict[str, Union[bytes, str, Path]]],
    out_dir: Union[str, Path, None],
    sim_kw: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    metrics = dict(metrics or DEFAULT_METRICS)
    jobs = jobs or min(len(points), os.cpu_count() or 4) or 1
    # Host files are read once, not once per point.
    if files is not None:
        files = {g: bytes(v) if isinstance(v, (bytes, bytearray)) else read_bytes(v) for g, v in files.items()}
    extra = dict(sim_kw or {})
    runs = Runs()

    def one(indexed: Tuple[int, Dict[str, Any]]) -> Dict[str, Any]:
        i, point = indexed
        row: Dict[str, Any] = dict(point)
        try:
            cfg = make_config(point)
            sim = Simulator(program, cfg, args, stdin=stdin, env=env, files=files, **extra)
            st = runs.run(sim)
            if out_dir is not None:
                sim.write_files(Path(out_dir) / str(i))
            for name, m in metrics.items():
                row[name] = _metric(st, m)
            row["error"] = None
            if keep_stats:
                row["stats"] = st
        except Exception as e:  # noqa: BLE001 - report per-point failures
            row["error"] = str(e)
        if on_result:
            on_result(row)
        return row

    if jobs <= 1:
        return [one(p) for p in enumerate(points)]
    return pool_map(one, enumerate(points), jobs, runs)


def compare(program: ProgramLike, configs: Mapping[str, Union[Config, str, "Arch"]], jobs: Optional[int] = None, **kw: Any) -> List[Dict[str, Any]]:
    """Run the same program on several named configurations (a
    :class:`Config`, a preset or architecture name, a partial dict or a
    :mod:`simpipe.arch` architecture each), at most ``jobs`` at once
    (default: one per CPU)."""
    names = list(configs)
    runs = Runs()

    def one(name: str) -> Dict[str, Any]:
        c = configs[name]
        # An architecture as is: its in-memory component classes come along.
        st = runs.run(Simulator(program, c, **kw))
        return {"config": name, **{k: _metric(st, m) for k, m in DEFAULT_METRICS.items()}, "stats": st}

    return pool_map(one, names, jobs or min(len(names), os.cpu_count() or 4) or 1, runs)

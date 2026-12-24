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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from .config import Config
from .sim import ProgramLike, Simulator
from .stats import Stats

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
    """Cartesian product of parameter values."""
    keys = list(params)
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
    config: Union[Config, str, Dict[str, Any], None],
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
    """
    points = grid(params) if isinstance(params, Mapping) else [dict(p) for p in params]
    base = config if isinstance(config, Config) else Config.preset(config) if isinstance(config, str) else Config.from_dict(config or {})
    metrics = dict(metrics or DEFAULT_METRICS)
    jobs = jobs or min(len(points), os.cpu_count() or 4) or 1
    # Host files are read once, not once per point.
    if files is not None:
        files = {g: bytes(v) if isinstance(v, (bytes, bytearray)) else Path(v).read_bytes() for g, v in files.items()}

    def one(indexed: Tuple[int, Dict[str, Any]]) -> Dict[str, Any]:
        i, point = indexed
        row: Dict[str, Any] = dict(point)
        try:
            cfg = base.copy().update(point)
            sim = Simulator(program, cfg, args, stdin=stdin, env=env, files=files)
            st = sim.run()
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
    with ThreadPoolExecutor(max_workers=jobs) as ex:
        return list(ex.map(one, enumerate(points)))


def compare(program: ProgramLike, configs: Mapping[str, Union[Config, str]], jobs: Optional[int] = None, **kw: Any) -> List[Dict[str, Any]]:
    """Run the same program on several named configurations."""
    names = list(configs)

    def one(name: str) -> Dict[str, Any]:
        st = Simulator(program, configs[name], **kw).run()
        return {"config": name, **{k: _metric(st, m) for k, m in DEFAULT_METRICS.items()}, "stats": st}

    with ThreadPoolExecutor(max_workers=jobs or max(len(names), 1)) as ex:
        return list(ex.map(one, names))

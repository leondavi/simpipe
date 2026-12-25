"""The parameters of the original simpipe (v1) on the new engine.

simpipe v1 was a Python model of a multithreaded in-order pipeline that
replays gem5 traces, by David Leon and Yossi Eni; its sources are at
https://github.com/leondavi/legacy_simpipe. This module maps its
parameters (``Definitions.py``) onto the in-order multithreaded core of the
``simpipe-mt`` preset, so v1 experiments run at native speed. The mapping
and the regression are implemented in the engine (``simpipe legacy`` on the
command line gives the same results)::

    from simpipe import legacy
    trace = "examples/legacy/traces/histtab_tid_0_ctr_0.csv"
    stats = legacy.run(trace, NUM_THREADS=4, ISSUE_POLICY="EVENT", NUM_STAGES=4)
    rows = legacy.regression(trace)        # the original permutations (RGR)
    cfg = legacy.to_config(NUM_THREADS=2)  # the translated Config

Parameter names are case-insensitive and ``NUM_THREAD`` is accepted for
``NUM_THREADS``; unknown names raise :class:`KeyError`, invalid values
:class:`ValueError`. A trace path that does not exist is looked up among
the bundled examples.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from . import _core
from .config import Config
from .stats import Stats

#: The v1 parameters: ``name``, ``aliases``, ``default``, accepted
#: ``values``, the configuration keys it sets (``maps_to``) and ``about``.
PARAMS: List[Dict[str, Any]] = json.loads(_core.legacy_params())

#: Defaults of the original ``Definitions.py``.
DEFAULTS: Dict[str, Any] = {p["name"]: p["default"] for p in PARAMS}

#: The original regression permutations (324 points).
RGR: List[Tuple[str, List[Any]]] = [(k, list(v)) for k, v in json.loads(_core.legacy_rgr())]


def _plain(value: Any) -> Any:
    """JSON form of values ``json`` does not know (numpy scalars, paths)."""
    item = getattr(value, "item", None)
    return item() if callable(item) else str(value)


def _values(values: Any) -> List[Any]:
    """The values of a permutation axis: a sequence, or one value."""
    if isinstance(values, (str, bytes)) or not hasattr(values, "__iter__"):
        return [values]
    return list(values)


def _dumps(value: Any) -> str:
    return json.dumps(value, default=_plain)


def to_config(**params: Any) -> Config:
    """Translate v1 parameters into a :class:`Config` (``simpipe-mt`` with
    the parameters applied)."""
    return Config(json.loads(_core.legacy_config(_dumps(params))))


def run(trace: Union[str, Path], max_insts: int = 0, **params: Any) -> Stats:
    """Replay a gem5 trace (a CSV file, or a directory of
    ``histtab_tid_*.csv``) with v1-style parameters. ``max_insts`` limits
    each thread's instructions (0: the whole trace)."""
    return Stats.from_json(_core.legacy_run(str(trace), _dumps(params), int(max_insts)))


def regression(
    trace: Union[str, Path],
    rgr: Sequence[Tuple[str, Any]] = RGR,
    max_insts: int = 0,
    jobs: Optional[int] = None,
    **params: Any,
) -> List[Dict[str, Any]]:
    """Run every point of the permutations ``rgr`` and return rows like the
    old regression CSV.

    ``rgr`` is ``[(name, [values])]``, the first parameter varying slowest;
    a single value instead of a list fixes that parameter. Each row holds
    the point's values, then ``IPC`` (3 decimals), ``TICKS``,
    ``COMMITTED_INSTS`` and ``MISPREDICTS``. Keyword ``params`` apply to
    every point. The points run in parallel on ``jobs`` threads (default:
    all CPUs); the rows do not depend on it."""
    axes = [[name, _values(values)] for name, values in rgr]
    text = _core.legacy_regression(str(trace), _dumps(axes), _dumps(params), int(max_insts), int(jobs or 0))
    rows: List[Dict[str, Any]] = json.loads(text)
    return rows

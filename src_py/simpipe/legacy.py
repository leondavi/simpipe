"""Compatibility with the original Python simpipe (v1).

The original model is kept verbatim under ``src_py/legacy`` for reference.
This module maps its parameters (``Definitions.py``) onto the new engine's
in-order multithreaded pipeline so old experiments can be reproduced at
native speed::

    from simpipe import legacy
    stats = legacy.run("data/histtab_tid_0_ctr_0.csv",
                       NUM_THREADS=4, ISSUE_POLICY="EVENT", NUM_STAGES=4)
    rows = legacy.regression("data/histtab_tid_0_ctr_0.csv", legacy.RGR)
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

from .config import Config
from .sim import run_trace
from .stats import Stats
from .sweep import grid

# Defaults of the original Definitions.py
DEFAULTS: Dict[str, Any] = {
    "NUM_THREADS": 4,
    "NUM_STAGES": 4,
    "SPECULATIVE": True,
    "ISSUE_POLICY": "EVENT",
    "PREFETCH_DELAY": 2,
    "FETCH_SIZE": 4,
    "IQ_SIZE": 8,
    "FORWARD_EN": False,
    "BP_EN": False,
    "BTB_TABLE_SIZE": 32,
}

# The original regression permutations.
RGR: List[Tuple[str, List[Any]]] = [
    ("NUM_THREADS", [1, 2, 4]),
    ("ISSUE_POLICY", ["RR", "EVENT", "COARSE"]),
    ("SPECULATIVE", [False, True]),
    ("NUM_STAGES", [3, 4, 5]),
    ("PREFETCH_DELAY", [2, 3, 4]),
    ("FORWARD_EN", [True, False]),
]

_POLICY = {"RR": "rr", "EVENT": "event", "EVENT_AE": "event", "COARSE": "coarse", "RR_ANOMALY_PERSISTENT": "rr", "ICOUNT": "icount"}


def to_config(**params: Any) -> Config:
    """Translate v1 parameters into a :class:`Config`."""
    p = dict(DEFAULTS)
    for k, v in params.items():
        key = "NUM_THREADS" if k == "NUM_THREAD" else k
        if key not in DEFAULTS:
            raise KeyError(f"unknown legacy parameter {k!r}; known: {sorted(DEFAULTS)}")
        p[key] = v
    cfg = Config.preset("simpipe-mt")
    cfg["inorder.threads"] = int(p["NUM_THREADS"])
    cfg["inorder.execute_stages"] = int(p["NUM_STAGES"])
    cfg["inorder.thread_policy"] = _POLICY[str(p["ISSUE_POLICY"]).upper()]
    cfg["inorder.fetch_delay"] = int(p["PREFETCH_DELAY"])
    cfg["inorder.fetch_width"] = int(p["FETCH_SIZE"])
    cfg["inorder.fetch_queue"] = max(int(p["IQ_SIZE"]), int(p["FETCH_SIZE"]))
    cfg["inorder.forwarding"] = bool(p["FORWARD_EN"])
    bp = bool(p["BP_EN"])
    cfg["inorder.branch_prediction"] = bp
    if bp:
        cfg["bpred.kind"] = "bimodal"
        cfg["bpred.btb_entries"] = int(p["BTB_TABLE_SIZE"])
    # SPECULATIVE=False in v1 stalled issue until branches resolved: model as
    # resolving branches at the end of the pipe.
    cfg["inorder.branch_resolve_stage"] = int(p["NUM_STAGES"]) - 1 if not p["SPECULATIVE"] else 1
    return cfg


def run(trace: str, max_insts: int = 0, **params: Any) -> Stats:
    """Run a gem5 trace with v1-style parameters."""
    return run_trace(trace, to_config(**params), max_insts=max_insts)


def regression(trace: str, rgr: Sequence[Tuple[str, Sequence[Any]]] = RGR, max_insts: int = 0) -> List[Dict[str, Any]]:
    """Run the v1 regression permutations; returns rows like the old CSV."""
    rows = []
    for point in grid(dict(rgr)):
        st = run(trace, max_insts=max_insts, **point)
        c = st.core
        rows.append(
            {
                **point,
                "IPC": round(st["ipc"], 3),
                "TICKS": st["cycles"],
                "COMMITTED_INSTS": st["insts"],
                "MISPREDICTS": c["bpred"]["mispredicts"],
            }
        )
    return rows

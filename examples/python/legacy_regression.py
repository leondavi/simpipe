"""Reproduce the original simpipe (v1) regression on a gem5 trace.

    python examples/python/legacy_regression.py [trace.csv]
"""
import sys
from pathlib import Path

import simpipe as sp
from simpipe import legacy

root = Path(__file__).resolve().parents[2]
trace = sys.argv[1] if len(sys.argv) > 1 else str(root / "data" / "histtab_tid_0_ctr_0.csv")
rows = legacy.regression(trace, [("NUM_THREADS", [1, 2, 4]), ("ISSUE_POLICY", ["RR", "EVENT", "COARSE"]), ("FORWARD_EN", [False, True])])
print(sp.table(rows))

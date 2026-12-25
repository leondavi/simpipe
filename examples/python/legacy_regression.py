"""Reproduce an original simpipe (v1) regression on a gem5 trace.

    python examples/python/legacy_regression.py [trace.csv]

The same from the command line, with no Python needed:

    simpipe legacy regression examples/legacy/traces/histtab_tid_0_ctr_0.csv \\
        -P NUM_THREADS=1,2,4 -P ISSUE_POLICY=RR,EVENT,COARSE -P FORWARD_EN=false,true

The v1 model's sources are at https://github.com/leondavi/legacy_simpipe.
"""
import sys
from pathlib import Path

import simpipe as sp
from simpipe import legacy

root = Path(__file__).resolve().parents[2]
trace = sys.argv[1] if len(sys.argv) > 1 else str(root / "examples" / "legacy" / "traces" / "histtab_tid_0_ctr_0.csv")
rgr = [("NUM_THREADS", [1, 2, 4]), ("ISSUE_POLICY", ["RR", "EVENT", "COARSE"]), ("FORWARD_EN", [False, True])]
rows = legacy.regression(trace, rgr)  # all points in parallel, rows in a fixed order
print(sp.table(rows))

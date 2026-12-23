"""Design-space exploration: ROB size x branch predictor, in parallel.

    python examples/python/rob_sweep.py [program]

Prints a table and, if matplotlib is installed, saves rob_sweep.png.
"""
import sys
from pathlib import Path

import simpipe as sp

root = Path(__file__).resolve().parents[2]
program = sys.argv[1] if len(sys.argv) > 1 else str(root / "examples" / "riscv" / "mlp.s")

rows = sp.sweep(
    program,
    "ooo-medium",
    {"ooo.rob_size": [32, 64, 128, 256, 512], "bpred.kind": ["gshare", "tage"]},
)
print(sp.table(rows, ["ooo.rob_size", "bpred.kind", "ipc", "branch_mpki", "l1d_miss_rate"]))

try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    sys.exit(0)
for kind in ["gshare", "tage"]:
    pts = [(r["ooo.rob_size"], r["ipc"]) for r in rows if r["bpred.kind"] == kind]
    plt.plot(*zip(*pts), marker="o", label=kind)
plt.xscale("log", base=2)
plt.xlabel("ROB entries")
plt.ylabel("IPC")
plt.legend()
plt.title(Path(program).name)
plt.savefig("rob_sweep.png", dpi=150, bbox_inches="tight")
print("saved rob_sweep.png")

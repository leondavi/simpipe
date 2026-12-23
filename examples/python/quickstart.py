"""Quick start: simulate a program on several cores and compare them.

    python examples/python/quickstart.py [program]

Defaults to the built-in ILP demo (examples/riscv/dep_chain.s).
"""
import sys
from pathlib import Path

import simpipe as sp

root = Path(__file__).resolve().parents[2]
program = sys.argv[1] if len(sys.argv) > 1 else str(root / "examples" / "riscv" / "dep_chain.s")

rows = []
for preset in ["inorder-scalar", "inorder-dual", "ooo-small", "ooo-medium", "ooo-large"]:
    st = sp.run(program, preset)
    td = st.topdown()
    rows.append({
        "preset": preset,
        "IPC": st.ipc,
        "cycles": st.cycles,
        "MPKI": st.core.branch_mpki,
        "retiring": td["retiring"],
        "frontend": td["frontend_bound"],
        "backend": td["backend_memory"] + td["backend_core"],
    })
print(sp.table(rows))

"""GPU research example: SAXPY and the effect of the sub-group (SG) scheduling policy.

    python examples/python/gpu_saxpy.py
"""
from pathlib import Path

import simpipe as sp
from simpipe import gpu

root = Path(__file__).resolve().parents[2]
kernel = gpu.Kernel.from_file(str(root / "examples" / "gpu" / "saxpy.simt"))
print(kernel.disasm())

n = 1 << 16
rows = []
for policy in ["lrr", "gto", "two_level"]:
    dev = gpu.Device("edu-small", scheduler=policy)
    x = dev.array([float(i) for i in range(n)], "f32")
    y = dev.array([1.0] * n, "f32")
    # Parameter order follows the kernel header comment in saxpy.simt.
    st = dev.launch(kernel, grid=n // 256, block=256, args=[n, 2.0, x, y])
    out = y.read(4, numpy=False)
    assert out == [1.0, 3.0, 5.0, 7.0], out
    rows.append({"scheduler": policy, "cycles": st["cycles"], "ipc": st.get("ipc")})
print(sp.table(rows))

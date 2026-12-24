"""GPU research example: one kernel under the SIMT, ITS and MIMD execution models.

    python examples/python/gpu_exec_models.py [k] [stride]

Two kernels show the two sides of the SIMD-vs-MIMD trade-off:

* a k-way divergent kernel (lane l runs only path l % k): SIMT and ITS issue
  every path once per Sub-Group (SG), at a cost of about the sum of the
  paths; MIMD threads only run their own path (cost ~ the longest path);
* a strided copy: a SIMT SG coalesces a unit-stride access into a few
  sectors, while MIMD threads make one request each, unless the coalescing
  window merges requests of neighbouring cores again.

The same comparison for any kernel is available from the command line:

    simpipe gpu examples/gpu/divergence_demo.simt --grid 2 --wg 128 \\
        --buffer u32:256:zero --model all
"""
import sys

import simpipe as sp
from simpipe import gpu

K = int(sys.argv[1]) if len(sys.argv) > 1 else 4
STRIDE = int(sys.argv[2]) if len(sys.argv) > 2 else 1
BODY = 64


def divergent_kernel(k: int, body: int) -> gpu.Kernel:
    lines = [".kernel kway", "ld.param r0, [0]", "mov r1, %laneid", f"rem.u32 r2, r1, {k}"]
    for p in range(k):
        lines += [f"setp.ne.u32 p0, r2, {p}", f"@p0 bra SKIP{p}"]
        lines += [f"add r{10 + i % 8}, r{10 + i % 8}, {p + 1}" for i in range(body)]
        lines.append(f"SKIP{p}:")
    lines += ["mov r3, 0"] + [f"add r3, r3, r{r}" for r in range(10, 18)]
    lines += ["mov r4, %tid.x", "shl r4, r4, 2", "add r4, r4, r0", "st.global.u32 [r4], r3"]
    return gpu.Kernel("\n".join(lines))


STRIDED = gpu.Kernel(
    """
    .kernel strided
    ld.param r0, [0]
    ld.param r1, [1]
    ld.param r2, [2]
    mov r3, %ctaid.x
    mov r4, %ntid.x
    mov r5, %tid.x
    mad.lo.u32 r6, r3, r4, r5
    mul.lo.u32 r7, r6, r2
    shl r7, r7, 2
    add r7, r7, r0
    ld.global.u32 r8, [r7]
    shl r9, r6, 2
    add r9, r9, r1
    st.global.u32 [r9], r8
    """
)

MODELS = [
    ("simt", {}),
    ("its", {"exec_model": "its"}),
    ("mimd", {"exec_model": "mimd"}),
    ("mimd+window", {"exec_model": "mimd", "mimd__coalesce_window": 4}),
]


def row(name: str, st) -> dict:
    mimd = st["exec_model"] == "mimd"
    return {
        "model": name,
        "cycles": st["cycles"],
        "issue slots": st["warp_insts"],
        "thread IPC": round(st["thread_ipc"], 2),
        "SIMD eff / core util": f"{100 * (st['issue_utilization'] if mimd else st['simd_efficiency']):.1f}%",
        "divergent br": st["divergent_branches"],
        "reconv": st["reconvergences"],
        "load trans": st["global_load_transactions"],
        "coalescing": f"{100 * st['coalescing_efficiency']:.1f}%",
        "merged": st["coalesce_merges"],
    }


def divergence() -> None:
    k = divergent_kernel(K, BODY)
    rows, results = [], []
    for name, overrides in MODELS[:3]:
        dev = gpu.Device("edu-small", num_sms=1, **overrides)
        out = dev.zeros(32, "u32")
        st = dev.launch(k, grid=1, block=32, args=[out])
        results.append(out.read(numpy=False))
        rows.append(row(name, st))
    assert all(r == results[0] for r in results), "results differ between models"
    print(f"\n{K}-way divergence, {BODY} instructions per path, one SG:")
    print(sp.table(rows))


def strided() -> None:
    n = 4096
    rows, results = [], []
    for name, overrides in MODELS:
        dev = gpu.Device("edu-small", **overrides)
        src = dev.array(list(range(n * STRIDE)), "u32")
        dst = dev.zeros(n, "u32")
        st = dev.launch(STRIDED, grid=n // 256, block=256, args=[src, dst, STRIDE])
        results.append(dst.read(numpy=False))
        rows.append(row(name, st))
    assert all(r == results[0] for r in results), "results differ between models"
    print(f"\nCopy with stride {STRIDE} ({n} threads):")
    print(sp.table(rows))


if __name__ == "__main__":
    divergence()
    strided()

#!/usr/bin/env python3
"""Run the third-party GPU benchmarks and verify their results.

Each benchmark is a launch plan in examples/gpu/plans (tp-<name>.toml). This
script runs it on the GPU presets and execution models given, reads the
downloaded buffers and compares them with a NumPy reference computed from
the plan's own inputs. Integer results must match exactly; float results
must lie within the tolerance printed for each benchmark (the GPU computes in
single precision and may fuse multiplies and adds, the references in double
precision).

Usage:
    python3 check.py                                  # all, edu-small and research-medium, SIMT
    python3 check.py hotspot bfs -p edu-tiny -m simt its mimd
    python3 check.py -t 2                             # two host threads per simulation

Needs the simpipe Python package and NumPy (no compiler: the plans run the
committed .simt files). On Python < 3.11 it also needs `tomli`.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Callable, Dict, List, Tuple

import numpy as np

try:
    import tomllib  # Python 3.11+
except ImportError:  # pragma: no cover
    import tomli as tomllib  # type: ignore[no-redef]

from simpipe import gpu

HERE = os.path.dirname(os.path.abspath(__file__))
PLANS = os.path.join(os.path.dirname(HERE), "plans")
NAMES = ["hotspot", "bfs", "pathfinder", "lud", "reduction", "scan", "md", "spmv", "tpacf", "mri_q", "convolution"]


# --------------------------------------------------------------- plan data


def host_data(spec: dict) -> np.ndarray:
    """A plan buffer's host data, as simpipe's plan loader builds it."""
    ty = spec.get("type", "u32")
    dt = {"f32": np.float32, "u32": np.uint32, "i32": np.int32}[ty]
    init = spec.get("init", spec.get("data", "zero"))
    if isinstance(init, list):
        return np.array(init, dtype=np.float64).astype(dt)
    n = int(spec["count"])
    if not isinstance(init, str):
        return np.full(n, init, dtype=dt)
    if init == "zero":
        return np.zeros(n, dt)
    if init == "iota":
        return np.arange(n).astype(dt)
    if init == "ones":
        return np.ones(n, dt)
    if init == "rand":
        rng = (int(spec.get("seed", 0x12345678)) | 1) & 0xFFFFFFFF
        out = np.empty(n, np.uint32)
        for i in range(n):
            rng ^= (rng << 13) & 0xFFFFFFFF
            rng ^= rng >> 17
            rng ^= (rng << 5) & 0xFFFFFFFF
            out[i] = rng
        if ty == "f32":
            return (out % 10000).astype(np.float32) / np.float32(10000)
        return (out % 1000).astype(dt)
    raise ValueError(f"unknown init {init!r}")


class Plan:
    def __init__(self, name: str):
        self.path = os.path.join(PLANS, f"tp-{name}.toml")
        with open(self.path, "rb") as f:
            self.doc = tomllib.load(f)
        self.inputs = {k: host_data(v) for k, v in self.doc["buffers"].items()}
        self.launches = [c for c in self.doc["command"] if "launch" in c]
        self.downloaded = [c["download"] for c in self.doc["command"] if "download" in c]

    def run(self, preset: str, model: str, threads: int) -> Tuple[Dict[str, np.ndarray], gpu.PlanResult]:
        dev = gpu.Device(preset, exec_model=model, host_threads=threads)
        res = dev.run_plan_file(self.path)
        out = {}
        for name, values in zip(self.downloaded, res.downloads):
            out[name] = np.array(values, dtype=self.inputs[name].dtype)
        return out, res


# -------------------------------------------------------------- references
# Each takes the plan and returns {buffer: (expected, rtol, atol)}; a None
# tolerance means exact.

Ref = Dict[str, Tuple[np.ndarray, float, float]]


def ref_hotspot(p: Plan) -> Ref:
    rows = cols = 64
    args = p.launches[0]["args"]
    cap, rx, ry, rz, step = (np.float64(np.float32(a)) for a in args[8:13])
    t = p.inputs["temp_a"].astype(np.float64).reshape(rows, cols)
    pw = p.inputs["power"].astype(np.float64).reshape(rows, cols)
    steps = sum(c["args"][3] for c in p.launches)
    for _ in range(steps):
        n = np.vstack([t[:1], t[:-1]])
        s = np.vstack([t[1:], t[-1:]])
        w = np.hstack([t[:, :1], t[:, :-1]])
        e = np.hstack([t[:, 1:], t[:, -1:]])
        t = t + step / cap * (pw + (s + n - 2 * t) / ry + (e + w - 2 * t) / rx + (80.0 - t) / rz)
    return {p.downloaded[0]: (t.ravel(), 1e-6, 0.0)}


def ref_bfs(p: Plan) -> Ref:
    nodes, edges = p.inputs["nodes"].reshape(-1, 2), p.inputs["edges"]
    cost = p.inputs["cost"].copy()
    front = [0]
    while front:
        nxt = []
        for v in front:
            s, k = nodes[v]
            for u in edges[s : s + k]:
                if cost[u] < 0:
                    cost[u] = cost[v] + 1
                    nxt.append(u)
        front = nxt
    return {"cost": (cost, None, None)}


def ref_pathfinder(p: Plan) -> Ref:
    cols = p.launches[0]["args"][4]
    wall = p.inputs["wall"].reshape(-1, cols).astype(np.int64)
    cur = p.inputs["src_a"].astype(np.int64)
    for row in wall:
        left = np.concatenate([cur[:1], cur[:-1]])
        right = np.concatenate([cur[1:], cur[-1:]])
        cur = np.minimum(np.minimum(left, cur), right) + row
    return {p.downloaded[0]: (cur.astype(np.int32), None, None)}


def ref_lud(p: Plan) -> Ref:
    a = p.inputs["m"].astype(np.float64)
    n = int(round(len(a) ** 0.5))
    a = a.reshape(n, n).copy()
    for k in range(n):  # Doolittle, no pivoting: L (unit diagonal) and U in place
        a[k + 1 :, k] /= a[k, k]
        a[k + 1 :, k + 1 :] -= np.outer(a[k + 1 :, k], a[k, k + 1 :])
    return {"m": (a.ravel(), 1e-5, 1e-6)}


def ref_reduction(p: Plan) -> Ref:
    d = p.inputs["data"].astype(np.float64)
    groups = p.launches[0]["grid"]
    n = len(d)
    grid = 512 * groups
    part = np.zeros(groups)
    for g in range(groups):
        idx = np.concatenate([np.arange(base + g * 512, min(base + g * 512 + 512, n)) for base in range(0, n, grid)])
        part[g] = d[idx].sum()
    return {"partial": (part, 1e-5, 0.0)}


def ref_scan(p: Plan) -> Ref:
    return {"out": (np.cumsum(p.inputs["data"].astype(np.float64)), 1e-5, 1e-3)}


def ref_md(p: Plan) -> Ref:
    neigh, cutsq, lj1, lj2, atoms = p.launches[0]["args"][3:8]
    cutsq, lj1, lj2 = (np.float64(np.float32(v)) for v in (cutsq, lj1, lj2))
    pos = p.inputs["position"].astype(np.float64).reshape(-1, 4)[:, :3]
    nl = p.inputs["neighbors"].reshape(neigh, atoms)
    f = np.zeros((atoms, 4))
    mag = np.zeros((atoms, 4))
    for j in range(neigh):
        d = pos - pos[nl[j]]
        r2 = (d * d).sum(1)
        inside = r2 < cutsq
        r2i = np.where(inside, 1.0 / np.where(inside, r2, 1.0), 0.0)
        r6 = r2i**3
        fc = r2i * r6 * (lj1 * r6 - lj2)
        f[:, :3] += d * fc[:, None]
        mag[:, :3] += np.abs(d * fc[:, None])
    # Tolerance relative to the sum of the magnitudes of the terms added.
    return {"force": (f.ravel(), 0.0, mag.ravel() * 2e-5 + 1e-6)}


def ref_spmv(p: Plan) -> Ref:
    n = p.launches[0]["args"][-1]
    data, index, perm = p.inputs["data"].astype(np.float64), p.inputs["index"], p.inputs["perm"]
    ptr, zcnt, x = p.inputs["jds_ptr"], p.inputs["zcnt"], p.inputs["x"].astype(np.float64)
    y = np.zeros(n)
    for ix in range(n):
        j = ptr[: zcnt[ix // 32]] + ix
        y[perm[ix]] = (data[j] * x[index[j]]).sum()
    return {"y": (y.astype(np.float32), None, None)}


def ref_tpacf(p: Plan) -> Ref:
    sets, elems = p.launches[0]["args"][3:5]
    binb = p.inputs["binb"]
    nb = len(binb) - 1
    pts = p.inputs["points"].reshape(3, sets + 1, elems)  # x, y, z of each set
    hist = np.zeros((2 * sets + 1, nb), np.uint32)

    def count(a: int, b: int, self_pairs: bool) -> np.ndarray:
        # f32 dot products (exact for these inputs) and the kernel's binary search.
        d = (pts[0, a][:, None] * pts[0, b][None, :] + pts[1, a][:, None] * pts[1, b][None, :]) + pts[2, a][
            :, None
        ] * pts[2, b][None, :]
        d = d.astype(np.float32)
        lo = np.zeros(d.shape, np.int64)
        hi = np.full(d.shape, nb, np.int64)
        while True:
            act = hi > lo + 1
            if not act.any():
                break
            k2 = (lo + hi) // 2
            ge = d >= binb[k2]
            hi = np.where(act & ge, k2, hi)
            lo = np.where(act & ~ge, k2, lo)
        ok = (d < binb[lo]) & (d >= binb[hi])
        if self_pairs:  # data point k, random point t: count k < t
            ok &= np.triu(np.ones(d.shape, bool), 1)
        return np.bincount((hi - 1)[ok], minlength=nb).astype(np.uint32)

    for bx in range(2 * sets + 1):
        hist[bx] = count(bx, bx, True) if bx < sets + 1 else count(0, bx - sets, False)
    return {"hist": (hist.ravel(), None, None)}


def ref_mri_q(p: Plan) -> Ref:
    r, i = p.inputs["phi_r"].astype(np.float64), p.inputs["phi_i"].astype(np.float64)
    ck = p.inputs["ck"].astype(np.float64).reshape(-1, 4)
    x, y, z = (p.inputs[c].astype(np.float64) for c in "xyz")
    arg = 2 * np.pi * (np.outer(x, ck[:, 0]) + np.outer(y, ck[:, 1]) + np.outer(z, ck[:, 2]))
    qr = (ck[:, 3] * np.cos(arg)).sum(1)
    qi = (ck[:, 3] * np.sin(arg)).sum(1)
    tol = 2e-6 * ck[:, 3].sum()  # per-term error of single-precision sin/cos, summed
    return {"phi_mag": (r * r + i * i, 1e-6, 0.0), "qr": (qr, 0.0, tol), "qi": (qi, 0.0, tol)}


def ref_convolution(p: Plan) -> Ref:
    w, h = p.launches[0]["args"][3:5]
    img = p.inputs["input"].astype(np.float64).reshape(h + 2, w + 2)
    m = p.inputs["mask"].astype(np.float64).reshape(3, 3)
    out = sum(m[y, x] * img[y : y + h, x : x + w] for y in range(3) for x in range(3))
    return {"output": (out.ravel(), 1e-6, 1e-7)}


REFS: Dict[str, Callable[[Plan], Ref]] = {n: globals()[f"ref_{n}"] for n in NAMES}


def compare(got: np.ndarray, want: np.ndarray, rtol, atol) -> Tuple[bool, str]:
    if got.shape != want.shape:
        return False, f"{got.shape} values, want {want.shape}"
    if rtol is None:
        bad = np.flatnonzero(got != want)
        if len(bad):
            i = bad[0]
            return False, f"{len(bad)} differ, first [{i}] = {got[i]}, want {want[i]}"
        return True, "exact"
    g = got.astype(np.float64)
    err = np.abs(g - want)
    lim = atol + rtol * np.abs(want)
    bad = np.flatnonzero(~(err <= lim))
    if len(bad):
        i = bad[0]
        return False, f"{len(bad)} out of tolerance, first [{i}] = {g[i]!r}, want {want[i]!r}"
    worst = float(np.max(err / np.maximum(lim, 1e-300))) if len(err) else 0.0
    return True, f"within tolerance ({worst:.0%} of it)"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", default=NAMES, help="benchmarks (default: all)")
    ap.add_argument("-p", "--presets", nargs="+", default=["edu-small", "research-medium"])
    ap.add_argument("-m", "--models", nargs="+", default=["simt"], choices=["simt", "its", "mimd"])
    ap.add_argument("-t", "--threads", type=int, default=1, help="host threads per simulation (default 1)")
    a = ap.parse_args()
    failed = 0
    print(f"{'benchmark':12} {'preset':16} {'model':5} {'launches':>8} {'kernel cycles':>13} {'plan cycles':>11}  result")
    for name in a.names:
        if name not in REFS:
            ap.error(f"unknown benchmark {name!r} (one of {', '.join(NAMES)})")
        plan = Plan(name)
        refs = REFS[name](plan)
        for preset in a.presets:
            for model in a.models:
                t0 = time.time()
                out, res = plan.run(preset, model, a.threads)
                verdicts = []
                ok = True
                for buf, (want, rtol, atol) in refs.items():
                    good, msg = compare(out[buf], np.asarray(want), rtol, atol)
                    ok &= good
                    verdicts.append(f"{buf}: {msg}")
                failed += not ok
                kc = sum(k.cycles for k in res.kernels)
                print(
                    f"{name:12} {preset:16} {model:5} {len(res.kernels):8} {kc:13} {res.cycles:11}  "
                    f"{'ok' if ok else 'FAIL'} ({'; '.join(verdicts)}) [{time.time() - t0:.1f} s]"
                )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

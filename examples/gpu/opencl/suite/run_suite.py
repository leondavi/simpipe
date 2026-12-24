#!/usr/bin/env python3
"""Run the OpenCL C benchmark suite on simpipe GPU presets.

Each of the nine kernels in this directory runs on synthetic inputs (a
fixed-seed xorshift, the same inputs as the Rust tests in
src_rs/simpipe-core/tests/gpu_suite.rs), and its output is checked against a
CPU reference written in plain Python. Integer results must match exactly.
Float results are compared bit for bit too: the references round every
operation to single precision, and the kernels' fma calls are reproduced
with a correctly rounded single-precision fused multiply-add (fma32 below).

Usage:
    python3 run_suite.py                         # edu-tiny edu-small research-medium
    python3 run_suite.py edu-small --size medium
    python3 run_suite.py edu-tiny --only bfs scan

Needs the simpipe Python package and a SPIR-V capable clang
(pip install ziglang, or set SIMPIPE_CLANG).
"""

from __future__ import annotations

import argparse
import math
import os
import struct
import sys
import time
from collections import deque
from fractions import Fraction

from simpipe import gpu

HERE = os.path.dirname(os.path.abspath(__file__))

# Problem sizes. "small" is what the Rust tests use.
SIZES = {
    "small": dict(
        bfs_n=2048, stencil=(64, 48, 4), kmeans=(2048, 8, 4), hist_n=16384, hist_grid=8, scan_n=10_000,
        spmv_rows=1024, nbody_n=256, dense=(64, 48, 8), nw_n=128,
    ),
    "medium": dict(
        bfs_n=16384, stencil=(256, 128, 4), kmeans=(16384, 16, 8), hist_n=131072, hist_grid=32,
        scan_n=65536, spmv_rows=8192, nbody_n=512, dense=(128, 128, 32), nw_n=512,
    ),
}

# ----------------------------------------------------------------- helpers

_F32 = struct.Struct("<f")
_U32 = struct.Struct("<I")


def f32(x: float) -> float:
    """Round a Python float (a double) to the nearest single-precision value."""
    return _F32.unpack(_F32.pack(x))[0]


def _bits(x: float) -> int:
    return _U32.unpack(_F32.pack(x))[0]


def _from_bits(b: int) -> float:
    return _F32.unpack(_U32.pack(b))[0]


def _next_up(x: float) -> float:
    b = _bits(x)
    if x == 0.0:
        return _from_bits(1)
    return _from_bits(b + 1 if x > 0 else b - 1)


def _next_down(x: float) -> float:
    return -_next_up(-x)


def fma32(a: float, b: float, c: float) -> float:
    """Single-precision fused multiply-add a * b + c with one rounding.

    a * b of two singles is exact in a double, so a * b + c is rounded once
    to double and then to single. That double rounding can only go wrong
    when the double lands exactly halfway between two singles; then the
    exact value decides the direction.
    """
    d = a * b + c
    r = f32(d)
    if r == d or math.isinf(r):
        return r
    lo, hi = (r, _next_up(r)) if r < d else (_next_down(r), r)
    mid = (lo + hi) / 2
    if d != mid:
        return r
    exact = Fraction(a) * Fraction(b) + Fraction(c)
    if exact > mid:
        return hi
    if exact < mid:
        return lo
    return r


class Rng:
    """Marsaglia's 32-bit xorshift, as in the Rust tests."""

    def __init__(self, seed: int):
        self.s = (seed | 1) & 0xFFFFFFFF

    def next(self) -> int:
        s = self.s
        s ^= (s << 13) & 0xFFFFFFFF
        s ^= s >> 17
        s ^= (s << 5) & 0xFFFFFFFF
        self.s = s
        return s

    def below(self, n: int) -> int:
        return self.next() % n

    def sym(self, scale: float) -> float:
        """A value in [-scale, scale) that is exact in single precision."""
        return ((self.next() >> 8) - (1 << 23)) * (scale / 8388608.0)


def cdiv(a: int, b: int) -> int:
    return -(-a // b)


def kernel(file: str, name: str) -> gpu.Kernel:
    return gpu.Kernel.from_file(os.path.join(HERE, file), name)


class Run:
    """A device plus totals over the launches of one benchmark."""

    def __init__(self, preset: str):
        self.dev = gpu.Device(preset)
        self.launches = self.cycles = self.warp_insts = self.l2_acc = self.l2_hits = self.dram = 0

    def launch(self, k, grid, block, args):
        st = self.dev.launch(k, grid=grid, block=block, args=args)
        self.launches += 1
        self.cycles += st.cycles
        self.warp_insts += st.warp_insts
        self.l2_acc += st.l2.accesses
        self.l2_hits += st.l2.hits
        self.dram += st.dram.bytes
        return st

    def arr(self, values, dtype):
        return self.dev.array(values, dtype) if values else self.dev.zeros(1, dtype)

    def zeros(self, n, dtype):
        return self.dev.zeros(max(n, 1), dtype)


def read(buf, n=None):
    return buf.read(n, numpy=False)


def same_bits(got, want) -> bool:
    return len(got) == len(want) and all(_bits(g) == _bits(w) for g, w in zip(got, want))


def random_csr(rng: Rng, n: int, max_deg: int):
    row_ptr, col = [0], []
    for _ in range(n):
        for _ in range(1 + rng.below(max_deg)):
            col.append(rng.below(n))
        row_ptr.append(len(col))
    return row_ptr, col


# -------------------------------------------------------------- benchmarks
# Each returns (Run, verified).


def bench_bfs(preset, sz):
    k = kernel("bfs.cl", "bfs_level")
    n = sz["bfs_n"]
    rng = Rng(0xBF5)
    row_ptr, col = random_csr(rng, n, 8)
    level0 = [-1] * n
    level0[0] = 0
    r = Run(preset)
    pr, pc, pl, pch = r.arr(row_ptr, "i32"), r.arr(col, "i32"), r.arr(level0, "i32"), r.zeros(1, "i32")
    depth = 0
    while True:
        pch.write([0])
        r.launch(k, cdiv(n, 128), 128, [pr, pc, pl, pch, n, depth])
        if read(pch)[0] == 0:
            break
        depth += 1
    got = read(pl)

    want = list(level0)
    q = deque([0])
    while q:
        v = q.popleft()
        for e in range(row_ptr[v], row_ptr[v + 1]):
            u = col[e]
            if want[u] == -1:
                want[u] = want[v] + 1
                q.append(u)
    return r, got == want


def bench_stencil2d(preset, sz):
    k = kernel("stencil2d.cl", "stencil2d")
    w, h, steps = sz["stencil"]
    alpha = 0.125
    rng = Rng(0x57E)
    grid0 = [rng.sym(64.0) for _ in range(w * h)]
    r = Run(preset)
    bufs = [r.arr(grid0, "f32"), r.zeros(w * h, "f32")]
    for _ in range(steps):
        r.launch(k, (cdiv(w, 16), cdiv(h, 8)), (16, 8), [bufs[0], bufs[1], w, h, alpha])
        bufs.reverse()
    got = read(bufs[0])

    cur = grid0
    for _ in range(steps):
        nxt = list(cur)
        for y in range(1, h - 1):
            for x in range(1, w - 1):
                c = y * w + x
                v = cur[c]
                s = f32(f32(f32(cur[c - w] + cur[c + w]) + cur[c - 1]) + cur[c + 1])
                lap = f32(s - 4.0 * v)
                nxt[c] = fma32(alpha, lap, v)
        cur = nxt
    return r, same_bits(got, cur)


def bench_kmeans(preset, sz):
    kern = kernel("kmeans.cl", "kmeans_assign")
    n, k, d = sz["kmeans"]
    rng = Rng(0xC3A5)
    points = [rng.sym(16.0) for _ in range(d * n)]
    cents = [rng.sym(16.0) for _ in range(k * d)]
    r = Run(preset)
    pp, pc, pa = r.arr(points, "f32"), r.arr(cents, "f32"), r.zeros(n, "i32")
    r.launch(kern, cdiv(n, 128), 128, [pp, pc, pa, n, k, d])
    got = read(pa)

    want = []
    for i in range(n):
        best, best_dist = 0, 0.0
        for c in range(k):
            dist = 0.0
            for j in range(d):
                diff = f32(points[j * n + i] - cents[c * d + j])
                dist = fma32(diff, diff, dist)
            if c == 0 or dist < best_dist:
                best, best_dist = c, dist
        want.append(best)
    return r, got == want


def bench_histogram(preset, sz):
    k = kernel("histogram.cl", "histogram_local")
    n = sz["hist_n"]
    rng = Rng(0x4157)
    data = []
    for _ in range(n):
        v = rng.next()
        data.append(v & 0xFFFFFF0F if v >> 30 == 0 else v)
    r = Run(preset)
    pd, pb = r.arr(data, "u32"), r.zeros(256, "u32")
    r.launch(k, sz["hist_grid"], 128, [pd, pb, n])
    want = [0] * 256
    for v in data:
        want[v & 255] += 1
    return r, read(pb) == want


def bench_scan(preset, sz):
    kb, ka = kernel("scan.cl", "scan_block"), kernel("scan.cl", "scan_add")
    n = sz["scan_n"]
    nb = cdiv(n, 256)
    rng = Rng(0x5CA)
    data = [rng.next() >> 4 for _ in range(n)]
    r = Run(preset)
    pin, pout, psums, poffs, ptot = (r.arr(data, "u32"), r.zeros(n, "u32"), r.zeros(nb, "u32"),
                                     r.zeros(nb, "u32"), r.zeros(1, "u32"))
    r.launch(kb, nb, 128, [pin, pout, psums, n])
    r.launch(kb, 1, 128, [psums, poffs, ptot, nb])
    r.launch(ka, nb, 128, [pout, poffs, n])
    want, acc = [], 0
    for v in data:
        want.append(acc)
        acc = (acc + v) & 0xFFFFFFFF
    return r, read(pout) == want and read(ptot)[0] == acc


def bench_spmv(preset, sz):
    ks, kv = kernel("spmv_csr.cl", "spmv_scalar"), kernel("spmv_csr.cl", "spmv_vector")
    rows = sz["spmv_rows"]
    rng = Rng(0x5F3)
    row_ptr, col = [0], []
    for _ in range(rows):
        for _ in range(rng.below(24)):
            col.append(rng.below(rows))
        row_ptr.append(len(col))
    val = [rng.sym(2.0) for _ in col]
    x = [rng.sym(4.0) for _ in range(rows)]
    r = Run(preset)
    pr, pc, pv, px = r.arr(row_ptr, "i32"), r.arr(col, "i32"), r.arr(val, "f32"), r.arr(x, "f32")
    py1, py2 = r.zeros(rows, "f32"), r.zeros(rows, "f32")
    r.launch(ks, cdiv(rows, 128), 128, [pr, pc, pv, px, py1, rows])
    r.launch(kv, cdiv(rows * 8, 128), 128, [pr, pc, pv, px, py2, rows])

    scalar, vector = [], []
    for row in range(rows):
        s = 0.0
        part = [0.0] * 8
        for lane, e in enumerate(range(row_ptr[row], row_ptr[row + 1])):
            s = fma32(val[e], x[col[e]], s)
            part[lane % 8] = fma32(val[e], x[col[e]], part[lane % 8])
        step = 4
        while step:
            for lane in range(step):
                part[lane] = f32(part[lane] + part[lane + step])
            step //= 2
        scalar.append(s)
        vector.append(part[0])
    return r, same_bits(read(py1), scalar) and same_bits(read(py2), vector)


def bench_nbody(preset, sz):
    k = kernel("nbody.cl", "nbody_accel")
    n = sz["nbody_n"]
    eps2 = 0.0625
    rng = Rng(0xB0D1)
    pos = [[rng.sym(8.0) for _ in range(n)] for _ in range(3)]
    mass = [abs(rng.sym(1.0)) + 0.5 for _ in range(n)]
    r = Run(preset)
    pp = [r.arr(v, "f32") for v in pos]
    pm = r.arr(mass, "f32")
    pa = [r.zeros(n, "f32") for _ in range(3)]
    r.launch(k, n // 64, 64, pp + [pm] + pa + [n, eps2])

    px, py, pz = pos
    want = [[], [], []]
    for i in range(n):
        xi, yi, zi = px[i], py[i], pz[i]
        ax = ay = az = 0.0
        for j in range(n):
            dx, dy, dz = f32(px[j] - xi), f32(py[j] - yi), f32(pz[j] - zi)
            r2 = fma32(dx, dx, fma32(dy, dy, fma32(dz, dz, eps2)))
            inv = f32(1.0 / f32(math.sqrt(r2)))
            s = f32(mass[j] * f32(f32(inv * inv) * inv))
            ax, ay, az = fma32(dx, s, ax), fma32(dy, s, ay), fma32(dz, s, az)
        want[0].append(ax)
        want[1].append(ay)
        want[2].append(az)
    return r, all(same_bits(read(pa[c]), want[c]) for c in range(3))


def bench_dense_layer(preset, sz):
    kf, ku = kernel("dense_layer.cl", "dense_forward"), kernel("dense_layer.cl", "dense_update")
    n_in, n_out, batch = sz["dense"]
    lr = 0.03125
    rng = Rng(0xDE5E)
    x = [rng.sym(1.0) for _ in range(batch * n_in)]
    wt = [rng.sym(0.25) for _ in range(n_in * n_out)]
    bias = [rng.sym(0.5) for _ in range(n_out)]
    dy = [rng.sym(1.0) for _ in range(batch * n_out)]
    r = Run(preset)
    px, pw, pb, py, pdy = (r.arr(x, "f32"), r.arr(wt, "f32"), r.arr(bias, "f32"),
                           r.zeros(batch * n_out, "f32"), r.arr(dy, "f32"))
    r.launch(kf, (cdiv(n_out, 16), cdiv(batch, 4)), (16, 4), [px, pw, pb, py, n_in, n_out, batch])
    r.launch(ku, (cdiv(n_out, 16), cdiv(n_in + 1, 4)), (16, 4), [px, py, pdy, pw, pb, n_in, n_out, batch, lr])

    y = [0.0] * (batch * n_out)
    for s in range(batch):
        for o in range(n_out):
            acc = bias[o]
            for i in range(n_in):
                acc = fma32(x[s * n_in + i], wt[i * n_out + o], acc)
            y[s * n_out + o] = acc if acc > 0.0 else 0.0
    wt2, bias2 = list(wt), list(bias)
    for o in range(n_out):
        for i in range(n_in + 1):
            g = 0.0
            for s in range(batch):
                delta = dy[s * n_out + o] if y[s * n_out + o] > 0.0 else 0.0
                xin = x[s * n_in + i] if i < n_in else 1.0
                g = fma32(delta, xin, g)
            if i < n_in:
                wt2[i * n_out + o] = fma32(-lr, g, wt[i * n_out + o])
            else:
                bias2[o] = fma32(-lr, g, bias[o])
    ok = same_bits(read(py), y) and same_bits(read(pw), wt2) and same_bits(read(pb), bias2)
    return r, ok


def bench_nw(preset, sz):
    k = kernel("nw.cl", "nw_tiles")
    n, t = sz["nw_n"], 16
    match, mismatch, gap = 2, -1, 2
    rng = Rng(0x2A11)
    sa = [rng.below(4) for _ in range(n)]
    sb = [rng.below(4) for _ in range(n)]
    w = n + 1
    h0 = [0] * (w * w)
    for i in range(w):
        h0[i * w] = h0[i] = -gap * i
    r = Run(preset)
    pa, pb, ph = r.arr(sa, "i32"), r.arr(sb, "i32"), r.arr(h0, "i32")
    nt = n // t
    for diag in range(2 * nt - 1):
        tiles = min(diag, nt - 1) - max(0, diag - (nt - 1)) + 1
        r.launch(k, tiles, t, [pa, pb, ph, n, diag, match, mismatch, gap])
    got = read(ph)

    hm = list(h0)
    for i in range(1, w):
        row, up = i * w, (i - 1) * w
        for j in range(1, w):
            s = match if sa[i - 1] == sb[j - 1] else mismatch
            hm[row + j] = max(hm[up + j - 1] + s, hm[up + j] - gap, hm[row + j - 1] - gap)
    return r, got == hm


BENCHES = {
    "bfs": bench_bfs,
    "stencil2d": bench_stencil2d,
    "kmeans": bench_kmeans,
    "histogram": bench_histogram,
    "scan": bench_scan,
    "spmv_csr": bench_spmv,
    "nbody": bench_nbody,
    "dense_layer": bench_dense_layer,
    "nw": bench_nw,
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("presets", nargs="*", default=["edu-tiny", "edu-small", "research-medium"],
                    help="GPU presets to run on (default: edu-tiny edu-small research-medium)")
    ap.add_argument("--size", choices=sorted(SIZES), default="small", help="problem sizes (default: small)")
    ap.add_argument("--only", nargs="+", choices=list(BENCHES), metavar="KERNEL",
                    help=f"run only these kernels ({', '.join(BENCHES)})")
    args = ap.parse_args(argv)

    if not gpu.opencl_available():
        print("no SPIR-V capable clang found: pip install ziglang, or set SIMPIPE_CLANG", file=sys.stderr)
        return 2

    sz = SIZES[args.size]
    names = args.only or list(BENCHES)
    header = f"{'kernel':<12} {'preset':<16} {'launches':>8} {'cycles':>10} {'IPC':>6} {'L2 hit':>7} {'DRAM bytes':>11}  verified"
    print(header)
    print("-" * len(header))
    failures = 0
    for preset in args.presets:
        for name in names:
            t0 = time.time()
            r, ok = BENCHES[name](preset, sz)
            failures += not ok
            ipc = r.warp_insts / max(r.cycles, 1)
            hit = 100.0 * r.l2_hits / max(r.l2_acc, 1)
            print(f"{name:<12} {preset:<16} {r.launches:>8} {r.cycles:>10} {ipc:>6.3f} {hit:>6.1f}% {r.dram:>11}  "
                  f"{'yes' if ok else 'NO'}   ({time.time() - t0:.1f} s)", flush=True)
    if failures:
        print(f"\n{failures} run(s) did not match the CPU reference", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

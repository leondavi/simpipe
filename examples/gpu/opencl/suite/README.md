# OpenCL C benchmark suite

Nine GPU kernels in OpenCL C that cover the classic shapes of GPU work:
graph traversal, stencils, clustering, atomics, scans, sparse algebra,
all-pairs physics, a neural-network layer and a dynamic-programming
wavefront. They are written for simpipe from the textbook algorithms and
stay inside the [supported OpenCL C subset](../README.md#supported-opencl-c-subset).

Every kernel comes with a host program that builds its input with a
fixed-seed xorshift random generator (no data files), runs the kernel, and
checks the result against a CPU reference. There are two host programs, one
in Rust (`src_rs/simpipe-core/tests/gpu_suite.rs`) and one in Python
(`run_suite.py`).

## The kernels

| File | Kernel(s) | What it computes | Launch shape |
|---|---|---|---|
| `bfs.cl` | `bfs_level` | Breadth-first search on a CSR graph, one level per launch; the host repeats until no vertex changes | 1-D, one work-item per vertex, any WG size |
| `stencil2d.cl` | `stencil2d` | One Jacobi step of 2-D heat diffusion (5-point stencil, fixed border), tiles with a halo in `__local` memory; ping-pong buffers | 2-D, WG 16 x 8 (required) |
| `kmeans.cl` | `kmeans_assign` | k-means assignment: each point to its nearest of K centroids in D dimensions; centroids cached in `__local` memory | 1-D, one work-item per point, any WG size |
| `histogram.cl` | `histogram_local` | 256-bin histogram: per-WG bins in `__local` memory with local atomics, merged with one global atomic per bin | 1-D, any WG size, grid-stride loop |
| `scan.cl` | `scan_block`, `scan_add` | Exclusive prefix sum of `uint`: work-efficient up-sweep/down-sweep per WG, a scan of the block totals, then a pass that adds the block offsets | 1-D, WG 128 (required), 3 launches |
| `spmv_csr.cl` | `spmv_scalar`, `spmv_vector` | Sparse matrix-vector product in CSR: one work-item per row, and 8 work-items per row with a `__local` tree reduction | 1-D, any WG / WG 128 (required) |
| `nbody.cl` | `nbody_accel` | All-pairs gravitational acceleration with softening, bodies tiled through `__local` memory | 1-D, WG 64 (required), n a multiple of 64 |
| `dense_layer.cl` | `dense_forward`, `dense_update` | Fully connected layer: forward `relu(W x + b)` for a batch, and the gradient-descent update of weights and bias | 2-D, WG 16 x 4 |
| `nw.cl` | `nw_tiles` | Needleman-Wunsch alignment scores, 16 x 16 tiles: one launch per tile anti-diagonal, a wavefront inside each tile in `__local` memory | 1-D, WG 16 (required), one WG per tile |

Each `.cl` file starts with a comment that gives the exact formula, the
parameters and the launch shape.

What each kernel exercises on the simulated GPU:

- **bfs**: many short launches (launch overhead), data-dependent loops,
  irregular gathers, SIMD efficiency lost to frontier divergence.
- **stencil2d**: `__local` reuse of a halo tile, barriers, 2-D WGs.
- **kmeans**: compute-bound inner loops on `__local` data, coalesced
  feature-major loads.
- **histogram**: local and global atomics, contention on popular bins (the
  input is skewed so that a quarter of the values fall in 16 bins).
- **scan**: barriers in loops, a tree whose active work-items halve and
  double, local-memory bank conflicts.
- **spmv_csr**: uncoalesced row-per-work-item access against contiguous
  access with a reduction; rows of 0 to 23 non-zeros.
- **nbody**: SFU work (`rsqrt`) and fma chains, data reuse through `__local`
  tiles; very little DRAM traffic.
- **dense_layer**: broadcast and coalesced loads, a reduction over the batch.
- **nw**: a dependency wavefront: few WGs per launch and 16-wide WGs, so
  occupancy and SIMD efficiency are low by nature.

## Verification

Integer kernels (bfs, kmeans assignments, histogram, scan, nw) must match
the reference exactly.

The float kernels (stencil2d, spmv_csr, nbody, dense_layer) are compared
**bit for bit** too. The kernels call `fma` explicitly wherever they multiply
and add, and the references perform the same single-precision operations in
the same order: Rust with `f32::mul_add`, Python by rounding each operation
to single precision and using a correctly rounded single-precision fma. The
GPU's `sqrt`, `rsqrt` (`1 / sqrt(x)`), division and fma are IEEE operations,
so no tolerance is needed. Inputs are drawn as values that are exact in
single precision, so Rust and Python build the same inputs from the same
seeds.

## Running

Both need a SPIR-V-capable clang: `pip install ziglang`, or set
`SIMPIPE_CLANG` (see [`../README.md`](../README.md#choosing-the-compiler)).

Rust: one test per kernel on `edu-small`, and one test that runs all nine on
`edu-tiny` (about 10 seconds in all in release mode):

```bash
cargo test --release -p simpipe-core --test gpu_suite -- --nocapture
```

Python: all nine kernels on the GPU presets given on the command line
(default `edu-tiny edu-small research-medium`), verified against Python
references:

```bash
python3 examples/gpu/opencl/suite/run_suite.py
python3 examples/gpu/opencl/suite/run_suite.py edu-small research-large --size medium
python3 examples/gpu/opencl/suite/run_suite.py edu-tiny --only bfs scan
```

`--size small` (the default) uses the same problem sizes as the Rust tests;
`--size medium` uses larger ones (the Python references then take a while,
most of all for nbody and dense_layer). The script prints one row per kernel
and preset; it exits with status 1 if any result does not match.

BFS, SpMV and Needleman-Wunsch need structured inputs (a graph, a sparse
matrix, a scoring matrix with its border) and several launches, so a single
launch with generated buffers can't run them. Instead, `make_plans.py`
writes a launch plan for each, with the inputs and every launch the host
program makes (at smaller sizes). When you pick one of these kernels in the
desktop app, it runs its plan:

```bash
python3 examples/gpu/opencl/suite/make_plans.py   # writes examples/gpu/plans/suite-*.toml
simpipe gpu --plan gpu/plans/suite-bfs.toml
```

## Problem sizes (`--size small`)

| Kernel | Size |
|---|---|
| bfs | 2048 vertices, 1 to 8 random out-edges each, from vertex 0 |
| stencil2d | 64 x 48 grid, 4 steps, alpha = 0.125 |
| kmeans | 2048 points, K = 8, D = 4 |
| histogram | 16384 values, 8 WGs of 128 |
| scan | 10000 values (40 blocks of 256) |
| spmv_csr | 1024 x 1024, 0 to 23 non-zeros per row (both kernels) |
| nbody | 256 bodies |
| dense_layer | 64 inputs, 48 outputs, batch 8 (forward and update) |
| nw | two sequences of 128 symbols (8 x 8 tiles, 15 launches) |

## Expected results

Measured with `--size small`. Cycles, DRAM bytes and launches are totals
over all launches of a kernel; IPC is SG instructions per cycle over the
whole GPU; the L2 hit rate is over all L2 accesses. Results are
deterministic, but they change when the timing model or the OpenCL
translator changes, so treat them as a reference point, not as a contract.

| Kernel | Launches | edu-tiny cycles | edu-small cycles | edu-small IPC | edu-small L2 hit | DRAM bytes | research-medium cycles | Verified |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| bfs | 9 | 165316 | 29473 | 1.301 | 52.0% | 173344 | 36612 | exact |
| stencil2d | 4 | 153740 | 11412 | 3.250 | 4.7% | 49152 | 7068 | bit-exact |
| kmeans | 1 | 172557 | 9981 | 4.269 | 0.0% | 32896 | 4599 | exact |
| histogram | 1 | 35278 | 6832 | 1.096 | 0.0% | 66560 | 8471 | exact |
| scan | 3 | 182406 | 12763 | 3.495 | 25.3% | 80320 | 6710 | exact |
| spmv_csr | 2 | 201314 | 16102 | 2.561 | 10.2% | 200000 | 12388 | bit-exact |
| nbody | 1 | 213799 | 44508 | 1.172 | 50.3% | 4096 | 45324 | bit-exact |
| dense_layer | 2 | 163622 | 35526 | 0.967 | 16.6% | 32128 | 37210 | bit-exact |
| nw | 15 | 197236 | 105018 | 0.675 | 21.4% | 45536 | 110228 | exact |

All nine verify on all three presets, in Rust and in Python (the two give
the same cycle counts, since they run the same inputs). A few things the
table shows:

- kmeans, scan and stencil2d have enough independent work to scale with
  the GPU: research-medium (16 CUs) runs them 1.6 to 2.2 times faster than
  edu-small (4 CUs).
- nbody, dense_layer and nw do not get faster on the bigger GPU at this
  size: nbody launches only 4 WGs and dense_layer 6 and 51, so most CUs sit
  idle, and nw is limited by its wavefront (at most 8 tiles per launch,
  15 dependent launches). They need the `medium` sizes to fill a larger GPU.
- bfs and histogram get slower on research-medium: both have little work
  per launch (bfs is 9 short launches, histogram 8 WGs), so the longer
  memory latencies of the larger configuration (L2 and DRAM) count for more
  than its extra CUs.
- nbody moves only 4 KB from DRAM: its working set is tiny, and its time
  goes into the dependent fma and `rsqrt` chain of each work-item, with only
  two SGs per CU on edu-small to hide the latency.

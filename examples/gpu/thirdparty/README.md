# Third-party GPU benchmarks

Eleven OpenCL C kernels from four well-known open-source GPU benchmark
suites, adapted to [simpipe's OpenCL C subset](../opencl/README.md#supported-opencl-c-subset)
and verified on the simulated GPU. Each one comes with:

- the OpenCL C source (`<suite>/<name>.cl`), with the suite's copyright
  notice and a list of the changes made for simpipe at the top;
- its SIMT assembly (`<suite>/<name>.simt`), generated from the source with
  `simpipe opencl` and committed, so nothing needs a compiler;
- a launch plan, [`../plans/tp-<name>.toml`](../plans), that holds the inputs
  and replays the launches of the upstream host program;
- a result check against a reference, in Python with NumPy
  ([`check.py`](check.py)) and in Rust
  (`src_rs/simpipe-core/tests/gpu_thirdparty.rs`).

Each suite's license is in its directory.

| Benchmark | Suite | Kernels | What it exercises | License |
|---|---|---|---|---|
| `hotspot` | Rodinia | `hotspot` | 2-D five-point stencil (chip thermal simulation), "pyramid" ghost zones in local memory, barriers in a loop, 2-D WGs | Rodinia (BSD-style) |
| `bfs` | Rodinia | `BFS_1`, `BFS_2` | graph traversal: data-dependent loops, irregular gathers, SIMD divergence on the frontier, many short launches | Rodinia (BSD-style) |
| `pathfinder` | Rodinia | `dynproc_kernel` | dynamic programming row by row (min of three neighbours), ghost zones in local memory, a shrinking set of active work-items | Rodinia (BSD-style) |
| `lud` | Rodinia | `lud_diagonal`, `lud_perimeter`, `lud_internal` | blocked dense LU decomposition: triangular loops in local memory, few WGs per launch, 10 dependent launches | Rodinia (BSD-style) |
| `reduction` | SHOC | `reduce` | sum reduction: a grid-strided pass, then a tree in local memory with a barrier per level | BSD-3-Clause |
| `scan` | SHOC | `reduce`, `top_scan`, `bottom_scan` | prefix sum: Kogge-Stone scans in local memory, two barriers per step, float4 loads and stores | BSD-3-Clause |
| `md` | SHOC | `compute_lj_force` | molecular dynamics: neighbour-list gathers (uncoalesced), a divergent cutoff test, division and fma chains | BSD-3-Clause |
| `spmv` | Parboil | `spmv_jds_naive` | sparse matrix-vector product in JDS form: indirect, irregular loads, rows of different lengths | NCSA |
| `tpacf` | Parboil | `gen_hists` | angular correlation histogram: all-pairs dot products, a binary search per pair, local-memory atomics into 128 sub-histograms, a merge tree | NCSA |
| `mri_q` | Parboil | `ComputePhiMag_GPU`, `ComputeQ_GPU` | MRI reconstruction: compute-bound sine and cosine (the SFU), four voxels per work-item | NCSA |
| `convolution` | Khronos OpenCL SDK | `convolution_3x3` | 3 x 3 image convolution on a buffer: 2-D WGs, overlapping neighbourhood loads | Apache-2.0 |

## Running

Run a benchmark's plan (the inputs, every launch and the downloads):

```bash
simpipe gpu --plan examples/gpu/plans/tp-hotspot.toml
simpipe gpu --plan examples/gpu/plans/tp-tpacf.toml -p research-medium -m mimd
```

Run a single kernel with your own buffers (they bind to its buffer parameters
and the scalars to the others, each in the order given):

```bash
simpipe gpu examples/gpu/thirdparty/shoc/reduction.simt --grid 64 --block 256 \
    --buffer f32:32768:rand --buffer f32:64:zero --scalar 32768
simpipe gpu examples/gpu/thirdparty/parboil/mri_q.simt --kernel ComputeQ_GPU --grid 8 --block 64 \
    --buffer f32:2048:rand --buffer f32:2048:rand --buffer f32:2048:rand \
    --buffer f32:2048:zero --buffer f32:2048:zero --buffer f32:1024:rand --scalar 256 --scalar 0
```

The `.cl` sources run the same way with a SPIR-V-capable clang
(`pip install ziglang`, or set `SIMPIPE_CLANG`).

Verify the results (needs the simpipe Python package and NumPy):

```bash
python3 examples/gpu/thirdparty/check.py                          # all, edu-small and research-medium
python3 examples/gpu/thirdparty/check.py tpacf md -p edu-tiny -m simt its mimd
cargo test --release -p simpipe-core --test gpu_thirdparty
```

Integer results (bfs, pathfinder, spmv, tpacf) must match exactly; spmv's
inputs are integer-valued, so its float sums are exact too. Float results
are compared with double-precision references. The tolerances are a
relative 1e-6 (hotspot, phi_mag, convolution) or 1e-5 (lud, reduction,
scan), an absolute 2e-5 of the summed term magnitudes (md), and 2e-6 of the
summed weights (mri_q's Q, which goes through the GPU's single-precision
sine and cosine).

`make.py` regenerates the derived files: `make.py simt` rebuilds the `.simt`
files from the sources, and `make.py plans` rebuilds the plans (their inputs
come from a fixed-seed generator).

## Results

Kernel cycles (all launches of a plan, without the copies), measured with
`check.py`. All eleven verify under SIMT, ITS and MIMD on both presets.

| Benchmark | Launches | edu-small SIMT | edu-small ITS | edu-small MIMD | research-medium SIMT | research-medium ITS | research-medium MIMD |
|---|---:|---:|---:|---:|---:|---:|---:|
| hotspot | 2 | 25545 | 25818 | 67809 | 6034 | 6037 | 18236 |
| bfs | 20 | 32908 | 32928 | 30729 | 39433 | 39396 | 35243 |
| pathfinder | 4 | 48634 | 48634 | 150108 | 45430 | 45430 | 117370 |
| lud | 10 | 149934 | 133334 | 165257 | 166159 | 143843 | 154338 |
| reduction | 1 | 10739 | 10739 | 27243 | 2638 | 2638 | 6832 |
| scan | 3 | 34075 | 34075 | 161519 | 8188 | 8188 | 46086 |
| md | 1 | 10370 | 10450 | 8292 | 12101 | 12101 | 9084 |
| spmv | 1 | 8663 | 8663 | 8288 | 11799 | 11799 | 9901 |
| tpacf | 1 | 479474 | 479474 | 480109 | 183876 | 183876 | 177544 |
| mri_q | 2 | 112943 | 112943 | 118861 | 121136 | 121136 | 117583 |
| convolution | 1 | 6495 | 6495 | 16001 | 2771 | 2771 | 4329 |

What the table shows:

- hotspot, reduction, scan, tpacf and convolution have enough WGs to fill
  the larger GPU: research-medium (16 CUs) runs them 2.3 to 4.2 times faster
  than edu-small (4 CUs).
- bfs, lud, md, spmv, mri_q and pathfinder launch only 1 to 9 WGs at a
  time at these sizes, so research-medium's extra CUs sit idle, and its
  longer L2 and DRAM latencies make most of them slower.
- MIMD runs every work-item on its own scalar core context: the regular,
  coalesced kernels lose the SG's shared issue (convolution, reduction,
  hotspot, pathfinder and scan take 2.5 to 4.7 times as long), while the
  divergent, gather-bound ones gain a little (bfs, md, spmv), since no SG
  has to run its diverged paths one after the other.
- lud is faster under ITS than SIMT: its triangular loops diverge inside an
  SG, and ITS interleaves the diverged paths instead of running them one
  after the other.

## Sources

| Suite | Version | Where it came from | Copyright |
|---|---|---|---|
| Rodinia | 3.1 | [rodinia_3.1.tar.bz2](https://www.cs.virginia.edu/~skadron/lava/rodinia/Packages/rodinia_3.1.tar.bz2) from the [Rodinia download page](https://www.cs.virginia.edu/~skadron/lava/rodinia/downloads.html) (MD5 `047d983e62107972f217921aa0027b05`); license on the [Rodinia license page](https://www.cs.virginia.edu/~skadron/lava/rodinia/license.htm) and in the archive | (c) 2008-2011 University of Virginia |
| SHOC | master @ `00b25e2` | [vetter/shoc](https://github.com/vetter/shoc), `src/opencl/level1/{reduction,scan,md}` | (c) 2011, UT-Battelle, LLC |
| Parboil | 2.5 | `pb2.5benchmarks.tgz` from the [Parboil download page](http://impact.crhc.illinois.edu/parboil/parboil_download_page.aspx), `benchmarks/{spmv/src/opencl_base,tpacf/src/opencl_base,mri-q/src/opencl}` | (C) 2007-2010 The Board of Trustees of the University of Illinois |
| Khronos OpenCL SDK | main @ `9739bf5` | [KhronosGroup/OpenCL-SDK](https://github.com/KhronosGroup/OpenCL-SDK), `samples/core/multi-device/convolution.cl` | (c) 2023 The Khronos Group Inc. |

The Rodinia license asks that work using the suite cite the most relevant
Rodinia paper, for example S. Che et al., "Rodinia: A Benchmark Suite for
Heterogeneous Computing", IISWC 2009.

## Changes for simpipe

Every source lists its changes at the top. They are the same few kinds:

- `double` variants removed (SHOC builds single precision by default);
- `__local` pointer kernel arguments and `__constant` pointer arguments
  become local arrays declared in the kernel and `__global const` pointers,
  `uint2` by-value arguments two `uint`s, `long` histogram counters
  `uint`, `char` flags `int`; compile-time sizes (`BLOCK_SIZE`) are defined
  in the source;
- parameters reordered so that buffers come first, as simpipe's command
  line and app pass them;
- one 64-bit division of mixed signedness (`int / size_t` in SHOC scan)
  made a 32-bit division;
- debugging code removed (Rodinia pathfinder's output buffer);
- one fix: Parboil tpacf clears its local sub-histograms without a barrier
  before counting into them, so a slow SG can erase another SG's counts.
  simpipe exposes the race (the plan's last WG, which reuses a CU's local
  memory, lost 32 pairs); a barrier after the clear fixes it.

## Candidates not included

- **PolyBench/GPU** (2mm, atax, bicg, conv2d, gesummv, syrk): its
  repository and sources carry a copyright notice but no license grant, so
  redistribution is not permitted.
- **Parboil bfs**: its kernel carries an additional license that allows
  only educational use and forbids selling, which is not compatible with
  simpipe's GPL-3.0-or-later.
- **Rodinia kmeans, streamcluster, leukocyte, heartwall, particlefilter**
  and other ports with their own licenses: not used; the Rodinia benchmarks
  here carry only the Rodinia license (the helper sources with an AMD
  copyright in gaussian and nn are host code and not included).
- **Parboil histo**: four kernels with saturating 8-bit packed bins sized
  for 24 KB of local memory per WG; tpacf covers local-memory atomics with a
  single kernel.
- **SHOC sort, spmv, stencil2d**, **Rodinia nw, srad, backprop, gaussian,
  nn** and **Parboil sgemm, stencil, cutcp**: licensed compatibly, but they
  repeat shapes already covered here or in the [OpenCL suite](../opencl/suite/README.md)
  (sparse CSR, stencils, Needleman-Wunsch, dense matrix multiply).

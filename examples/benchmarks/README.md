# Memory and loop-kernel benchmarks

These small C benchmarks were written for simpipe, to help you study the
memory hierarchy and dense loop nests. They're short enough to simulate in
seconds and they check their own answers. Each one isolates a single
behaviour, so a change to the caches, the prefetchers or the DRAM shows up
clearly in the numbers.

Four of them stress memory in different ways (`mem-*`): bandwidth, latency,
a sparse gather and a graph traversal. The other four are dense kernels
written as plain affine loops over static arrays (`loop-*`), the style that
polyhedral loop optimizers work on.

Prebuilt static Linux executables for RISC-V (RV64GC) and x86-64 are in
[`../bin/riscv`](../bin/riscv) and [`../bin/x86`](../bin/x86), so simpipe
finds them by name:

```shell
simpipe run mem-chase -- 1024                 # RISC-V, 1 MiB footprint
simpipe run x86/loop-matmul -- medium         # x86-64, medium input
simpipe run mem-stream -s sim.roi_only=true   # time only the kernels
```

## The programs

| Program | What it measures | Arguments | small | medium |
|---|---|---|---|---|
| `mem-stream` | Sustained bandwidth: copy, scale, add and triad over arrays of doubles | `[small\|medium]` | 3 x 32 KiB arrays, 4 repetitions | 3 x 512 KiB arrays, 8 repetitions |
| `mem-chase` | Load-to-use latency: a dependent pointer chase through 64-byte nodes in random order | `[small\|medium\|KIB] [LAPS]` | 256 KiB, 4 laps | 8 MiB, 2 laps |
| `mem-spmv` | Sparse matrix-vector multiply in CSR form: streaming arrays plus a scattered gather | `[small\|medium]` | 2048 rows, 8 entries per row | 32768 rows, 12 entries per row |
| `mem-bfs` | Breadth-first search on a random graph: data-dependent loads and branches | `[small\|medium]` | 4096 vertices, degree 8, 2 sources | 65536 vertices, degree 8, 4 sources |
| `loop-matmul` | Dense matrix multiply, i-j-k loop nest with a unit-stride and a row-stride operand | `[small\|medium]` | n = 48 | n = 128 |
| `loop-stencil2d` | Five-point Jacobi stencil, two sweeps per time step | `[small\|medium]` | 64 x 64, 5 steps | 256 x 256, 8 steps |
| `loop-lu` | LU decomposition without pivoting (right-looking) | `[small\|medium]` | n = 48 | n = 160 |
| `loop-trisolv` | Lower-triangular solve by forward substitution, several right-hand sides | `[small\|medium]` | n = 128, 8 right-hand sides | n = 512, 16 right-hand sides |

`small` is the default and simulates in under 4 million instructions (see
the table below); `medium` is about 20 to 30 times larger. `mem-chase` also
takes any footprint in KiB, for latency-versus-footprint curves:

```shell
for kib in 16 64 256 1024 4096; do
    simpipe run mem-chase -q -s sim.roi_only=true -- $kib 4
done
```

Each source file starts with a comment that describes the kernel, the input
and the self-check in detail.

## Results and self-checks

Every program prints one line that ends in a 64-bit checksum, and exits with
0 when its self-check passed, 1 when it failed and 2 on a usage error. The
checks compare against independent computations rather than a stored
answer, so they catch a wrong result even for a size nobody has run before:

- `mem-stream`: every element against the closed form after R repetitions
  (with q = 0.5 one repetition scales `a` by exactly 5/4).
- `mem-chase`: one untimed lap must visit every node exactly once (cycle
  length and index sum against closed forms); after the timed laps the
  chase must be back at its start.
- `mem-spmv`: the product recomputed in 64-bit integers straight from the
  matrix generator, without the CSR arrays.
- `mem-bfs`: level invariants checked from the edge list (each edge spans at
  most one level, every reached vertex has a neighbour one level closer) and
  the reached count against a union-find component size.
- `loop-matmul`: the product recomputed in integers with the loops in
  another order.
- `loop-stencil2d`: the sweeps repeated on integers scaled by 4 per sweep.
- `loop-lu`: the factors must reproduce the known L0 and U0 that the input
  was built from; the input is checked to be strictly diagonally dominant.
- `loop-trisolv`: the solution must equal the known integer vector that the
  right-hand side was built from.

The inputs are chosen so that every floating-point operation is exact
(integers or small multiples of a power of two), and the programs are built
with `-ffp-contract=off`. The checksums hash integers only, so they are the
same on RISC-V, on x86-64 and when the programs run natively.

## Region of interest

Each program brackets its timed kernel with `simpipe_roi(1)` and
`simpipe_roi(0)` from [`../third_party/simpipe_roi.h`](../third_party/simpipe_roi.h);
setup and the self-check are outside the region. With
`-s sim.roi_only=true` simpipe times only the region and still runs the rest
of the program functionally, so the output and the exit code are those of a
full run.

- The header emits the marker on both ISAs: an `ecall` with `a7 = 0x5150`
  on RISC-V and a `syscall` with `rax = 0x5150` on x86-64, with the flag
  (1 = begin, 0 = end) in `a0` or `rdi`. `sim.roi_only` works the same on
  the RISC-V and the x86-64 builds.
- The code before the region runs functionally and does not warm the caches,
  so the region starts with cold caches (`--warmup N` instead warms them
  with the region's first N instructions, which are then not timed). For
  `mem-chase` this means the first timed lap misses at every footprint; use
  several laps, or a full run, when warm-cache latency matters.

## Measured instruction counts

RISC-V and x86-64 builds on the default `ooo-medium` preset: full runs, and
the region of interest alone (`-s sim.roi_only=true`, the ROI columns):

| Program | small, RISC-V | ROI | small, x86-64 | ROI | medium, RISC-V | ROI | medium, x86-64 | ROI |
|---|---|---|---|---|---|---|---|---|
| `mem-stream` | 690 k | 459 k | 415 k | 164 k | 18.29 M | 14.68 M | 9.18 M | 5.24 M |
| `mem-chase` | 257 k | 49 k | 212 k | 21 k | 7.22 M | 786 k | 6.23 M | 328 k |
| `mem-spmv` | 2.04 M | 846 k | 2.02 M | 530 k | 45.83 M | 18.59 M | 45.18 M | 10.88 M |
| `mem-bfs` | 3.52 M | 680 k | 3.21 M | 556 k | 83.27 M | 21.76 M | 77.23 M | 17.79 M |
| `loop-matmul` | 1.84 M | 795 k | 935 k | 475 k | 32.73 M | 14.83 M | 15.30 M | 8.62 M |
| `loop-stencil2d` | 1.33 M | 507 k | 934 k | 188 k | 33.32 M | 13.47 M | 22.60 M | 4.74 M |
| `loop-lu` | 520 k | 337 k | 460 k | 272 k | 14.28 M | 12.34 M | 11.23 M | 9.22 M |
| `loop-trisolv` | 1.30 M | 475 k | 1.01 M | 273 k | 34.82 M | 14.81 M | 24.06 M | 8.08 M |

## Building

`build.sh` rebuilds all sixteen executables from the sources here with
zig 0.17.1 (clang 22.1.8), the version that built the committed ones; the
script checks it, so a rebuild reproduces them byte for byte:

```shell
python3 -m pip install -r ../requirements-build.txt    # ziglang==0.17.1
CC="python3 -m ziglang cc" ./build.sh
```

It uses the same flags as the other bundled programs
(`-static -O2 -s -fno-pie -no-pie`, musl) plus `-ffp-contract=off` and
`-fno-builtin`, and treats warnings as errors. `bench.h` holds the shared
pieces: size parsing, the pseudo-random generator and the checksum.

These programs are original code, part of simpipe and under its license.

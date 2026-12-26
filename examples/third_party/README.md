# Bundled open-source benchmarks

These well-known open-source benchmarks ship with simpipe so you can start
simulating right away, without a cross compiler, and compare your numbers
with programs everyone knows. Prebuilt static Linux executables for RISC-V
(RV64GC) and x86-64 live in [`../bin/riscv`](../bin/riscv) and
[`../bin/x86`](../bin/x86), and simpipe finds them by name:

```shell
simpipe run coremark                  # RISC-V
simpipe run x86/embench-crc32 -q      # x86-64, one summary line
```

`build.sh` in this directory rebuilds them from the sources here with zig
0.17.1 (clang 22.1.8), the version that built the committed executables; the
script checks it, so a rebuild reproduces them byte for byte:

```shell
python3 -m pip install -r ../requirements-build.txt    # ziglang==0.17.1
CC="python3 -m ziglang cc" ./build.sh
```

Every program checks its own result. For Dhrystone, the Embench programs and
the Benchmarks Game and MachSuite programs, exit code 0 means the answer was
correct. CoreMark prints CRCs instead (see below).

| Program | What it exercises | Source | License |
|---|---|---|---|
| `coremark` | EEMBC CoreMark: linked-list processing, matrix operations, a state machine and CRC (10 iterations by default, set `COREMARK_ITERATIONS`) | [eembc/coremark](https://github.com/eembc/coremark) @ `96a71e4` | Apache-2.0 + EEMBC acceptable-use terms ([`coremark/LICENSE.md`](coremark/LICENSE.md)) |
| `dhrystone` | Dhrystone 2.1, the classic integer benchmark (port from riscv-tests) | [riscv-software-src/riscv-tests](https://github.com/riscv-software-src/riscv-tests) | BSD-3-Clause ([`dhrystone/LICENSE`](dhrystone/LICENSE)) |
| `embench-*` | 17 programs from Embench-IoT (see below) | [embench/embench-iot](https://github.com/embench/embench-iot) @ `09c2ed8` | GPL-3.0-or-later ([`embench/COPYING`](embench/COPYING)) |
| `bg-*` | 6 programs from the Computer Language Benchmarks Game (see below) | [benchmarksgame-team/benchmarksgame](https://salsa.debian.org/benchmarksgame-team/benchmarksgame) @ `4029666` | BSD-3-Clause ([`benchmarksgame/LICENSE`](benchmarksgame/LICENSE)) |
| `mach-*` | 5 kernels from MachSuite (see below) | [breagen/MachSuite](https://github.com/breagen/MachSuite) @ `6236e59` | BSD-3-Clause ([`machsuite/LICENSE`](machsuite/LICENSE)) |

The Embench-IoT programs are:

| Program | Domain |
|---|---|
| `aha-mont64` | Montgomery multiplication (64-bit) |
| `crc32` | CRC-32 checksum |
| `edn` | DSP kernels: FIR filters, vector operations |
| `huffbench` | Huffman encoding and decoding |
| `matmult-int` | Integer matrix multiplication |
| `md5sum` | MD5 hashing |
| `nettle-aes` | AES encryption (Nettle) |
| `nettle-sha256` | SHA-256 hashing (Nettle) |
| `nsichneu` | A large, branchy state machine (Petri net) |
| `picojpeg` | JPEG decoding |
| `qrduino` | QR-code generation |
| `sglib-combined` | Generic data structures (lists, trees, hash tables, sorting) |
| `slre` | A small regular-expression engine |
| `statemate` | Generated automotive state-machine code |
| `tarfind` | Searching a tar archive |
| `ud` | LU decomposition with integer arithmetic |
| `wikisort` | Stable in-place merge sort |

The Benchmarks Game and MachSuite programs take an input size, `small` (the
default, under 4 million instructions) or `medium`, print one line that ends
in a checksum (the same on RISC-V, x86-64 and a native build) and mark their
kernel as the region of interest. Their sources, with what was changed, are
in [`benchmarksgame/`](benchmarksgame/README.md) and
[`machsuite/`](machsuite/README.md).

| Program | Domain | small, RISC-V | small, x86-64 |
|---|---|---|---|
| `bg-nbody` | N-body orbits of the giant planets: doubles, `sqrt` | 680 k | 623 k |
| `bg-spectralnorm` | Power iteration for a spectral norm: doubles, divides | 2.05 M | 2.16 M |
| `bg-fannkuch` | Fannkuch-redux: flips of every permutation, integer and branchy | 1.85 M | 1.16 M |
| `bg-binarytrees` | Allocating, walking and freeing binary trees: malloc, recursion | 2.87 M | 1.59 M |
| `bg-fasta` | Generating DNA sequences: a random generator and table lookups | 1.06 M | 979 k |
| `bg-mandelbrot` | Mandelbrot-set bitmap, rows shared by pthreads workers (multithreaded) | 2.69 M | 3.24 M |
| `mach-nw` | Needleman-Wunsch sequence alignment: dynamic programming | 3.03 M | 3.32 M |
| `mach-kmp` | Knuth-Morris-Pratt string search | 3.15 M | 3.68 M |
| `mach-viterbi` | Viterbi decoding of a hidden Markov model | 3.81 M | 2.51 M |
| `mach-radix` | Radix sort with histograms and prefix scans | 1.12 M | 830 k |
| `mach-knn` | Molecular-dynamics forces from a neighbour list: scattered loads, divides | 2.63 M | 2.89 M |

`bg-mandelbrot` starts one worker per processor online, so a
`--multithreaded` run on several cores shares the rows among them (its second
argument sets the count):

```shell
simpipe run bg-mandelbrot --multithreaded -s cores=4 -- medium
```

## C libraries and runtimes inside the bundled executables

The executables in `../bin` are static: each one contains the C library and
compiler runtime it was linked with, and these keep their own licenses. Every
bundled executable links only MIT-licensed runtimes. Their license texts are
in [`runtime-licenses/`](runtime-licenses).

| Executables | Linked with | License | Source |
|---|---|---|---|
| every program in `../bin` (the benchmarks above, `mt-*`, `par-*`, the `loop-*` and `mem-*` kernels, `hetero_demo`) | musl libc and the Zig compiler runtime (built with `zig cc`) | MIT ([`musl-COPYRIGHT.txt`](runtime-licenses/musl-COPYRIGHT.txt), [`zig-LICENSE.txt`](runtime-licenses/zig-LICENSE.txt)) | [musl.libc.org](https://musl.libc.org), [ziglang/zig](https://github.com/ziglang/zig) |

OpenMP programs, and programs linked with glibc, are not bundled: their
runtimes (libgomp, libomp, glibc) are not MIT-licensed.
`../multicore/build_openmp.sh` builds the OpenMP example kernels and a glibc
build of `mt-pthreads` on your machine (see
[`../multicore/README.md`](../multicore/README.md)).

## Changes for simpipe

The CoreMark, Dhrystone and Embench sources are unmodified except for
Dhrystone's timer. With `-DSIMPIPE_CLOCK` (which is how `build.sh` builds it
on both ISAs), `dhrystone.h` times the runs with
`clock_gettime(CLOCK_MONOTONIC)` in nanoseconds, which is the simulated
time. `dhrystone_main.c` then prints fractional microseconds per run and
DMIPS (Dhrystones per second / 1757). Without the macro, both files behave
as upstream. The glue that adapts the programs to Linux user mode on simpipe
is kept separate:

- `simpipe_roi.h` defines a region-of-interest marker (a simpipe syscall,
  emitted on RISC-V and x86-64; on other targets it compiles to nothing).
  Dhrystone, the Embench programs and the `bg-*`, `mach-*`, `mem-*` and
  `loop-*` programs carry it on both ISAs. Use `-s sim.roi_only=true` to
  simulate only the measured region. To mark the kernels of your own
  programs the same way, copy the header next to them.
- `embench/simpipe/` holds the Embench board support. The triggers mark the
  ROI, and `CPU_MHZ=1` keeps the runs short enough for detailed simulation.
- `dhrystone/util.h` replaces the riscv-tests utility header.

The Benchmarks Game and MachSuite programs keep their upstream kernels, with
an input size, a region of interest and a self-check around them, and the
few fixes listed in [`benchmarksgame/README.md`](benchmarksgame/README.md)
and [`machsuite/README.md`](machsuite/README.md).

CoreMark is built with its POSIX port and a fixed iteration count
(`SEED_METHOD=SEED_VOLATILE`, 10 iterations, about 3.5 M instructions), short
enough for detailed simulation. Because such a run is below CoreMark's
10-second rule for official scores, it prints
`ERROR! Must execute for at least 10 secs` and `Errors detected`. Don't
worry: both messages refer only to the run length. The CRCs confirm correct
execution, and must read:

```text
seedcrc          : 0xe9f5
[0]crclist       : 0xe714
[0]crcmatrix     : 0x1fd7
[0]crcstate      : 0x8e3a
```

These are the reference values for a 2K performance run. Simulated
performance numbers are for research, not official CoreMark scores; use
simpipe's cycle and IPC statistics.

## GPU benchmarks

Eleven OpenCL C kernels from open-source GPU benchmark suites live with the
other GPU examples, in
[`../gpu/thirdparty`](../gpu/thirdparty/README.md), each with its SIMT
translation, a launch plan and a verified result. Their sources keep their
licenses, which are in each suite's directory there:

| Suite | Benchmarks | Source | License |
|---|---|---|---|
| Rodinia 3.1 | `hotspot`, `bfs`, `pathfinder`, `lud` | [Rodinia download page](https://www.cs.virginia.edu/~skadron/lava/rodinia/downloads.html) | Rodinia license, BSD-style ([`rodinia/LICENSE`](../gpu/thirdparty/rodinia/LICENSE)) |
| SHOC | `reduction`, `scan`, `md` | [vetter/shoc](https://github.com/vetter/shoc) @ `00b25e2` | BSD-3-Clause ([`shoc/LICENSE`](../gpu/thirdparty/shoc/LICENSE)) |
| Parboil 2.5 | `spmv`, `tpacf`, `mri_q` | [Parboil download page](http://impact.crhc.illinois.edu/parboil/parboil_download_page.aspx) | University of Illinois/NCSA Open Source License ([`parboil/LICENSE`](../gpu/thirdparty/parboil/LICENSE)) |
| Khronos OpenCL SDK | `convolution` | [KhronosGroup/OpenCL-SDK](https://github.com/KhronosGroup/OpenCL-SDK) @ `9739bf5` | Apache-2.0 ([`khronos/LICENSE`](../gpu/thirdparty/khronos/LICENSE)) |

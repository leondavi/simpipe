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

`build.sh` in this directory rebuilds them from the sources here
(`pip install ziglang`, then `CC="python -m ziglang cc" ./build.sh`).

Every program checks its own result. For Dhrystone and the Embench programs,
exit code 0 means the answer was correct. CoreMark prints CRCs instead (see
below).

| Program | What it exercises | Source | License |
|---|---|---|---|
| `coremark` | EEMBC CoreMark: linked-list processing, matrix operations, a state machine and CRC (10 iterations by default, set `COREMARK_ITERATIONS`) | [eembc/coremark](https://github.com/eembc/coremark) @ `96a71e4` | Apache-2.0 + EEMBC acceptable-use terms ([`coremark/LICENSE.md`](coremark/LICENSE.md)) |
| `dhrystone` | Dhrystone 2.1, the classic integer benchmark (port from riscv-tests) | [riscv-software-src/riscv-tests](https://github.com/riscv-software-src/riscv-tests) | BSD-3-Clause ([`dhrystone/LICENSE`](dhrystone/LICENSE)) |
| `embench-*` | 17 programs from Embench-IoT (see below) | [embench/embench-iot](https://github.com/embench/embench-iot) @ `09c2ed8` | GPL-3.0-or-later ([`embench/COPYING`](embench/COPYING)) |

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

The upstream sources are unmodified except for Dhrystone's timer: with
`-DSIMPIPE_CLOCK` (as `build.sh` builds it on both ISAs) `dhrystone.h` times
the runs with `clock_gettime(CLOCK_MONOTONIC)` in nanoseconds, the simulated
time, and `dhrystone_main.c` prints fractional microseconds per run and DMIPS
(Dhrystones per second / 1757). Without the macro both files behave as
upstream. The glue that adapts them to Linux user mode on simpipe is
separate:

- `simpipe_roi.h` defines a region-of-interest marker (a simpipe syscall,
  emitted on RISC-V and x86-64; on other targets it compiles to nothing).
  The bundled x86-64 benchmarks were built before the header emitted it on
  x86-64 and carry no markers; rebuilt ones do. Use
  `-s sim.roi_only=true` to simulate only the measured region. Copy it next
  to your own programs to mark their kernels the same way.
- `embench/simpipe/` holds the Embench board support. The triggers mark the
  ROI, and `CPU_MHZ=1` keeps the runs short enough for detailed simulation.
- `dhrystone/util.h` replaces the riscv-tests utility header.

CoreMark is built with its POSIX port and a fixed iteration count
(`SEED_METHOD=SEED_VOLATILE`, 10 iterations, about 3.5 M instructions), short
enough for detailed simulation. Because such a run is below CoreMark's
10-second rule for official scores, it prints
`ERROR! Must execute for at least 10 secs` and `Errors detected`. Both
messages refer only to the run length. The CRCs confirm correct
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

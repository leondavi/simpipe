# Bundled open-source benchmarks

These well-known open-source programs are included so simpipe can be used
right away, without a cross compiler. Prebuilt static Linux executables for
RISC-V (RV64GC) and x86-64 live in [`../bin/riscv`](../bin/riscv) and
[`../bin/x86`](../bin/x86). `build.sh` in this directory rebuilds them from the
sources here (`pip install ziglang`, then `CC="python -m ziglang cc" ./build.sh`).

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

## Changes for simpipe

The upstream sources are unmodified except for Dhrystone's timer: with
`-DSIMPIPE_CLOCK` (as `build.sh` builds it on both ISAs) `dhrystone.h` times
the runs with `clock_gettime(CLOCK_MONOTONIC)` in nanoseconds, the simulated
time, and `dhrystone_main.c` prints fractional microseconds per run and DMIPS
(Dhrystones per second / 1757). Without the macro both files behave as
upstream. The glue that adapts them to Linux user mode on simpipe is
separate:

- `simpipe_roi.h` defines a region-of-interest marker (a simpipe syscall). Use
  `-s sim.roi_only=true` to simulate only the measured region.
- `embench/simpipe/` holds the Embench board support. The triggers mark the
  ROI, and `CPU_MHZ=1` keeps the runs short enough for detailed simulation.
- `dhrystone/util.h` replaces the riscv-tests utility header.

CoreMark is built with its POSIX port and a fixed iteration count
(`SEED_METHOD=SEED_VOLATILE`, 10 iterations, about 3.5 M instructions). Because
such a short run is below CoreMark's 10-second rule for official scores, it
prints `ERROR! Must execute for at least 10 secs` and `Errors detected`. That
refers only to the run length. Correct execution is confirmed by the CRCs,
which must read:

```text
seedcrc          : 0xe9f5
[0]crclist       : 0xe714
[0]crcmatrix     : 0x1fd7
[0]crcstate      : 0x8e3a
```

These are the reference values for a 2K performance run. Simulated
performance numbers are for research, not official CoreMark scores; use
simpipe's cycle and IPC statistics.

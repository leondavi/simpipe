# Changelog

## Unreleased

### Calibration
- `ooo-medium` and `ooo-large` now have a 4- and 5-cycle load-to-use latency
  (L1D hit 3 and 4 cycles, store-to-load forwarding no slower than an L1D hit),
  matching their Cortex-A76 and modern big-core classes. CoreMark IPC rises by
  about 6-8% on `ooo-medium` and 8-10% on `ooo-large`.

### GPU
- Execution models: `exec_model = simt | its | mimd` (lockstep SIMT, Volta-style
  independent thread scheduling, or one scalar context per thread), with CLI
  (`simpipe gpu --model all`), Python and GUI support.
- Timing:
  - memory back-pressure (`mem_throttle` stall reason);
  - per-SM shared-memory banks;
  - per-address atomic serialization within a sector;
  - exact event skipping;
  - the two-level scheduler no longer deadlocks at barriers.
- New options: `atomic_unit`, `warm_caches`. Faster memory-bound and lightly loaded launches.
- Functional fixes:
  - OpenCL integer index products, unordered comparisons, `round`, `pow`, `fmod`, saturating and rounding conversions, narrow integer built-ins, `clz`/`ctz`/`popcount`;
  - portable SFU results and canonical NaNs;
  - stricter assembler;
  - Python buffer and argument checks.

### CPU and ISA
- x86-64:
  - load/store micro-ops now carry the address read before the destination register is written;
  - complete micro-op dependencies (partial registers, cmpxchg, syscall, cpuid);
  - decoder edge cases;
  - GOT relocations in relocatable objects;
  - the x87 FPU, exact (80-bit soft-float with rounding and precision
    control, every exception flag, C1, x87 NaN rules), with `fxsave`/`fxrstor`:
    musl's `printf("%f")`, `strtod`/`strtold`, C++ stream formatting and
    `long double` code now run; ST(i) operands are renamed at decode and
    `fxch` is eliminated. The transcendentals (`fsin`, `fyl2x`, `f2xm1`...)
    are not modelled;
  - SSE floating point honours every MXCSR mode (rounding control, FTZ, DAZ,
    exception flags and masks), so `fenv.h` works; unmasked exceptions stop
    with `#XM`/`#MF`;
  - `comiss`/`comisd` signal invalid on quiet NaNs, `ucomis*` do not.
- RISC-V:
  - exact directed-rounding FP addition near the top of the range;
  - assembler fixes (expression precedence, numeric local labels, `.align` padding, operand range checks);
  - `getcwd`;
  - `ecall` writes `a0`.
- In-order cores:
  - loads forward from the store buffer, and fences and atomics drain it;
  - `--max-insts` is exact per thread;
  - hardware threads have private address spaces in the shared caches.
- At most 256 cores and 256 hardware threads.

### Linux emulation
- A read-only guest file system: `--file GUEST=HOST` and `--mount GUEST=HOST`
  (Python `files=`), snapshotted before the run, plus `/dev/null`,
  `/dev/zero` and a deterministic `/dev/urandom`.
- A descriptor table: `dup`, `dup2`/`dup3`, `fcntl(F_DUPFD)`, and `EBADF` for
  descriptors that are not open.
- Signal actions and the signal mask are kept and reported. A signal whose
  default action terminates ends the program with exit code 128 + signal
  (`abort()` exits with 134); delivery to a handler stops the simulation.
- Sleeping advances the wall clocks; `clock_getres`, `sched_getaffinity`,
  `MADV_DONTNEED` zero-fill; invalid clock ids are rejected.
- The auxiliary vector adds `AT_HWCAP`, `AT_CLKTCK`, `AT_SECURE` and
  `AT_EXECFN`. Every program's startup runs 32 more instructions, which moves
  the bundled benchmarks' cycle counts by at most 0.25%.

### Pipeline view
- Truthful records for squashed micro-ops, cycle-0 fetches and branch resolve cycles.
- Kanata export in fetch order.
- An instruction filter with Hide and Dim modes.
- The memory hierarchy is drawn per core.
- Fixed-width numbers in the status banner.

## v0.1.0 (2026-12-23)

First public release of simpipe as a Rust engine with a Python API and a
native GUI. It succeeds the original Python pipeline model (kept in
`src_py/legacy`).

### Simulation
- Execution-driven CPU simulation of static Linux binaries:
  - RISC-V RV64GC with Zba, Zbb and Zicond; exact floating-point rounding and flags.
  - x86-64 with micro-op cracking, SSE2, atomic `lock` operations and fences.
  - A built-in RISC-V assembler and disassembler.
- Out-of-order cores (presets `ooo-small`, `ooo-medium`, `ooo-large`, `ideal`):
  - event-driven wakeup and a ring ROB;
  - an LSQ with store-to-load forwarding (from the store queue and the store buffer);
  - store-set memory dependence prediction;
  - configurable store-buffer drain width;
  - top-down accounting.
- In-order and multithreaded cores (`inorder-scalar`, `inorder-dual`, `simpipe-mt`):
  - RR, EVENT, COARSE and ICOUNT thread policies;
  - a store buffer;
  - calibrated load-to-use latency.
- Branch prediction: TAGE, gshare, tournament and bimodal, with BTB, RAS and indirect predictor.
- Memory hierarchy:
  - L1I/L1D/L2/L3 caches with MSHRs and replacement policies;
  - next-line and stride prefetchers behind a prefetch queue;
  - a banked DRAM model with time-ordered activates (tRRD/tFAW) and per-channel write batching.
- An open SIMT GPU model:
  - a warp-based ISA with automatic reconvergence and LRR/GTO/two-level schedulers;
  - sectored caches, shared-memory bank conflicts and atomics;
  - occupancy limits, a CTA dispatch rate and kernel launch overhead.
- OpenCL C kernels run on the GPU through an SPIR-V front end (open-source clang, no vendor tools).
- SMARTS sampling, warm-up and fast-forward, Kanata pipeline traces, and gem5 trace replay of the original model.

### Performance
- Reservation calendars with a moving floor and interval bookings: memory-bound runs are about 15x faster.
- Per-core idle skipping and allocation-free hot paths.
- GPU SMs simulate on several host threads (`simpipe gpu -t N`).
- `simpipe sweep -j N` runs programs and configurations in parallel; the Python API releases the GIL.
- Results are bit-identical for any host thread count.

### Interfaces
- CLI: `run`, `exec`, `trace`, `sweep`, `asm`, `disasm`, `gpu`, `opencl`, `presets`, `config`.
- Python: `import simpipe` (presets, overrides, stepping, statistics, sweeps, GPU and OpenCL kernels).
- Native GUI:
  - a live pipeline diagram with an instruction filter, cycle or instruction stepping, and a top-down dashboard;
  - per-core memory hierarchy, code hot spots, registers and parameter sweeps;
  - an import wizard and GPU views.
- Strict configuration validation with clear errors (unknown keys, impossible values).

### Validation
- Analytic timing tests for widths, latencies, window limits, branch costs, memory ordering and DRAM behavior.
- Self-checks of all 38 bundled benchmarks (CoreMark, Dhrystone, Embench-IoT) on both ISAs.
- Determinism tests across host thread counts and idle skipping.

### Known limitations
See "Limitations" in the README and "Known simplifications" in the GPU README. Notable ones:
- correct-path-only execution;
- zero-bubble taken branches on BTB hits;
- no x87, pthreads or file I/O in the Linux emulation;
- a single unsliced GPU L2 without an interconnect model.

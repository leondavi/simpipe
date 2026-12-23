# Changelog

## Unreleased

### Calibration
- `ooo-medium` and `ooo-large` now have a 4- and 5-cycle load-to-use latency
  (L1D hit 3 and 4 cycles, store-to-load forwarding no slower than an L1D hit),
  matching their Cortex-A76 and modern big-core classes. CoreMark IPC rises by
  about 6-8% on `ooo-medium` and 8-10% on `ooo-large`.
- Branch misprediction cost per core class: a mispredicted branch's successor
  is fetched 10 cycles after it on `ooo-small` (Silvermont), 11 on
  `ooo-medium` (Cortex-A76) and 17 on `ooo-large` (Golden Cove; 10-cycle
  frontend). In-order cores lose 2 fetch cycles on `inorder-scalar` (classic
  5-stage) and 6 on `inorder-dual` (Cortex-A55 / SiFive U74).
- Two-level BTB timing (`bpred.btb_l0_entries`, `bpred.btb_bubble`): taken
  branches outside a small zero-bubble level-0 BTB cost a fetch bubble.
  Presets follow published measurements (`ooo-small` 32/2, `ooo-medium` 16/1,
  `ooo-large` 128/1, `inorder-dual` 48/2); `inorder-scalar` and `ideal` stay
  bubble-free.
- One integer and one FP divider per core, in their own pools: a divide no
  longer blocks the multiplier or an FP unit, and wide cores no longer get a
  divider per multiplier. Functional-unit operations take an optional issue
  `interval` (partially pipelined units); `ooo-large` uses Golden Cove divider
  timings.
- Branch predictors train at commit by default (`bpred.update_at`), with the
  table indices of their prediction.
- Combined effect on the bundled CoreMark, Dhrystone and Embench binaries
  (geometric-mean IPC, RISC-V / x86): `ooo-small` -3.2% / -2.7%, `ooo-medium`
  -4.1% / -4.1%, `ooo-large` -3.1% / -1.7%, `inorder-dual` -2.1% / -1.7%,
  `inorder-scalar` +0.9% / +0.8%, `ideal` 0% / +2.2% (macro-fusion and
  dividers), `simpipe-mt` +0.1% / 0%. Committed instructions and exit codes are
  unchanged.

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
  - GOT relocations in relocatable objects.
- RISC-V:
  - exact directed-rounding FP addition near the top of the range;
  - assembler fixes (expression precedence, numeric local labels, `.align` padding, operand range checks);
  - `getcwd`;
  - `ecall` writes `a0`.
- Out-of-order core: x86 macro-fusion of a flag-setting ALU instruction with
  the following conditional branch (`ooo.macro_fusion`).
- Branch prediction: per-thread return address stacks; direct-mapped tables
  fold the upper PC bits into their index, so 4-byte aligned code uses every
  entry.
- In-order cores:
  - `coarse` thread policy: `switch_quantum` and `switch_penalty`;
  - decode-time branch redirects count as frontend-bound, not bad speculation;
  - loads forward from the store buffer, and fences and atomics drain it;
  - `--max-insts` is exact per thread;
  - hardware threads have private address spaces in the shared caches.
- At most 256 cores and 256 hardware threads.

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

# Changelog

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

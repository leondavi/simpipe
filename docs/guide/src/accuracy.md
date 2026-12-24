---
title: Accuracy and validation
description: How simpipe is validated - functional correctness against native execution, timing against first principles, the GPU suite and sampling error - and the modelling limitations to keep in mind.
lede: A simulator is only useful if you know how far to trust it. simpipe's accuracy claims are automated tests in the repository, and its limitations are stated plainly so that results are interpreted correctly.
---

## Methodology

simpipe is validated at three levels.

{.steps}
1. **Functional correctness.** The frontends execute programs exactly. Compiled C programs (musl libc, `printf`, `qsort`, libm, SSE2 doubles, x87 `long double`, CRC, sorting, matrix multiplication) must produce byte-identical output and exit codes to native execution. CoreMark, Dhrystone and the 17 Embench-IoT programs pass their own self-checks on both ISAs. RISC-V vector programs compiled by clang (auto-vectorized loops, intrinsics with fault-only-first loads, half-precision code) print the same output as QEMU and as scalar builds of the same sources, at VLEN 128, 256, 512 and 1024; every OP-V instruction form encodes exactly as the GNU assembler does. RISC-V floating point (F, D, Zfh and the vector unit) gives exact IEEE 754 results and exception flags in all five rounding modes; vector reductions run in element order, a legal order for the unordered forms. Every timing configuration must commit exactly the functional instruction count (for programs whose control flow does not depend on the simulated time they read, see [determinism](#determinism)).
2. **Timing against first principles.** Microbenchmarks in `src_rs/simpipe-core/tests/timing_validation.rs` have throughput derived by hand from each configuration (widths, latencies, unit counts, cache and DRAM timings). The models must match within a stated tolerance.
3. **Behaviour.** Directional effects that every architect expects are tested: random branches mispredict about half the time, more MSHRs give more memory-level parallelism, multithreading hides dependency stalls, sampling agrees with full detail.

Run the whole suite yourself:

```shell
cargo test --workspace --release
maturin develop && pytest
```

## Timing validation

| Test | Expected | Checked |
|---|---|---|
| Dependent ALU chain (out-of-order) | 1 op/cycle | within 5% |
| Independent operations on small, medium and large out-of-order cores | Fetch-block, width and ALU bound computed from the configuration | within 2% |
| Dependent `mul` and non-pipelined `div` chains | 1/3 and 1/18 op/cycle | within 6 to 8% |
| Load-to-use chain | AGU plus L1 latency per load | within 6%; measured latency exact |
| In-order load-to-use chain | 2 cycles per load (scalar), 3 (dual-issue) | within 0.05 cycles |
| Store-to-load forwarding latency | AGU plus `store_forward_latency` plus one ALU op per iteration | within 0.5 cycles |
| Store-buffer drain and fetch buffer | `store_drain_width` stores per cycle; IPC of 4 (the fetch width) on independent operations | within 0.02 |
| In-order scalar and dual-issue width, no-bypass chain | at most 1, at most 2, and 1/(stages) | pass |
| Fine-grained multithreading hides dependency stalls | 4 threads more than 2.5 times one thread | pass |
| Random versus perfect branch prediction | About 50% mispredictions; perfect at least 1.3 times faster | pass |
| Store-to-load forwarding | One forward per iteration | pass |
| Store-set learning | Violations at least 1 and at most 4; conservative policy 0 | pass |
| DRAM latency and memory-level parallelism | Misses above 80 cycles; 16 MSHRs much faster than 1 | pass |
| Row-buffer locality | Sequential access much faster than conflicting rows | pass |
| DRAM controller against a cycle-by-cycle FR-FCFS reference controller (`mem/dram_ref.rs`): random, 4 and 16 streams, CPU and GPU DRAM, up to 75% of capacity | Reference mean read latency | reads within 8%; with a third of the requests writes within 20%; saturation bandwidth within 7% |
| DRAM idle latencies per page policy, refresh, tWTR, tRRD/tFAW under out-of-order booking | Closed-form values | exact |
| DRAM bank groups: back-to-back columns, activates and write-to-read in the same and in different bank groups | tCCD_L and tCCD_S, tRRD_L and tRRD_S, tWTR_L and tWTR_S | exact |
| DRAM bank groups with equal short and long timings | The same completion cycles as without groups (only the address mapping changes) | exact |
| DRAM controller with bank groups against the reference controller (DDR4-3200 and DDR5-4800 presets at 3 GHz): random accesses up to 60% of the activate rate, 4 and 16 streams up to 75% of the bus | Reference mean read latency | reads within 10%; with a third of the requests writes within 25%. Near the activate limit the model is pessimistic (up to +17% at 75%): it books each activate as its request arrives and cannot slip a later request of another bank group into a tRRD_L gap |
| DRAM presets: idle row-miss latency at 2, 3 and 4.5 GHz | Their nanosecond values converted to core cycles | exact |
| DRAM timings and the core clock: pointer chase missing every cache at 1.5, 3 and 6 GHz | DRAM read latency constant in nanoseconds; with timings in core cycles the cycles do not change | within 3%; exact |
| Streaming bandwidth versus footprint (four streams 256 KiB apart) | Flat in the problem size | within 15% of the best, above 55% of the peak |
| SMARTS sampling on a two-phase program | Full-detail IPC | within 6% (0.2% on the kernel suite) |
| GPU streaming copy, 64K to 1M elements | DRAM bandwidth bound | at least the bound, at most 1.75 times it plus 2,000 cycles |
| Independent RISC-V vector instructions at every SEW, LMUL 1 to 8, VLEN 128 to 512 and datapath 64 to 256 bits, out-of-order and in-order | `LMUL x VLEN / datapath_bits` beats each, one beat per cycle (plus the loop branch in order) | within 3% |
| Dependent vector chains, ordered and unordered FP reductions, partial and fractional vectors | Unit latency per instruction; one `vec_fp` latency per element of an ordered reduction; one beat for a vector shorter than the datapath | within 5% |
| Unit-stride vector loads | One access per cache line and pair of registers, two load units | within 5%; access count exact |

You can reproduce several of these effects in a few seconds with the [teaching labs](teaching.html): branch predictors (Lab 3), MSHRs (Lab 5), store sets (Lab 6) and multithreading (Lab 7).

## GPU validation

The GPU suite checks closed-form results:

- SIMD efficiency under divergence matches the analytic value;
- local-memory bank conflicts are 0, 2 and 62 for strides of 1, 2 and 32 words;
- a coalesced Sub-Group (SG) moves 4 sectors and a strided SG 32;
- a dependent chain takes N times the latency;
- DRAM traffic equals the analytic minimum, writes included (dirty L2 lines are written back when a launch ends), and tiled matrix multiplication moves far less data than the naive version;
- 16-bit float arithmetic and conversions are correctly rounded (checked against exact integer arithmetic), and matrix-unit tiles match a scalar reference bit for bit; the matrix unit issues at `ceil(M*N*K / rate)` cycles per tile and a dependent chain adds its latency;
- the per-instruction profile adds up exactly to the issue-slot breakdown;
- atomics to one address serialize;
- every kernel's results are bit-exact.

## Sampling accuracy

SMARTS-style sampling measures short units in detail with functionally warmed caches and predictors in between; each unit is preceded by 5,000 instructions of detailed, unmeasured warm-up that refills the pipeline. On the bundled kernel suite (35 million instructions), sampling 10,000-instruction units every 200,000 instructions estimates an IPC of 1.2871, against 1.2896 for the full detailed run (0.2% low). The reported 95% confidence interval (plus or minus 15.6% of CPI here) is a conservative statistical bound driven by strong program phases; take more units to tighten it.

## Determinism

The same binary and configuration always produce the same cycle count, on any host. System calls are emulated deterministically: time is simulated (below), `getrandom` and `/dev/urandom` use a fixed seed, and the only host files a program can see are those listed with `--file` or `--mount`, read once before the run; what it writes stays in memory. Caches start cold, and nothing depends on host timing. This makes results reproducible and comparable across machines, and lets course staff publish expected answers.

Programs see simulated time. The cycle counters (RISC-V `cycle` and `mcycle`, x86-64 `rdtsc`) count core cycles of the timing model. The time counters and calls (RISC-V `time`, `clock_gettime`, `gettimeofday`, `time`, `times`, `sysinfo`) count simulated nanoseconds: cycles divided by `freq_ghz`, in integer arithmetic, plus any time the program slept. `instret` counts instructions. A benchmark that times itself, such as CoreMark or Dhrystone, therefore reports the time and score of the configuration it ran on.

- **Which cycle an instruction sees.** Execution is functional-first: an instruction executes when the core's fetch stage first asks for it, and reads the cycle of that moment. That is before an instruction-cache miss on it is served, and earlier than its commit by at most the pipeline's fetch-to-commit latency. Two reads in program order never go backwards, and the difference between two distant reads is the simulated time between them.
- **Untimed phases.** Parts of a run executed without the timing model count one cycle per instruction: `--fast-forward`, `--warmup`, skipping to the region of interest, sampling's functional warming, and the rest of a program after its region of interest.
- **Functional runs.** `simpipe exec`, `sp.execute` and checkpointing count one cycle, and one nanosecond, per instruction.
- **Threads.** The threads of a multithreaded process (`sim.multithreaded`) read one clock: the global cycle at the fetch of each reading, whatever core or hardware thread runs them, and in untimed phases the instructions of all threads. Futex timeouts do not use it: a timed wait expires only when every live thread is blocked, so programs that poll with timeouts cannot deadlock.
- **The consequence.** A program whose output or control flow depends on the time it reads (it prints elapsed time, or loops until some time has passed) can print different text, or execute a different number of instructions, on different configurations. Everything else is identical under every configuration.

## Speed

On one core of an Apple M4 laptop, with a release build: about 120 to 150 million instructions per second for functional execution of RISC-V programs and 50 to 60 million for x86-64, 6 to 12 million for a detailed 4-wide out-of-order core (`ooo-medium`) on the bundled benchmarks, and about 130 to 160 million thread-instructions per second for compute-bound GPU kernels on one host thread (`simpipe gpu -t N` simulates the Compute Units (CUs) of a large GPU on several threads). Programs that miss in the caches most of the time simulate much more slowly, because every miss, MSHR and DRAM bank is modelled cycle by cycle; use `--max-insts`, `--warmup` with `--fast-forward`, or `--sample` for long memory-bound runs.

## Limitations

These are deliberate modelling choices. Keep them in mind when you interpret results.

| Area | Limitation |
|---|---|
| **Wrong path** | Off by default: a misprediction costs fetch blocking until the branch resolves plus the redirect penalty, and the wrong path does not touch the caches. `ooo.wrong_path = true` fetches and executes it on the out-of-order core (see [wrong-path execution](results.html#wrong-path-execution)); the predictor tables and the BTB are only read on the wrong path, and it stops at system calls and other serializing instructions. The in-order core has no wrong path |
| **Multi-core** | Multithreaded programs (`--multithreaded`) share memory, with a MESI or MOESI directory and an optional crossbar, ring or mesh interconnect. Functional execution stays sequentially consistent in fetch order: a store is visible to other threads when it is fetched, and coherence decides only timing. The directory is unbounded, context switches and system calls take no operating-system time, and creating processes (`fork`) is not supported. See [Multithreaded programs](multicore.html#limitations) |
| **System** | User-mode Linux emulation only: no operating system, devices, interrupts or virtual memory effects (no TLBs) |
| **RISC-V vector** | Every RVV 1.0 instruction except `vfrec7.v` and `vfrsqrt7.v` (which stop with an "unsupported vector instruction" error). Agnostic tail and mask elements are left undisturbed. The vector unit is a beat model: no chaining inside a register, a vector memory access per cache line and register pair (segment accesses: per line and pair of fields), and `vl`/`vtype` known at rename (no `vsetvli` serialization). Vector accesses that cross a line touch only their first line, like scalar ones. A micro-op lists at most three sources, so a dependency can be dropped: a masked, mask-undisturbed vector-vector instruction keeps `vs2`, `vs1` and the mask but not its old destination; a multiply-add keeps its three vector operands but not the mask; a two-register indexed store keeps its data and index registers but not its base address register; a masked, mask-undisturbed indexed load keeps the base, index and mask but not its old destination; tail-undisturbed loads do not wait for their old destination. `simpipe exec` (functional only) uses VLEN 128 |
| **x86-64** | No AVX/VEX, SSE3 and later, or 0F38/0F3A opcodes, and no x87 transcendentals (`fsin`, `fyl2x`, `f2xm1` and others); the rest of the x87 FPU is modelled exactly in 80-bit precision. The decode front end (instruction length, micro-op cache) is reduced to width parameters; macro-fusion of a flag-setting instruction with a conditional branch is modelled at rename and commit |
| **GPU** | Ideal instruction fetch, no constant cache, a classic SIMT stack by default (independent thread scheduling and MIMD execution are optional models, with simplified convergence barriers and collectives), coherent global memory by default (a relaxed model with stale L1 reads and fences is optional), and one L2 with port contention by default (`l2_slices` splits it into address-interleaved slices behind a crossbar, `xbar`, with per-port bandwidth and latency; see [L2 slices and the crossbar](gpu-simt.html#l2-slices-and-the-crossbar)). Caches start cold at every launch unless `warm_caches` is set |
| **OpenCL** | A subset of OpenCL C 1.2: no `double`, 64-bit integer arithmetic, images or `printf`. See [OpenCL kernels](opencl.html#supported-opencl-c) |

## How simpipe compares

simpipe complements established simulators:

- **gem5** offers full-system simulation and broad ISA coverage, at much higher complexity and lower speed. Use it when the operating system, devices or virtual memory matter.
- **ChampSim** and **Sniper** are trace-driven or interval-based and suited to large studies of caches and predictors.
- **GPGPU-Sim** and **Accel-Sim** model commercial GPUs in detail and run CUDA programs.

simpipe sits between them: execution-driven and cycle-level, yet small, fast and easy to modify, with an open GPU that suits teaching and early-stage research.

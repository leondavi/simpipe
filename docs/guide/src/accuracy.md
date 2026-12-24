---
title: Accuracy and validation
description: How simpipe is validated - functional correctness against native execution, timing against first principles, the GPU suite and sampling error - and the modelling limitations to keep in mind.
lede: A simulator is only useful if you know how far to trust it. simpipe's accuracy claims are automated tests in the repository, and its limitations are stated plainly so that results are interpreted correctly.
---

## Methodology

simpipe is validated at three levels.

{.steps}
1. **Functional correctness.** The frontends execute programs exactly. Compiled C programs (musl libc, `printf`, `qsort`, libm, SSE2 doubles, x87 `long double`, CRC, sorting, matrix multiplication) must produce byte-identical output and exit codes to native execution. CoreMark, Dhrystone and the 17 Embench-IoT programs pass their own self-checks on both ISAs. Every timing configuration must commit exactly the functional instruction count.
2. **Timing against first principles.** Microbenchmarks in `src_rs/simpipe-core/tests/timing_validation.rs` have throughput derived by hand from each configuration (widths, latencies, unit counts, cache and DRAM timings). The models must match within a stated tolerance.
3. **Behaviour.** Directional effects that every architect expects are tested: random branches mispredict about half the time, more MSHRs give more memory-level parallelism, multithreading hides dependency stalls, sampling agrees with full detail.

Run the whole suite yourself:

```shell
cargo test --workspace --release
maturin develop --release && pytest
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
| Streaming bandwidth versus footprint (four streams 256 KiB apart) | Flat in the problem size | within 15% of the best, above 55% of the peak |
| SMARTS sampling on a two-phase program | Full-detail IPC | within 6% (0.2% on the kernel suite) |
| GPU streaming copy, 64K to 1M elements | DRAM bandwidth bound | at least the bound, at most 1.75 times it plus 2,000 cycles |

You can reproduce several of these effects in a few seconds with the [teaching labs](teaching.html): branch predictors (Lab 3), MSHRs (Lab 5), store sets (Lab 6) and multithreading (Lab 7).

## GPU validation

The GPU suite checks closed-form results:

- SIMD efficiency under divergence matches the analytic value;
- local-memory bank conflicts are 0, 2 and 62 for strides of 1, 2 and 32 words;
- a coalesced Sub-Group (SG) moves 4 sectors and a strided SG 32;
- a dependent chain takes N times the latency;
- DRAM traffic equals the analytic minimum, and tiled matrix multiplication moves far less data than the naive version;
- atomics to one address serialize;
- every kernel's results are bit-exact.

## Sampling accuracy

SMARTS-style sampling measures short units in detail with functionally warmed caches and predictors in between; each unit is preceded by 5,000 instructions of detailed, unmeasured warm-up that refills the pipeline. On the bundled kernel suite (35 million instructions), sampling 10,000-instruction units every 200,000 instructions estimates an IPC of 1.2871, against 1.2896 for the full detailed run (0.2% low). The reported 95% confidence interval (plus or minus 15.6% of CPI here) is a conservative statistical bound driven by strong program phases; take more units to tighten it.

## Determinism

The same binary and configuration always produce the same cycle count, on any host. System calls are emulated deterministically: time is derived from the retired instruction count, `getrandom` and `/dev/urandom` use a fixed seed, and the only host files a program can see are those listed with `--file` or `--mount`, read once before the run. Caches start cold, and nothing depends on host timing. This makes results reproducible and comparable across machines, and lets course staff publish expected answers.

## Speed

On one core of an Apple M4 laptop, with a release build: about 120 to 150 million instructions per second for functional execution of RISC-V programs and 50 to 60 million for x86-64, 6 to 12 million for a detailed 4-wide out-of-order core (`ooo-medium`) on the bundled benchmarks, and about 130 to 160 million thread-instructions per second for compute-bound GPU kernels on one host thread (`simpipe gpu -t N` simulates the Compute Units (CUs) of a large GPU on several threads). Programs that miss in the caches most of the time simulate much more slowly, because every miss, MSHR and DRAM bank is modelled cycle by cycle; use `--max-insts`, `--warmup` with `--fast-forward`, or `--sample` for long memory-bound runs.

## Limitations

These are deliberate modelling choices. Keep them in mind when you interpret results.

| Area | Limitation |
|---|---|
| **Wrong path** | Wrong-path instructions are not executed. A misprediction costs fetch blocking until the branch resolves plus the redirect penalty, but the wrong path does not pollute caches or predictors |
| **Multi-core** | Cores run independent programs. Caches are not coherent, and memory is not shared between cores. Multithreaded programs (pthreads) are not supported |
| **System** | User-mode Linux emulation only: no operating system, devices, interrupts or virtual memory effects (no TLBs) |
| **RISC-V floating point** | Arithmetic uses round-to-nearest-even; conversions honour every rounding mode. The inexact flag is set for conversions only |
| **x86-64** | No AVX/VEX, SSE3 and later, or 0F38/0F3A opcodes, and no x87 transcendentals (`fsin`, `fyl2x`, `f2xm1` and others); the rest of the x87 FPU is modelled exactly in 80-bit precision. The decode front end (instruction length, micro-op cache) is reduced to width parameters; macro-fusion of a flag-setting instruction with a conditional branch is modelled at rename and commit |
| **GPU** | Ideal instruction fetch, no constant cache, a classic SIMT stack by default (independent thread scheduling and MIMD execution are optional models, with simplified convergence barriers and collectives), and a single L2 with port contention but no interconnect model. Caches start cold at every launch unless `warm_caches` is set |
| **OpenCL** | A subset of OpenCL C 1.2: no `double`, 64-bit integer arithmetic, images or `printf`. See [OpenCL kernels](opencl.html#supported-opencl-c) |

## How simpipe compares

simpipe complements established simulators:

- **gem5** offers full-system simulation and broad ISA coverage, at much higher complexity and lower speed. Use it when the operating system, devices or coherent shared memory matter.
- **ChampSim** and **Sniper** are trace-driven or interval-based and suited to large studies of caches and predictors.
- **GPGPU-Sim** and **Accel-Sim** model commercial GPUs in detail and run CUDA programs.

simpipe sits between them: execution-driven and cycle-level, yet small, fast and easy to modify, with an open GPU that suits teaching and early-stage research.

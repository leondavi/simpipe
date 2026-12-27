---
title: Accuracy and validation
description: How simpipe is validated (functional correctness against native execution, timing against first principles, the GPU suite and sampling error) and the modelling limitations to keep in mind.
lede: A simulator is only useful if you know how far to trust it. Every accuracy claim on this page is backed by an automated test in the repository, and the limitations are spelled out, so you can read your results with the right amount of confidence.
---

The short version: programs compute exactly what they compute natively, timing matches hand-derived values and reference models within stated tolerances, and you can rerun every check yourself with a couple of commands. The sections below show each test, what it expects and how close the models get.

## Methodology

simpipe is checked at three levels, from "does the program compute the right thing?" to "does the machine behave the way an architect expects?".

{.steps}
1. **Functional correctness.** The frontends execute programs exactly. Compiled C programs (musl libc, `printf`, `qsort`, libm, SSE2 doubles, x87 `long double`, CRC, sorting, matrix multiplication) must produce the same output, byte for byte, and the same exit codes as native execution. CoreMark, Dhrystone and the 17 Embench-IoT programs pass their own self-checks on both ISAs. The Benchmarks Game and MachSuite programs print the same checksums on RISC-V, on x86-64 and natively. RISC-V vector programs compiled by clang (auto-vectorized loops, intrinsics with fault-only-first loads, half-precision code) print the same output as QEMU and as scalar builds of the same sources, at VLEN (the vector register length, in bits) 128, 256, 512 and 1024. Every OP-V instruction form encodes exactly as the GNU assembler does. RISC-V floating point (F, D, Zfh and the vector unit) gives exact IEEE 754 results and exception flags in all five rounding modes. Vector reductions run in element order, which is a legal order for the unordered forms. Finally, every timing configuration must commit exactly the functional instruction count (for programs whose control flow doesn't depend on the simulated time they read; see [determinism](#determinism)).
2. **Timing against first principles.** The microbenchmarks in `src_rs/simpipe-core/tests/timing_validation.rs` have a throughput you can derive by hand from the configuration (widths, latencies, unit counts, cache and DRAM timings), and the models must match it within a stated tolerance.
3. **Behaviour.** The directional effects every architect expects are tested too: random branches mispredict about half the time, more MSHRs give more memory-level parallelism, multithreading hides dependency stalls, and sampling agrees with full detail.

You can run the whole suite yourself:

```shell
cargo test --workspace --release
maturin develop && pytest
```

## Timing validation

Each row below is one test. Its expectation is either closed-form (a formula you can evaluate from the configuration) or the result of a reference model. Where a tolerance is given, the test fails outside it.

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
| DRAM precharge after a write (CWL + burst + tWR) and after a read (tRTP); bus busy counters | Closed-form values | exact |
| DRAM bank groups: back-to-back columns, activates and write-to-read in the same and in different bank groups | tCCD_L and tCCD_S, tRRD_L and tRRD_S, tWTR_L and tWTR_S | exact |
| DRAM bank groups with equal short and long timings | The same completion cycles as without groups (only the address mapping changes) | exact |
| DRAM controller with bank groups against the reference controller (DDR4-3200 and DDR5-4800 presets at 3 GHz): random accesses up to 60% of the activate rate, 4 and 16 streams up to 75% of the bus | Reference mean read latency | reads within 10% (streams at 75% of the bus within 15%); with a third of the requests writes within 25%. Near the activate limit the model is pessimistic (up to +17% at 75%): it books each activate as its request arrives and cannot slip a later request of another bank group into a tRRD_L gap |
| DRAM presets: idle row-miss latency at 2, 3 and 4.5 GHz | Their nanosecond values converted to core cycles | exact |
| DRAM timings and the core clock: pointer chase missing every cache at 1.5, 3 and 6 GHz | DRAM read latency constant in nanoseconds; with timings in core cycles the cycles do not change | within 3%; exact |
| Streaming bandwidth versus footprint (four streams 256 KiB apart) | Flat in the problem size | within 15% of the best, above 55% of the peak |
| SMARTS sampling on a two-phase program | Full-detail IPC | within 6% (0.2% on the kernel suite) |
| GPU streaming copy, 64K to 1M elements | DRAM bandwidth bound | at least the bound, at most 1.8 times it plus 2,000 cycles (up to 1.76 measured) |
| Independent RISC-V vector instructions at every SEW, LMUL 1 to 8, VLEN 128 to 512 and datapath 64 to 256 bits, out-of-order and in-order | `LMUL x VLEN / datapath_bits` beats each, one beat per cycle (plus the loop branch in order) | within 3% |
| Dependent vector chains, ordered and unordered FP reductions, partial and fractional vectors | Unit latency per instruction; one `vec_fp` latency per element of an ordered reduction; one beat for a vector shorter than the datapath | within 5% |
| Unit-stride vector loads | One access per cache line and pair of registers, two load units | within 5%; access count exact |
| Timed futex wait and `nanosleep` of 1 ms in a two-thread program at 3 GHz (`tests/threads.rs`), on one and on two contexts | 3,000,000 cycles blocked while the other thread keeps running | exact |
| Operating-system costs (`sim.os.*`) | `os_cycles` equal to the cost times the number of context switches or futex wake-ups | exact |
| Bounded coherence directory of 64 entries, two cores reading 64 lines each | 64 evictions and 64 back-invalidations; the evicted lines miss again in the core that lost them | exact |

You can reproduce several of these effects in a few seconds with the [teaching labs](teaching.html): branch predictors (Lab 3), MSHRs (Lab 5), store sets (Lab 6), multithreading (Lab 7), coherence and false sharing (Lab 10) and parallel scaling (Lab 11).

## GPU validation

The GPU suite works the same way, against results you can compute on paper:

- SIMD efficiency under divergence matches the analytic value.
- Local-memory bank conflicts are 0, 2 and 62 for strides of 1, 2 and 32 words.
- A coalesced Sub-Group (SG) moves 4 sectors and a strided SG 32.
- A dependent chain takes N times the latency.
- DRAM traffic equals the analytic minimum, writes included (dirty L2 lines are written back when a launch ends), and tiled matrix multiplication moves far less data than the naive version.
- 16-bit float arithmetic and conversions are correctly rounded (checked against exact integer arithmetic), and matrix-unit tiles match a scalar reference bit for bit. The matrix unit issues at `ceil(M*N*K / rate)` cycles per tile and a dependent chain adds its latency.
- Work-group barriers resume their SGs at the closed-form cycle: the last arrival, plus one, plus `barrier.release_latency` once per instance, with the fence drain for scoped barriers. SIMT, ITS (independent thread scheduling) and MIMD time a barrier consistently (`gpu/barrier_tests.rs`). The WG collectives match a scalar reference for every size, type and execution model, and the grid barrier's timing is closed-form too (`gpu/sync_tests.rs`).
- The per-instruction profile adds up exactly to the issue-slot breakdown.
- Atomics to one address serialize.
- Every kernel's results are bit-exact.

## Sampling accuracy

SMARTS-style sampling measures short units in detail and warms the caches and predictors functionally in between. Each unit is preceded by 5,000 instructions of detailed, unmeasured warm-up that refills the pipeline.

On the kernel suite (`examples/riscv/kernels.c`, 35 million instructions), sampling 10,000-instruction units every 200,000 instructions on `ooo-medium` estimates an IPC of 1.2908, against 1.2911 for the full detailed run. That's 0.03% low. `tests/sampling_accuracy.rs` requires the error to stay within 0.2%, and the full run to fall inside the reported interval.

The reported 95% confidence interval (plus or minus 15.6% of CPI here) is a conservative statistical bound. It's wide because the suite has strong program phases; take more units to tighten it. The interval doesn't cover the bias left by warming in between units, which is larger on some programs: see the [bias note](cli.html#statistical-sampling).

## Determinism

Run the same binary on the same configuration and you get the same cycle count, on any host. That's what makes results comparable across machines, and what lets course staff publish expected answers.

It holds because nothing in a run depends on the host:

- System calls are emulated deterministically.
- Time is simulated (see below).
- `getrandom` and `/dev/urandom` use a fixed seed.
- The only host files a program can see are those listed with `--file` or `--mount`. They're read once before the run, and whatever the program writes stays in memory.
- Caches start cold.

### Simulated time {#simulated-time}

Programs see simulated time, not the host's. The cycle counters (RISC-V `cycle` and `mcycle`, x86-64 `rdtsc`) count core cycles of the timing model.

The time counters and calls (RISC-V `time`, `clock_gettime`, `gettimeofday`, `time`, `times`, `sysinfo`) count simulated nanoseconds: cycles divided by `freq_ghz`, in integer arithmetic, plus any time the program slept. `instret` counts instructions. So a benchmark that times itself, such as CoreMark or Dhrystone, reports the time and score of the configuration it ran on.

- **Which cycle an instruction sees.** Execution is functional-first: an instruction executes when the core's fetch stage first asks for it, and it reads the cycle of that moment. That is before an instruction-cache miss on it is served, and earlier than its commit by at most the pipeline's fetch-to-commit latency. Two reads in program order never go backwards, and the difference between two distant reads is the simulated time between them.
- **Untimed phases.** Parts of a run executed without the timing model count one cycle per instruction: `--fast-forward`, `--warmup`, skipping to the region of interest, sampling's functional warming, and the rest of a program after its region of interest.
- **Functional runs.** `simpipe exec`, `sp.execute` and checkpointing count one cycle, and one nanosecond, per instruction.
- **Threads.** The threads of a multithreaded process (`sim.multithreaded`) share one clock. Each reading gives the global cycle at its fetch, whatever core or hardware thread runs the thread, and in untimed phases the clock counts the instructions of all threads. Timed waits and sleeps run on that clock too. A futex wait with a timeout (and so `pthread_cond_timedwait`, `pthread_mutex_timedlock` and `sem_timedwait`) returns `ETIMEDOUT` when the simulation reaches its deadline. `nanosleep` blocks only the calling thread, while the other threads keep running: 1 ms at 3 GHz is exactly 3,000,000 cycles. When every thread waits for a timer, the cores idle until the next deadline at no host cost. Threads that all block with no deadline stop the run with a deadlock error that names what each one waits for.
- **The consequence.** A program whose output or control flow depends on the time it reads (it prints elapsed time, or loops until some time has passed) can print different text, or execute a different number of instructions, on different configurations. Everything else is identical under every configuration.

## Speed

On one core of an Apple M4 laptop, with a release build, simpipe executes about 120 to 150 million instructions per second functionally for RISC-V programs and 50 to 60 million for x86-64. A detailed 4-wide out-of-order core (`ooo-medium`) runs 6 to 12 million instructions per second on the bundled benchmarks. Compute-bound GPU kernels run at about 130 to 160 million thread-instructions per second on one host thread, and `simpipe gpu -t N` simulates the Compute Units (CUs) of a large GPU on several threads.

Programs that miss in the caches most of the time simulate much more slowly, because every miss, MSHR (miss status holding register, which tracks an outstanding miss) and DRAM bank is modelled cycle by cycle. For long memory-bound runs, use `--max-insts`, `--warmup` with `--fast-forward`, or `--sample`. Many-core runs cost host time in proportion to the simulated core-cycles: see [Simulation speed with many cores](multicore.html#simulation-speed-with-many-cores).

## Limitations

Every simulator simplifies something. Here are simpipe's deliberate choices; keep them in mind when you read your results.

| Area | Limitation |
|---|---|
| **Wrong path** | Off by default: a misprediction costs fetch blocking until the branch resolves plus the redirect penalty, and the wrong path does not touch the caches. `ooo.wrong_path = true` fetches and executes it on the out-of-order core (see [wrong-path execution](results.html#wrong-path-execution)); the predictor tables and the BTB are only read on the wrong path, and it stops at system calls and other serializing instructions. The in-order core has no wrong path |
| **SMT** | Fetch serves one thread per cycle (no two-thread fetch groups), and each thread has its own fetch buffer. With `ooo.smt.bpred_history = shared` a thread's wrong path reads the shared history without changing it. Top-down slots that no thread used are split equally among the running threads. Without `--multithreaded` the CLI runs a copy of the same program on every SMT thread; different programs per thread need the Rust API (`Simulation::new_multi`). See [simultaneous multithreading](multicore.html#simultaneous-multithreading) |
| **Multi-core** | Multithreaded programs (`--multithreaded`) share memory through a MESI or MOESI directory and an optional crossbar, ring or mesh. Functional execution stays sequentially consistent in fetch order: a store is visible to other threads when it is fetched, and coherence decides only timing. Directory state and invalidated copies change when a request is simulated rather than when its messages arrive, and so do the back-invalidations of a bounded directory. The directory is unbounded unless `mem.coherence.directory_entries` is set, and the memory controllers sit behind the L3 slices without network hops unless `mem.noc.mc_placement` places them on the interconnect. There is no NUMA page placement, and the energy model does not count the interconnect. See [Multithreaded programs](multicore.html#limitations) |
| **Threads and the OS** | Context switches, system calls and futex wake-ups take no operating-system time unless `sim.os` charges them a fixed number of cycles each (timing runs only; the core statistics count those cycles as fetch-empty front-end cycles). Timed waits and sleeps run on the simulated clock. No real-time scheduling policies or priorities, no signal handlers (delivering a signal to an installed handler stops the run with an error; default actions and ignored signals work), no signals delivered to individual threads, and no new processes (`fork`). musl's `pthread_join` is counted as a futex wait rather than a join |
| **System** | User-mode Linux emulation only: no operating system, devices, interrupts or virtual memory effects (no TLBs). The stack is held to the 8 MiB `RLIMIT_STACK` that `getrlimit` reports only with `sim.strict_memory`; without it a deeper stack keeps growing where Linux would raise `SIGSEGV` (see [memory protection](running-programs.html#memory-protection)) |
| **RISC-V vector** | Every RVV 1.0 instruction except `vfrec7.v` and `vfrsqrt7.v` (which stop with an "unsupported vector instruction" error). Agnostic tail and mask elements are left undisturbed. The vector unit is a beat model: no chaining inside a register, a vector memory access per cache line and register pair (segment accesses: per line and pair of fields), and `vl`/`vtype` known at rename (no `vsetvli` serialization). Vector accesses that cross a line touch only their first line, like scalar ones. A micro-op lists at most three sources, so a dependency can be dropped: a masked, mask-undisturbed vector-vector instruction keeps `vs2`, `vs1` and the mask but not its old destination; a multiply-add keeps its three vector operands but not the mask; a two-register indexed store keeps its data and index registers but not its base address register; a masked, mask-undisturbed indexed load keeps the base, index and mask but not its old destination; tail-undisturbed loads do not wait for their old destination. `simpipe exec` (functional only) uses VLEN 128 |
| **x86-64** | No AVX/VEX, SSE3 and later, or 0F38/0F3A opcodes, and no x87 transcendentals (`fsin`, `fyl2x`, `f2xm1` and others); the rest of the x87 FPU is modelled exactly in 80-bit precision. The decode front end (instruction length, micro-op cache) is reduced to width parameters; macro-fusion of a flag-setting instruction with a conditional branch saves a rename slot and a commit slot, but the branch keeps its own reorder-buffer entry, issue-queue entry and issue slot |
| **GPU** | Ideal instruction fetch, no constant cache, a classic SIMT stack by default (independent thread scheduling and MIMD execution are optional models, with simplified convergence barriers and collectives), coherent global memory by default (a relaxed model with stale L1 reads and fences is optional), and one L2 with port contention by default (`l2_slices` splits it into address-interleaved slices behind a crossbar, `xbar`, with per-port bandwidth and latency; see [L2 slices and the crossbar](gpu-simt.html#l2-slices-and-the-crossbar)). Caches start cold at every launch unless `warm_caches` is set |
| **GPU synchronization** | The barrier unit has no limit on concurrent barrier instances and no arrival latency: an SG arrives in the cycle it issues the barrier, and a release costs one cycle plus `barrier.release_latency` after the last arrival (and the fence drain of a scoped barrier). Atomics are always performed at the L2, whatever their scope, and `.sc` orders like `.acq_rel`. WG collectives work on 32-bit `int`, `uint` and `float`. Cooperative launches (`grid.sync`) are direct launches only: `Device.begin` (a stepped launch from Python), launch plans and streams cannot launch cooperatively |
| **OpenCL** | A subset of OpenCL C 1.2, plus the work-group functions and scoped fences: no `double`, images or `printf`; `long` and `ulong` live in registers only (no `long` buffers or 64-bit atomics), and 64-bit division is limited to 32-bit operands. Sums, differences and products of `int` values cast to 64 bits are exact; only 64-bit loop counters stepped by a constant or a signed value (and sums with them) are assumed to stay within 32 bits, as OpenCL C assumes for `int`: a genuine `long` counter that leaves the `int` range is computed in 32 bits. See [OpenCL kernels](opencl.html#supported-opencl-c) and [64-bit integers](opencl.html#64-bit-integers) |

## How simpipe compares

simpipe is meant to sit alongside the established simulators, not replace them:

- **gem5** offers full-system simulation and broad ISA coverage, at the price of much higher complexity and lower speed. Reach for it when the operating system, devices or virtual memory matter.
- **ChampSim** and **Sniper** are trace-driven or interval-based, and suit large studies of caches and predictors.
- **GPGPU-Sim** and **Accel-Sim** model commercial GPUs in detail and run CUDA programs.

simpipe sits between them: execution-driven and cycle-level, yet small, fast and easy to modify, with an open GPU design that suits teaching and early-stage research.

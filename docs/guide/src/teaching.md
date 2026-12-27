---
title: Teaching with simpipe
description: Twelve ready-to-use computer architecture labs on hazards and forwarding, ILP, branch prediction, caches and prefetching, memory-level parallelism, memory disambiguation, multithreading, SIMT divergence, GPU memory, cache coherence and false sharing, scaling a parallel program, and GPU barriers and load imbalance, each with commands, expected observations and discussion questions.
lede: simpipe was built for the lecture hall as much as for research. Each lab below takes one idea and gives you a small program that makes it visible, a handful of commands and a set of discussion questions. The numbers on this page come from a release build. Results are deterministic: the same version, program and preset give the same cycles on any machine, so students can check their runs against a reference run by their instructor. Timing models improve between releases, so rerun a lab to refresh its numbers.
---

## Before the first lab

Students need two things: simpipe itself and a copy of the repository for the lab files. No compiler or cross toolchain is needed: every lab program is RISC-V assembly, a bundled kernel or a bundled binary.

The one-line installer gives every student the CLI and the GUI in a minute, on macOS, Linux or Windows:

```shell
curl -fsSL https://github.com/leondavi/simpipe/releases/latest/download/install.sh | sh
# Windows (PowerShell): irm https://github.com/leondavi/simpipe/releases/latest/download/install.ps1 | iex
git clone https://github.com/leondavi/simpipe && cd simpipe    # the lab files
simpipe --version
```

Run the labs from the top of the clone, so that paths such as `examples/riscv/dep_chain.s` resolve. The bundled benchmarks (`coremark`, `mt-pingpong`, `par-matmul`, ...) are found by name from anywhere. Students who prefer to build from source can run `cargo build --release -p simpipe-cli` and `cargo run --release -p simpipe-ui` in the clone instead (see [building from source](quick-start.html#build-from-source)).

Every lab works from the command line, and the GUI makes most of them visual. Load the program, choose the preset in the **Machine** picker, change parameters in the left panel, press **Apply & reset**, and watch the **Pipeline** and **Dashboard** tabs. For the multicore and GPU labs, the **Cores** tab shows every core, thread, work-group and sub-group as the run goes.

## Lab 1: Data hazards and forwarding

<ul class="lab-meta"><li>Program: <code>examples/riscv/dep_chain.s</code></li><li>Core: in-order</li><li>About 30 minutes</li></ul>

**Goals.** See read-after-write hazards stall an in-order pipeline, and measure what a bypass (forwarding) network buys.

{.steps}
1. **Read the program.** `dep_chain.s` has two loops of 2000 iterations. The first runs 8 dependent `addi a0, a0, 1` per iteration; the second runs 8 adds on 8 different registers.
2. **Run a classic 5-stage-style pipeline without forwarding.** The configuration file sets 3 execute stages, no forwarding, no branch prediction and perfect memory.

   ```shell
   simpipe run examples/riscv/dep_chain.s -c examples/configs/teaching_inorder.toml -q
   ```
3. **Turn forwarding on** and run again.

   ```shell
   simpipe run examples/riscv/dep_chain.s -c examples/configs/teaching_inorder.toml -s inorder.forwarding=true -q
   ```

**What to observe.**

| Configuration | Cycles | IPC |
|---|---|---|
| No forwarding | 88,005 | 0.455 |
| Forwarding | 52,005 | 0.769 |

Forwarding removes 36,000 cycles, 41% of the run. Ask students to account for them: how many back-to-back dependent pairs does the program contain, and how many cycles does each one wait without a bypass? In the GUI's Pipeline tab, dependent instructions sit in **Q** until their operand is ready. With forwarding, the wait shrinks.

**Discussion questions.**

1. Why does the independent loop barely change with forwarding?
2. Predict the cycle count with `-s inorder.execute_stages=5`, then check. What does pipeline depth cost without forwarding?
3. The IPC with forwarding is still below 1. Which instructions cause the remaining stalls? (Hint: `-s inorder.branch_prediction=true`.)

## Lab 2: Instruction-level parallelism

<ul class="lab-meta"><li>Program: <code>examples/riscv/dep_chain.s</code></li><li>Cores: all presets</li><li>About 30 minutes</li></ul>

**Goals.** Understand what limits IPC: dependencies, machine width and window size.

{.steps}
1. **Run the same program on every core class.**

   ```shell
   for p in inorder-scalar inorder-dual ooo-small ooo-medium ooo-large ideal; do
       simpipe run examples/riscv/dep_chain.s -p $p -q
   done
   ```
2. **Open the Pipeline view** on `inorder-scalar` and on `ooo-large` and compare the shape of the diagram in each loop.

**What to observe.**

| Preset | Cycles | IPC |
|---|---|---|
| `inorder-scalar` | 40,157 | 1.00 |
| `inorder-dual` | 30,347 | 1.32 |
| `ooo-small` | 26,399 | 1.52 |
| `ooo-medium` | 22,198 | 1.80 |
| `ooo-large` | 20,217 | 1.98 |
| `ideal` | 17,803 | 2.25 |

Even the `ideal` machine, with 16-wide everything and perfect memory, stays far below its width. Why? The dependent loop runs at one add per cycle on every machine; only the independent loop speeds up.

**Discussion questions.**

1. Estimate the IPC of each loop separately on `ooo-large`. (Hint: `--max-insts 20000` stops near the end of the first loop.)
2. Why is `inorder-dual` faster than `inorder-scalar` even though half the program is a dependency chain?
3. What would you change in the *program* to make the first loop faster on an out-of-order core? Try it: the built-in assembler makes edits instant.

## Lab 3: Branch prediction

<ul class="lab-meta"><li>Program: <code>examples/riscv/branchy.s</code></li><li>Core: <code>ooo-medium</code></li><li>About 45 minutes</li></ul>

**Goals.** Compare direction predictors and connect mispredictions to lost performance.

{.steps}
1. **Sweep the predictor.** `branchy.s` has a loop whose branch follows a pseudo-random bit, then a loop with a short periodic pattern.

   ```shell
   simpipe sweep examples/riscv/branchy.s --param bpred.kind=static_not_taken,bimodal,gshare,tournament,tage,perfect
   ```
2. **Look at the [top-down breakdown](results.html#top-down-analysis)** for `bimodal` and `tage`: `simpipe run examples/riscv/branchy.s -s bpred.kind=bimodal`.

**What to observe.**

| Predictor | Mispredictions | MPKI | Accuracy | IPC |
|---|---|---|---|---|
| `static_not_taken` | 19,502 | 215.5 | 22.0% | 0.35 |
| `bimodal` | 5,460 | 60.3 | 78.2% | 0.79 |
| `gshare` | 2,774 | 30.7 | 88.9% | 1.07 |
| `tournament` | 2,704 | 29.9 | 89.2% | 1.08 |
| `tage` | 2,538 | 28.0 | 89.8% | 1.10 |
| `perfect` | 0 | 0 | 100% | 1.84 |

History-based predictors learn the periodic branch, but nothing can learn the random one, so even TAGE leaves a large gap to `perfect`. The gap between `tage` and `perfect` is the cost of the random branch alone.

**Discussion questions.**

1. Static not-taken is right only 22% of the time. Which branches does it get wrong, and why does that make it worse than a coin flip?
2. About how many cycles does each misprediction cost on `ooo-medium`? Compute it from the `tage` and `perfect` rows.
3. Increase `ooo.mispredict_penalty` from 4 to 10 and repeat. Which predictor suffers most?
4. Rewrite the random branch as branch-free code (`slt` and arithmetic). What happens to IPC and to bad speculation?

## Lab 4: Caches, memory latency and prefetching

<ul class="lab-meta"><li>Program: <code>examples/riscv/pointer_chase.s</code></li><li>Core: <code>ooo-small</code></li><li>About 45 minutes</li></ul>

**Goals.** Feel DRAM latency, see why dependent loads can't be overlapped, and find out what a stride prefetcher can and can't do.

{.steps}
1. **Run the pointer chase.** It builds a linked list with nodes 4 KiB apart (32 MiB, larger than every cache) and follows it 20,000 times. Each load needs the previous one's result.

   ```shell
   simpipe run examples/riscv/pointer_chase.s -p ooo-small
   ```
2. **Disable the L1D stride prefetcher** and compare.

   ```shell
   simpipe run examples/riscv/pointer_chase.s -p ooo-small -s mem.l1d.prefetcher='{"kind":"none"}'
   ```

**What to observe.**

| L1D prefetcher | Cycles | IPC | Average load latency |
|---|---|---|---|
| stride (default) | 1,950,693 | 0.052 | 83.3 cycles |
| none | 2,823,661 | 0.036 | 126.4 cycles |

Top-down shows 97-98% *backend memory*, and the L1D misses almost every access. The constant 4 KiB stride lets the prefetcher fetch ahead: it saves 31% of the cycles and cuts the average load latency from 126 to 83 cycles. But almost every useful prefetch is *late* (5,603 of 5,659 in `late_prefetches` in the `--json` output): the prefetch is only one node ahead, so the walk is still bound by DRAM latency.

**Discussion questions.**

1. Estimate the DRAM latency from the cycles and the number of hops. Compare with the `dram avg latency` line.
2. Why does a bigger ROB not help this program? Check with `-s ooo.rob_size=256`.
3. Change the node stride in the source to 64 bytes (one cache line). Which cache level now holds the list, and what happens to IPC?
4. Which prefetcher would help a list whose nodes are scattered randomly?

## Lab 5: Memory-level parallelism

<ul class="lab-meta"><li>Program: <code>examples/riscv/mlp.s</code></li><li>Core: <code>ooo-medium</code></li><li>About 45 minutes</li></ul>

**Goals.** Contrast with Lab 4: when misses are *independent*, an out-of-order core can overlap them. How many it overlaps is limited by the window and by the MSHRs (miss status holding registers, which track the misses in flight).

{.steps}
1. **Sweep the ROB size and the number of L1D MSHRs.** `mlp.s` loads from pseudo-random addresses computed without memory, so the misses are independent.

   ```shell
   simpipe sweep examples/riscv/mlp.s --param ooo.rob_size=64,256 --param mem.l1d.mshrs=1,4,16
   ```
2. **Sweep the ROB alone** with 16 MSHRs: `--param ooo.rob_size=32,64,128,256,512`.

**What to observe.**

| ROB | MSHRs | Cycles | IPC |
|---|---|---|---|
| 64 | 1 | 3,856,857 | 0.047 |
| 64 | 4 | 1,084,079 | 0.166 |
| 64 | 16 | 713,998 | 0.252 |
| 256 | 1 | 3,856,857 | 0.047 |
| 256 | 4 | 1,084,079 | 0.166 |
| 256 | 16 | 492,745 | 0.365 |

| ROB (16 MSHRs) | 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|
| IPC | 0.155 | 0.252 | 0.342 | 0.365 | 0.365 |

With one or four MSHRs, the window doesn't matter, because the MSHRs limit how many misses are in flight. With 16 MSHRs, the window becomes the limit: IPC grows 2.4 times from a 32-entry to a 256-entry ROB, then flattens at 512, where the MSHRs and DRAM are the bottleneck again.

**Discussion questions.**

1. With a 256-entry ROB, 1, 4 and 16 MSHRs give 1x, 3.6x and 7.8x the performance. Why is the first step almost linear, and what limits the last one?
2. Which structure fills first in the 32-entry case? Check the dispatch stalls (`--json` or the Dashboard).
3. Combine with Lab 4: what kind of programs benefit from a 512-entry ROB?

:::tip Keep sweeps short in class
Memory-bound programs simulate more slowly because every miss is modelled. Add `--max-insts 100000` to a sweep when time is short; the trends stay the same.
:::

## Lab 6: Memory disambiguation

<ul class="lab-meta"><li>Program: <code>examples/riscv/store_forward.s</code></li><li>Core: <code>ooo-medium</code></li><li>About 30 minutes</li></ul>

**Goals.** Understand why loads may need to wait for older stores, how speculation and store-set prediction avoid most of the waiting, and what a memory-order violation costs.

{.steps}
1. **Run the three policies.** Each iteration stores to a slot whose address depends on a slow divide, then loads the same slot.

   ```shell
   for m in store_sets conservative oracle; do
       simpipe run examples/riscv/store_forward.s -s ooo.mem_dep=$m --json sf-$m.json
   done
   ```
2. **Inspect** `cores[0].stalls.memory_order_violations`, `squashed_uops` and `store_forwards` in each JSON file (or `st.core.stalls` in Python).

**What to observe.** With `store_sets`, the first load speculates past the store, gets the wrong value, and is squashed and replayed: 1 violation, 11 squashed micro-ops. The predictor then learns the pair. From then on, every load receives its data by store-to-load forwarding (3,000 forwards in 3,000 iterations, the replayed load included). The three policies end within 24 cycles of each other (54,217 against 54,193), because the divide dominates. Top-down shows 73% *backend core*.

**Discussion questions.**

1. Why is the cost of learning so small here? Design a program where `conservative` is clearly slower than `store_sets` (hint: loads that do *not* alias a slow store).
2. What does `oracle` model, and why can no real processor implement it?
3. Find the squashed micro-ops in the Pipeline view (enable **Squashed**).

## Lab 7: Multithreading

<ul class="lab-meta"><li>Program: <code>examples/riscv/dep_chain.s</code></li><li>Core: <code>simpipe-mt</code></li><li>About 45 minutes</li></ul>

**Goals.** Watch fine-grained multithreading hide pipeline latency, and compare thread-selection policies. `simpipe-mt` is the original simpipe design: a barrel processor without forwarding or branch prediction, where each hardware thread runs its own copy of the program.

{.steps}
1. **Vary the number of threads.**

   ```shell
   for t in 1 2 4; do simpipe run examples/riscv/dep_chain.s -p simpipe-mt -s inorder.threads=$t -q; done
   ```
2. **Compare policies** with 2 threads: `-s inorder.thread_policy=rr`, `event`, `coarse` and `icount`.

**What to observe.**

| Threads | Policy | Instructions | Cycles | IPC |
|---|---|---|---|---|
| 1 | any | 40,005 | 114,005 | 0.351 |
| 2 | rr | 80,010 | 132,011 | 0.606 |
| 2 | event | 80,010 | 132,011 | 0.606 |
| 2 | coarse | 80,010 | 126,010 | 0.635 |
| 2 | icount | 80,010 | 118,020 | 0.678 |
| 4 | rr, event, coarse | 160,020 | 168,023 | 0.952 |
| 4 | icount | 160,020 | 180,010 | 0.889 |

Four threads do four times the work in 1.5 times the cycles: while one thread waits for its dependency, another one issues. The policy matters most when there are just enough threads to cover the latency.

**Discussion questions.**

1. Why can a single thread reach only 0.35 IPC on this core?
2. Why does `icount` win with 2 threads but lose with 4?
3. Repeat with `-s inorder.forwarding=true`. How many threads are needed now to saturate the pipeline?
4. The `examples/configs/smt4_barrel.json` file turns off the perfect memory of `simpipe-mt`. Run a benchmark with it and compare policies when cache misses are part of the picture.

## Lab 8: SIMT divergence

<ul class="lab-meta"><li>Kernels: <code>examples/gpu/divergence_demo.simt</code>, <code>docs/guide/kernels/parity_select.simt</code></li><li>GPU: <code>edu-small</code></li><li>About 30 minutes</li></ul>

**Goals.** See how a Sub-Group (SG), the set of threads that issue one instruction together, executes a branch where its lanes disagree, find the reconvergence point, and remove the divergence with predication.

{.steps}
1. **Print the listing** and find the reconvergence point the assembler computed.

   ```shell
   simpipe gpu examples/gpu/divergence_demo.simt --grid 2 --block 64 --buffer u32:128:zero --listing
   ```
2. **Run the predicated version.**

   ```shell
   simpipe gpu docs/guide/kernels/parity_select.simt --grid 2 --block 64 --buffer u32:128:zero
   ```

**What to observe.**

| Kernel | SG instructions | SIMD efficiency | Cycles |
|---|---|---|---|
| `divergence_demo` | 120 | 71.7% | 423 |
| `parity_select` | 48 | 100.0% | 361 |

The listing says `@p0 bra EVEN  // reconverge at JOIN (pc 26)`: both 8-instruction paths run with half the lanes masked. Both kernels write 40 for even and 24 for odd threads.

**Discussion questions.**

1. Compute the SIMD efficiency of `divergence_demo` by hand from the listing. Does it match 71.7%?
2. Change the condition so that whole SGs take the same path (for example `%sgid`, the SG index, instead of the lane parity). What happens to SIMD efficiency and `divergent_branches`?
3. When is a branch better than predication? Think about long paths taken by few lanes.

## Lab 9: GPU memory

<ul class="lab-meta"><li>Kernels: <code>matmul_naive.simt</code>, <code>matmul_tiled.simt</code>, <code>strided_copy.simt</code></li><li>GPU: <code>edu-small</code>, <code>edu-tiny</code></li><li>About 60 minutes</li></ul>

**Goals.** Measure coalescing (how well neighbouring threads' accesses combine into few memory transactions), and see how tiling in local memory cuts global memory traffic. Local memory is the scratchpad that the threads of one Work-Group (WG) share, OpenCL's `__local`.

{.steps}
1. **Coalescing.** Run the strided copy with strides 1, 2 and 32.

   ```shell
   for s in 1 2 32; do
       simpipe gpu docs/guide/kernels/strided_copy.simt --grid 16 --block 256 \
           --buffer u32:131072:iota --buffer u32:4096:zero --scalar 4096 --scalar $s --show 0
   done
   ```
2. **Tiling.** Multiply two 64 x 64 matrices both ways.

   ```shell
   for k in matmul_naive matmul_tiled; do
       simpipe gpu examples/gpu/$k.simt --grid 4,4 --block 16,16 \
           --buffer f32:4096:ones --buffer f32:4096:ones --buffer f32:4096:zero --scalar 64 --show 4
   done
   ```

**What to observe.**

| Stride | Load transactions | Coalescing | Cycles |
|---|---|---|---|
| 1 | 512 | 100.0% | 1,234 |
| 2 | 1,024 | 66.7% | 1,452 |
| 32 | 4,096 | 22.2% | 3,338 |

| Kernel | Global loads | Load transactions | L1 hit rate | Cycles |
|---|---|---|---|---|
| `matmul_naive` | 16,384 | 32,768 | 47.2% | 24,024 |
| `matmul_tiled` | 1,024 | 4,096 | 34.4% | 20,653 |

Every result element is 64 (a row of ones times a column of ones), in both versions.

**Discussion questions.**

1. Why does stride 32 need exactly 8 times the load transactions of stride 1?
2. `matmul_naive` reports a coalescing efficiency above 100%. What does that mean? (See [coalescing](results.html#coalescing).)
3. Tiling cuts transactions by 8x but cycles only by 14%. Why? Repeat on `-p edu-tiny` (8 KiB L1) and with a larger matrix.
4. Compute the theoretical occupancy of `matmul_tiled` by hand from its registers and local memory, then check with `--listing` and the summary.

## Lab 10: Cache coherence and false sharing

<ul class="lab-meta"><li>Programs: <code>mt-pingpong</code>, <code>mt-falseshare</code>, <code>mt-counter</code></li><li>Cores: <code>ooo-medium</code>, 2 to 8 cores</li><li>About 45 minutes</li></ul>

**Goals.** Measure what it costs to move a cache line between cores, see false sharing (threads writing different words of the same cache line) slow down threads that share no data, and compare the MESI and MOESI protocols. The programs are bundled pthreads binaries; `--multithreaded` runs each as one process on all cores (see [Multithreaded programs](multicore.html)).

{.steps}
1. **Ping-pong.** Two threads hand a token back and forth. Run 1,000 and 2,000 round trips and take the difference, which removes start-up costs:

   ```shell
   simpipe run mt-pingpong -s cores=2 --multithreaded -- 1000
   simpipe run mt-pingpong -s cores=2 --multithreaded -- 2000
   ```
2. **False sharing.** Four threads increment their own counters, packed into one cache line or padded to a line each:

   ```shell
   simpipe run mt-falseshare -s cores=4 --multithreaded -- packed 4 5000
   simpipe run mt-falseshare -s cores=4 --multithreaded -- padded 4 5000
   ```

   Repeat with 2 and 8 threads (and `-s cores=8`).
3. **Protocols.** Run the mutex counter with each protocol: `simpipe run mt-counter -s cores=4 --multithreaded -s mem.coherence.protocol=mesi -- 4 1000`, then `moesi`.

**What to observe.**

The 1,000 extra round trips of the ping-pong add 273,709 cycles, plus 2,001 cache-to-cache transfers, 2,001 invalidations and 2,001 true-sharing coherence misses. That's two of each per round trip, one per hand-off. A hand-off costs about 137 cycles, close to the sum of a cache-to-cache read (L1 3 + L2 14 + directory 40 + the other core's L2 14 = 71 cycles) and an upgrade (L1 3 + directory 40 + the other core's probe 14 = 57 cycles).

| Threads | `packed` cycles | `padded` cycles | Slowdown |
|---|---|---|---|
| 2 | 80,596 | 46,275 | 1.7x |
| 4 | 169,311 | 48,282 | 3.5x |
| 8 | 341,965 | 49,563 | 6.9x |

With `packed`, the line moves about every second increment (10,589 invalidations for 20,000 increments with four threads), and the report classifies 10,529 coherence misses as false sharing on a single line, the counters' line. With padding, the counters never leave their cores.

| Protocol | Cycles | Transfers | Write-backs on downgrade |
|---|---|---|---|
| MESI | 707,476 | 12,206 | 7,025 |
| MOESI | 710,602 | 16,503 | 0 |

MOESI never writes a dirty line back when another core reads it, but every later reader must then get the line from its owner instead of the L3. The result is more cache-to-cache transfers. Here the two balance out: MOESI takes 0.4% more cycles than MESI, which pays for its write-backs instead. With `-s ooo.mem_dep=conservative`, which changes how the lock's loads wait for older stores, MOESI is 3.2% faster (875,977 against 904,985 cycles).

**Discussion questions.**

1. Why does the false-sharing slowdown grow with the number of threads, while the padded runs take the same time?
2. The threads never read each other's counters. Which words does the false-sharing classification compare, and why does it work at 8-byte granularity?
3. Add an interconnect: `-s mem.noc.topology=crossbar -s mem.noc.hop_latency=8`. How much longer is a ping-pong round trip, and how many network traversals does that suggest per hand-off?
4. Which traffic does MOESI save, and which does it add? For which workloads would the saving matter more?

## Lab 11: Scaling a parallel program

<ul class="lab-meta"><li>Programs: <code>par-matmul</code>, <code>par-histogram</code>, <code>par-workqueue</code> and the rest of the parallel suite</li><li>Cores: <code>ooo-medium</code>, 1 to 16 cores, mesh interconnect</li><li>About 60 minutes</li></ul>

**Goals.** Measure speedup and parallel efficiency, separate the serial part of a program from its parallel phase with Amdahl's law, and find what stops a program from scaling: contention for shared lines, a single producer, memory bandwidth. The programs are the bundled [parallel benchmark suite](multicore.html#the-parallel-benchmark-suite); each prints a checksum that must not change with the thread count.

{.steps}
1. **Speedup.** Run the matrix multiply on 1, 2, 4, 8 and 16 cores and write down the cycles of the whole run and of the region of interest (the parallel phase):

   ```shell
   for n in 1 2 4 8 16; do
     simpipe run par-matmul -s cores=$n --multithreaded -s mem.noc.topology=mesh -- $n 64 2>&1 |
       grep -E '^cycles|region of interest'
   done
   ```
2. **Amdahl.** Compute the speedups and efficiencies of both columns, then fit Amdahl's law: plot 1 / *S* against 1 / *n*, a straight line with intercept *f* (or let Python fit it):

   ```python
   import simpipe as sp
   for region in ("program", "roi"):
       res = sp.sweep_cores("par-matmul", [1, 2, 4, 8, 16], args=["{n}", "64"], region=region, mem__noc__topology="mesh")
       print(res, res.amdahl(), sep="\n")
   ```
3. **Contention.** Count 40,000 items into 256 bins with atomic adds on shared bins, then with private histograms merged once, on four cores:

   ```shell
   simpipe run par-histogram -s cores=4 --multithreaded -s mem.noc.topology=mesh -- 4 40000 atomic
   simpipe run par-histogram -s cores=4 --multithreaded -s mem.noc.topology=mesh -- 4 40000 private
   ```
4. **Task parallelism.** Run the work queue with four workers and read the per-thread lines of the multicore section: `simpipe run par-workqueue -s cores=4 --multithreaded -s mem.noc.topology=mesh -- 4 600`.
5. **The whole suite.** `python3 examples/multicore/run_suite.py` (half a minute; `--size test` for a few seconds) prints speedup, efficiency, coherence and interconnect tables for all eight programs.

**What to observe.**

| Cores | Whole run | Speedup | Region of interest | Speedup | Efficiency |
|---|---|---|---|---|---|
| 1 | 953,797 | 1.00 | 810,051 | 1.00 | 100% |
| 2 | 556,538 | 1.71 | 409,426 | 1.98 | 99% |
| 4 | 359,801 | 2.65 | 210,323 | 3.85 | 96% |
| 8 | 264,250 | 3.61 | 113,753 | 7.12 | 89% |
| 16 | 220,154 | 4.33 | 68,112 | 11.89 | 74% |

The parallel phase scales almost linearly, but the whole program doesn't. Filling the matrices and checking the result take 144,000 to 152,000 cycles on every core count, 15% of the one-core run. Amdahl's law fitted to the whole runs gives *f* = 0.174 and predicts every speedup within 0.05; no core count can beat 1 / *f* = 5.7. Fitted to the region of interest, *f* = 0.018 with a larger error. There, the overhead grows with the core count (creating more threads, more cores reading B). The Karp-Flatt metric shows this directly: it rises from 0.011 on 2 cores to 0.023 on 16.

The atomic histogram takes 689,822 cycles in its region on four cores, the private one 73,539: 9.4 times longer for the same counts. Its report shows 29,644 coherence misses against 43, and the top false-sharing lines are the bins' lines: eight bins share each 64-byte line, so threads that update different bins still take the line from each other. On one core the atomic version takes 330,319 cycles, so four cores are slower than one.

The work queue's region takes 482,817 cycles on four workers against 1,183,289 on one (2.45x). Every worker blocks on a futex (the Linux primitive a waiting thread sleeps on) 73 to 82 times. The queue is empty while the main thread, the only producer, prepares the next task. The suite's table shows the same program at 2.48 on 8 cores and 2.35 on 16.

**Discussion questions.**

1. Which part of `par-matmul` is serial? Predict the whole-run speedup on 64 cores from your fit, then measure it (`-p ooo-small` keeps the run short).
2. Why does the region of interest not fit Amdahl's law as well as the whole run? What would a fixed serial part look like in the Karp-Flatt column?
3. Pad each histogram bin to its own line. Which coherence misses would disappear, and which would remain? How does the private version avoid both?
4. How would you remove the work queue's bottleneck? Try several producers, or let each worker take a batch of tasks at a time.
5. `par-stream` speeds up slowly up to 8 cores and then jumps on 16. Use `Stats.cores_table()` and the cache lines of the report to explain both parts (compare the data size with the private L2s).

## Lab 12: Barriers and load imbalance in a work-group

<ul class="lab-meta"><li>Kernel: <code>examples/gpu/barrier_imbalance.simt</code></li><li>GPU: <code>edu-small</code> with one CU</li><li>About 40 minutes</li></ul>

**Goals.** Measure what a work-group barrier costs: the time Sub-Groups (SGs) wait for the last SG of their Work-Group (WG) to arrive, how unequal work and the SG scheduler create that wait, and what a slower barrier release adds.

The kernel runs `phases` phases. In each phase every thread runs a loop of `base + sg * extra` iterations, where `sg` is the index of its SG in the WG, and then waits at `barrier.wait`. The scalars are `phases`, `base` and `extra`. Every launch below runs one WG of 256 threads (8 SGs, 4 per scheduler) on one CU.

{.steps}
1. **Equal work.** Run with `extra = 0`, first with the default greedy-then-oldest scheduler, then with loose round robin:

   ```shell
   K=examples/gpu/barrier_imbalance.simt
   simpipe gpu $K -s num_sms=1 --grid 1 --block 256 --buffer u32:256:zero \
       --scalar 4 --scalar 32 --scalar 0 --profile 0 --show 0
   simpipe gpu $K -s num_sms=1 --grid 1 --block 256 --buffer u32:256:zero \
       --scalar 4 --scalar 32 --scalar 0 --profile 0 --show 0 -s scheduler=lrr
   ```
2. **Unequal work.** Repeat both with `--scalar 16` as the last scalar: SG 0 now runs 32 iterations per phase and SG 7 runs 144.
3. **Release latency.** Add `-s barrier.release_latency=20` to the first command (and to the unequal one).

**What to observe.** The summary's `barriers` line and the profile's `barriers:` line give the numbers below, and the [results page](results.html#work-group-barriers) explains each field. In the GUI, the GPU Dashboard's **Work-group barriers** card shows the same numbers, and the **Cores** tab shows the SGs gathering at the barrier as you step the launch. The *arrival skew* is the time from the first to the last SG arriving at a barrier instance; the *SG wait* adds up, over the SGs, the cycles each one waited.

| Run | Cycles | Arrival skew, mean / max | SG wait (SG-cycles) | Barrier slots |
|---|---|---|---|---|
| equal work, `gto` | 3,962 | 441.5 / 450 | 7,074 | 0.0% |
| equal work, `lrr` | 4,161 | 13.0 / 25 | 200 | 0.0% |
| unequal work, `gto` | 11,759 | 2,391.5 / 2,402 | 42,214 | 7.1% |
| unequal work, `lrr` | 11,435 | 1,831.5 / 1,836 | 27,516 | 7.7% |
| equal work, `gto`, release latency 20 | 4,042 | 441.5 / 450 | 7,714 | 2.0% |

With equal work, greedy-then-oldest still lets the two oldest SGs run ahead: the profile's "SG wait by SG index in the WG" reads `1766 1766 1744 1744 23 23 4 4`. Yet no issue slot is lost, because the schedulers keep issuing from the late SGs while the early ones wait. Round robin keeps the SGs in step (a skew of 13 cycles) but is 5% slower here.

With unequal work the wait reads `9566 8734 7886 7054 4487 2823 1664 0` under `gto`: SG 7, which has the most work, never waits, and slots are lost (7.1%) once every SG of a scheduler waits at the barrier.

A release latency of 20 cycles adds exactly 4 x 20 = 80 cycles, once per barrier instance (the summary reports `release latency 80`), and the SG wait grows by 8 SGs x 4 instances x 20 = 640 SG-cycles, with equal and with unequal work. Every thread stores `phases * w * (w - 1) / 2` for its loop length `w`: thread 0 stores 4 x 32 x 31 / 2 = 1,984.

**Discussion questions.**

1. With equal work under `gto`, the SGs arrive up to 450 cycles apart but no issue slot is lost. When would the same skew cost slots? (Think of a WG with one SG per scheduler.)
2. With unequal work the SGs average 88 iterations per phase. Estimate the cycles if the work were spread evenly. What fraction of the run does the imbalance cost?
3. Replace `barrier.wait` with `barrier.wait.dev` (a barrier with a device-scope fence). Why is the fence drain 0? Add a `st.global` just before the barrier and measure the drain.
4. Where does `--json` put the barrier slots of each SG (`barrier.slots_by_sg`), and why do they add up to the `barrier` share of the issue slots?

## Tips for instructors

- **Start in the GUI, then move to the CLI.** The pipeline view builds intuition in minutes, and the CLI and Python make experiments repeatable and gradable.
- **Change one parameter at a time.** Every lab compares two or three configurations that differ in a single field. Configuration files (`-c`) make the baseline explicit; `simpipe config <preset> --toml` produces a starting file.
- **Let students predict first.** Ask for a predicted cycle count or IPC before each run. Functional-first simulation makes the instruction count identical across configurations (for programs that do not act on the time they read), so every difference is explained by the machine.
- **Results are deterministic.** The same binary and configuration give the same cycle count on every computer, so you can publish expected answers, as in the tables above.
- **Write small programs.** RISC-V assembly runs without a toolchain, so students can write their own micro-benchmarks for homework. `simpipe asm` shows the encoding; `simpipe disasm` and the Code tab show what ran.
- **Use sweeps for reports.** `simpipe sweep ... --csv` or `sp.sweep` with `sp.to_dataframe` give one row per configuration, ready for a plot.
- **Screenshots for slides.** `SIMPIPE_UI_SHOTS=dir cargo run --release -p simpipe-ui` renders every GUI view at 1600 x 900.
- **Grade with Python.** A short script can run a student's assembly file, check the exit code (correctness) and report cycles (performance), for example `st = sp.run("student.s", "ooo-medium"); assert st.exit_code == 0`.
- **Cite simpipe** in course materials so students can find it again: see [citing and credits](cite.html).

---
title: Understanding results
description: How to read a simpipe report - IPC and CPI, top-down analysis, branch MPKI, cache miss rates and MPKI, MSHR merges, prefetch accuracy, DRAM row hits, and GPU SIMD efficiency, occupancy and coalescing.
lede: A simulation produces many numbers. This page explains what each one means, how simpipe computes it, and which ones to look at first when you want to know why a program runs the way it does.
---

## The report, line by line

This is the report for CoreMark on `ooo-medium` from the [quick start](quick-start.html). Every line is explained below.

```output
config        : ooo-medium (riscv)
stop reason   : program exited
exit code     : 0
cycles        : 1463078
instructions  : 3564162
IPC           : 2.4361
host time     : 0.367s (9698.7 KIPS)
--- core 0 [ooo]
  IPC 2.4361  CPI 0.4105  uops 3564162  squashed 2773
  branches 751703  mispredicts 5729  MPKI 1.61  accuracy 99.24%
  top-down: retiring 60.9%  bad-spec 7.3%  frontend 18.3%  backend-mem 8.2%  backend-core 5.3%
  avg ROB occ 56.5  IQ occ 30.4  avg load latency 4.0  store->load forwards 33627
l1i   accesses     387972  miss rate   0.06%  MPKI    0.07  mshr-merge 172  prefetch 342/308 useful
l1d   accesses     800370  miss rate   0.08%  MPKI    0.18  mshr-merge 534  prefetch 51/38 useful
l2    accesses        176  miss rate  86.36%  MPKI    0.04  mshr-merge 17  prefetch 135/41 useful
l3    accesses        135  miss rate 100.00%  MPKI    0.04  mshr-merge 0  prefetch 0/0 useful
dram  reads 579  writes 0  row-hit 78.4%  avg latency 110.4
energy 0.6324 mJ  avg power 1.297 W  0.177 nJ/inst  (first-order model; --energy for the breakdown)
```

| Line | Meaning |
|---|---|
| `config` | Configuration name and ISA |
| `stop reason` | Why the run ended: the program exited, or a limit (`--max-insts`, `--max-cycles`) was reached |
| `exit code` | The program's exit code |
| `cycles`, `instructions`, `IPC` | Simulated cycles, committed instructions (all cores and threads) and their ratio |
| `host time` | Wall-clock time on your machine and simulation speed in thousands of instructions per second (KIPS) |
| `uops`, `squashed` | Committed micro-ops, and micro-ops discarded by memory-order violations |
| `branches ... accuracy` | Branch prediction results (below) |
| `top-down` | Where the dispatch slots went (below) |
| `avg ROB occ`, `IQ occ` | Average reorder-buffer and issue-queue occupancy |
| `avg load latency` | Average memory latency of loads in cycles: close to the L1D hit latency when loads hit, higher with misses |
| `store->load forwards` | Loads that received their data directly from an older in-flight store |
| `l1i` ... `dram` | One line per cache level and DRAM (below) |
| `energy` | Estimated energy, average power and energy per instruction from the first-order energy model; `--energy` prints the per-structure breakdown (see [Energy and power](energy.html)) |
| `warning: unimplemented syscalls` | Printed only when the program made system calls simpipe does not implement: they returned `-ENOSYS` to the program and are counted in `unknown_syscalls`; `-s sim.strict_syscalls=true` stops the run at the first one instead |

`--json stats.json` (or `Stats` in Python) contains everything above plus dispatch-stall counts, the operation mix, functional-unit busy cycles and per-cache details.

## IPC and CPI

**IPC** (instructions per cycle) is committed instructions divided by cycles; **CPI** (cycles per instruction) is its inverse. Higher IPC is better. The ceiling is the narrowest width of the machine: a 4-wide core cannot sustain more than 4.

- Compare IPC only between runs of **the same binary**. A different compiler flag or ISA changes the instruction count, and then cycles (or time) is the fair comparison.
- With several cores or hardware threads, `instructions` sums all of them and `cycles` is the cycle the last core finished, so IPC is the aggregate throughput. Each `--- core` line, and `cores[i]` in the JSON, gives that core's own IPC over its own cycles; `cores[i].threads` splits a multithreaded core's instructions per hardware thread. The GUI dashboard shows all cores combined (CPI as the inverse of the aggregate IPC) and the per-core split in its *Cores and hardware threads* table.
- simpipe also counts **micro-ops**. On RISC-V they usually equal instructions; on x86-64 an instruction with a memory operand becomes several micro-ops, so the uop rate can exceed the instruction rate.

## Top-down analysis

Top-down analysis answers *"what limited this program?"* Every cycle, the core has a fixed number of **dispatch slots**: the rename width (4 on `ooo-medium`). Each slot is either filled with a micro-op that will retire, or lost for one reason. simpipe classifies every slot of every cycle:

<figure class="diagram">
<svg viewBox="0 0 760 270" role="img" aria-labelledby="td-t td-d">
<title id="td-t">Top-down classification of dispatch slots</title>
<desc id="td-d">Each dispatch slot is either used by a micro-op that retires (retiring), or lost. A lost slot is bad speculation if the front end is recovering from a misprediction or the micro-op was squashed. Otherwise, if the back end is blocking dispatch, it is backend memory when the oldest instruction is waiting for memory or the store buffer is full, and backend core otherwise. If neither, the front end delivered nothing: frontend bound.</desc>
<rect x="290" y="6" width="180" height="40" rx="9" class="a-box"/>
<text x="380" y="31" text-anchor="middle" class="a-t a-b">Dispatch slot</text>
<path d="M380 46V64M150 64H610M150 64V80M610 64V80" class="a-line"/>
<rect x="60" y="80" width="180" height="44" rx="9" class="d-pass"/>
<text x="150" y="100" text-anchor="middle" class="a-t a-b">Retiring</text>
<text x="150" y="116" text-anchor="middle" class="a-m">used by a uop that retires</text>
<rect x="520" y="80" width="180" height="44" rx="9" class="a-box"/>
<text x="610" y="107" text-anchor="middle" class="a-t a-b">Lost</text>
<path d="M610 124V142M150 142H690M150 142V158M420 142V158M690 142V158" class="a-line"/>
<rect x="40" y="158" width="220" height="56" rx="9" class="d-bad"/>
<text x="150" y="180" text-anchor="middle" class="a-t a-b">Bad speculation</text>
<text x="150" y="198" text-anchor="middle" class="a-m">misprediction recovery, squashes</text>
<rect x="310" y="158" width="220" height="56" rx="9" class="d-warn"/>
<text x="420" y="180" text-anchor="middle" class="a-t a-b">Backend bound</text>
<text x="420" y="198" text-anchor="middle" class="a-m">ROB, queues or registers full</text>
<rect x="580" y="158" width="176" height="56" rx="9" class="d-blue"/>
<text x="668" y="180" text-anchor="middle" class="a-t a-b">Frontend bound</text>
<text x="668" y="198" text-anchor="middle" class="a-m">nothing to dispatch</text>
<path d="M420 214V228M340 228H500M340 228V238M500 228V238" class="a-line"/>
<rect x="262" y="238" width="156" height="30" rx="8" class="d-warn"/>
<text x="340" y="258" text-anchor="middle" class="a-t" style="font-size:12.5px">Backend memory</text>
<rect x="424" y="238" width="156" height="30" rx="8" class="d-violet"/>
<text x="502" y="258" text-anchor="middle" class="a-t" style="font-size:12.5px">Backend core</text>
</svg>
<figcaption>How simpipe classifies each dispatch slot. The five leaves add up to 100%.</figcaption>
</figure>

| Category | Counted when | Typical causes | What helps |
|---|---|---|---|
| **Retiring** | The slot carried a micro-op that later retired | Useful work | Nothing to fix; a higher share means better utilization |
| **Bad speculation** | Fetch is blocked waiting for a mispredicted branch to resolve, or during the redirect penalty; squashed micro-ops are moved here too | Hard-to-predict branches, memory-order violations | A better predictor (`bpred.kind`), branch-free code, `ooo.mem_dep` |
| **Frontend bound** | The back end could accept work but no micro-ops arrived | I-cache misses, taken branches limiting fetch, BTB misses, a deep front end | `ooo.fetch_width`, `ooo.max_taken_per_cycle`, `ooo.fetch_block_bytes`, a larger L1I |
| **Backend memory** | Dispatch was blocked and the oldest instruction is a memory operation still waiting, or the store buffer is full | Cache misses, DRAM latency, too few MSHRs | Larger caches, prefetchers, `mem.l1d.mshrs`, a larger ROB and load queue to overlap misses |
| **Backend core** | Dispatch was blocked for any other reason | Long dependency chains, busy functional units, a full issue queue | More functional units (`ooo.fus`), a larger `ooo.iq_size`, more ILP in the code |

Two examples from this documentation show the method at work:

- **CoreMark** on `ooo-medium`: retiring 62%, frontend 17%, backend memory 8%, bad speculation 7%. It is a well-behaved program; the biggest loss is the front end, which a wider fetch or a second taken branch per cycle would address.
- **store_forward.s**: retiring 10%, backend core 73%. The [dispatch stalls](#dispatch-stalls) show *issue queue full* in almost every cycle: a slow divide feeds every store address, and everything behind it waits.

:::note Slots, not cycles
Categories are fractions of slots. With a 4-wide core, one cycle in which 3 micro-ops dispatch counts 3 retiring slots and 1 lost slot. The JSON statistics contain the raw slot counts under `cores[i].topdown` (for example `slots = 4 x cycles` on `ooo-medium`). When a run stops at `--max-cycles` (or the GUI shows a live snapshot), the micro-ops still in flight have not retired yet: their slots count as backend core until they commit, so `retiring` never exceeds the committed micro-ops.
:::

### Level 2: memory levels and front-end latency

Two of the categories are split further (`cores[i].topdown` in the JSON):

| Field | Part of | Counted when |
|---|---|---|
| `memory_l1`, `memory_l2`, `memory_l3`, `memory_dram` | Backend memory | The oldest instruction is a load served by the L1D (or forwarded from a store, or still waiting to issue), the L2, the L3 (or any deeper cache level), or memory |
| `memory_store` | Backend memory | The store buffer is full, or the oldest instruction is a store |
| `frontend_latency` | Frontend bound | The front end delivered nothing in the cycle (I-cache misses, redirects) |
| `frontend_bandwidth` | Frontend bound | It delivered some micro-ops, but fewer than the rename width |

The five memory fields add up to `backend_memory`, and the two front-end fields to `frontend_bound`. The level of a load is the deepest cache level its own access missed. On in-order cores, the instruction waited for is the next one to issue, waiting for a load's result (or for the store buffer).

### Dispatch stalls

The dashboard's **Dispatch stalls** panel and `cores[i].stalls` in the JSON count *cycles* by the reason dispatch stopped: `rob_full`, `iq_full`, `lq_full`, `sq_full`, `int_regs_full`, `fp_regs_full`, `store_buffer_full`, `serialize` (fences and system calls), `fetch_empty`, `mispredict_recovery`, `icache_stall`, plus the count of `memory_order_violations`. They refine the top-down picture: *backend bound* tells you the back end is the problem, *ROB full* or *issue queue full* tells you which structure.

## Branch prediction

```output
branches 750504  mispredicts 5399  MPKI 1.52  accuracy 99.28%
```

- **accuracy** is the fraction of branches predicted correctly (direction and target).
- **MPKI**, mispredictions per thousand instructions, is the more useful number because it is normalized by work: 1.52 MPKI means a misprediction every 660 instructions. On a modern core, each one costs roughly the pipeline refill time (front-end depth plus resolution time), so 10 MPKI is already a large loss while 1 MPKI is small.
- The JSON adds conditional, indirect and return mispredictions separately, BTB misses, and *decode redirects*: direct branches that missed in the BTB and were redirected cheaply at decode instead of at execute.

### Wrong-path execution

By default a misprediction blocks fetch until the branch resolves: the wrong path costs time but executes nothing. With `-s ooo.wrong_path=true`, the out-of-order core instead follows the predicted path, as hardware does:

- Fetch continues at the predicted target (or the fall-through) and keeps following the predictor's direction, return-stack and indirect-target predictions along the wrong path.
- The functional frontend executes the wrong-path instructions speculatively. It saves its registers at the branch, and wrong-path stores go to a store overlay instead of memory: wrong-path loads see them, nothing else does. In a multithreaded process (`sim.multithreaded`) the overlay belongs to the thread on the wrong path, so other threads never observe its stores, and they never break another thread's LR reservation.
- The wrong-path micro-ops occupy the ROB, issue queue, load and store queues, physical registers and functional units like any other, and their loads and instruction fetches access the caches: they pollute them, and they prefetch lines the correct path may use.
- When the branch resolves, the wrong path is squashed, the frontend's registers and memory are restored exactly, the predictor's histories and return stack are repaired, and fetch resumes on the correct path after `ooo.mispredict_penalty`.

The wrong path stops early, and waits for the branch, at an instruction it must not execute: a system call, a fence or other serializing instruction, an illegal instruction, a memory fault, or a store to a page the program never allocated. The predictor tables and the BTB are only read on the wrong path: wrong-path branches neither train them nor reach the commit-time training queue. Stores never leave the store queue, so they never write the caches.

The program's results and the committed instruction and micro-op counts are identical with and without it; only the timing changes. On the bundled benchmarks the cycle counts change by 0 to 3% (mostly fewer cycles, from wrong-path instruction and data prefetching). It stays off by default so that validated results do not change.

The report then adds a line per core:

```output
  wrong path: 5392 episodes  uops fetched 171505  executed 43350  loads 5887 (L1D misses 157)
```

`cores[i].wrong_path` in the JSON counts:

| Field | Meaning |
|---|---|
| `episodes` | Mispredictions whose wrong path was fetched |
| `stopped` | Episodes in which the wrong path stopped before the branch resolved |
| `fetched`, `renamed`, `executed` | Wrong-path micro-ops fetched, dispatched into the window and issued to a functional unit |
| `loads`, `l1d_misses`, `l2_misses`, `l3_misses` | Wrong-path loads and software prefetches that accessed the L1D, and how many missed at each level |
| `icache_accesses`, `icache_misses` | I-cache lines the wrong path fetched, and how many missed |

Wrong-path loads are also counted in the caches' statistics (`accesses`, `misses`), as in hardware performance counters, while `cores[i].loads` counts only committed loads. Their dispatch slots count as *bad speculation* in the top-down breakdown.

## Caches

```output
l1d   accesses     796043  miss rate   0.07%  MPKI    0.16  mshr-merge 475  prefetch 50/36 useful
```

### Miss rate and MPKI

**Miss rate** is misses divided by accesses *at that level*. **MPKI** is misses per thousand instructions. They answer different questions:

- Miss rate describes the cache: how well it holds the accesses it sees.
- MPKI describes the cost to the program: how often an instruction has to wait for the next level.

With several cores each core has private `l1i.N`, `l1d.N` and `l2.N` caches and shares the `l3`. A private cache's MPKI is per instruction of its own core; the shared L3's is per instruction of all cores. The `l1d_miss_rate` and `l2_miss_rate` columns of `simpipe sweep` (and of the Python and GUI sweeps) cover every core's caches of that level.

Lower levels only see the misses of the levels above, so their miss rates are often high and harmless. In the report above, the L2 misses 86% and the L3 misses 100% of their accesses, but there are only about a hundred accesses each: the MPKI is below 0.05, and CoreMark's data lives in the L1. Look at MPKI first, then at miss rates.

### MSHR merges

An MSHR (miss-status holding register) tracks one outstanding miss. When another access misses on a line that is already being fetched, it **merges** into the existing MSHR instead of sending a second request. Merges are counted as misses (they still wait for the data) but cost no extra bandwidth. Many merges mean the program touches consecutive data while the first miss is in flight, which is typical for streaming code.

The number of MSHRs (`mem.l1d.mshrs`) limits how many *different* lines can be in flight: the memory-level parallelism. The [MLP lab](teaching.html#lab-5-memory-level-parallelism) shows a 7.8 times speedup from 1 to 16 MSHRs with a 256-entry ROB.

### Prefetch accuracy and timeliness

```output
prefetch 50/36 useful
```

The first number is the prefetches issued, the second how many were later used by a demand access. **Prefetch accuracy** is useful divided by issued (36/50 = 72% here). Inaccurate prefetches waste bandwidth and can evict useful lines. The JSON adds `late_prefetches` (a demand access arrived while the prefetch was still in flight: useful, but it did not hide all the latency) and `dropped_prefetches` (no MSHR was free).

## DRAM

```output
dram  reads 429  writes 0  row-hit 76.0%  avg latency 105.8
```

DRAM is organized in banks, each with one open **row** (page). An access to the open row is a **row hit** and costs only the column access time (`t_cas`). An access to a different row must close the current one (`t_rp`) and open the new one (`t_rcd`) first. Sequential access patterns give high row-hit rates; random patterns and bank conflicts give low ones. **avg latency** is the mean read latency in core cycles, including queuing and the controller overhead. The JSON separates `row_misses` (bank idle or row closed by the page policy or a refresh) from `row_conflicts` (another row open) and reports bus-busy cycles, which show how close the channel is to saturation, `reordered_hits` (row hits the FR-FCFS scheduler served ahead of an older request to another row), `turnarounds` (accesses delayed by a read/write bus turnaround) and `refresh_delays` (activates delayed by a refresh). With the default `timeout` page policy a row is closed after `page_timeout` idle cycles, so programs with little DRAM traffic show more row misses and fewer row hits than with an open-page policy.

## GPU statistics

```output
kernel vector_add  grid [4, 1, 1] WG [256, 1, 1]
cycles 998  SG-insts 608  IPC 0.609  SIMD eff 100.0%
occupancy achieved 22.4% / theoretical 100.0% (limited by SGs, 4 WGs/CU)
global ld/st 64/32  transactions 256/128  coalescing 100.0%  local bank conflicts 0
L1 hit 0.0%  L2 hit 0.0%  DRAM reads 256 writes 0
issue slots: issued 7.6% scoreboard 2.6% memory 60.1% pipeline 3.9% mem_throttle 0.0% barrier 0.0% idle 20.9% drained 4.8%
```

The GPU runs threads in **Sub-Groups (SGs)** of `warp_size` lanes, groups them into **Work-Groups (WGs)** (the `--block` size), and places each WG on one **Compute Unit (CU)**. `grid` and `WG` in the first line are the launch dimensions.

### IPC and SG instructions

GPU **IPC** counts *SG* instructions per cycle for the whole GPU (all CUs). `SG-insts` counts each instruction once per SG (`warp_insts` in the JSON); `thread_insts` counts each active lane.

### SIMD efficiency

The average fraction of an SG's lanes that are active when it issues an instruction. 100% means no divergence and full SGs. It drops when lanes of an SG take different branch paths (the SG runs both paths with some lanes masked), and when the WG size is not a multiple of the SG size. `divergent_branches` counts branches where the lanes disagreed.

### Occupancy

**Theoretical occupancy** is the number of SGs that can be resident on a CU, as a fraction of `max_warps_per_sm` (the SG slots per CU), given the kernel's registers, local memory and WG size. The resource that runs out first is the **limiter**: `SGs`, `WGs`, `registers` or `local memory`. **Achieved occupancy** is the average number of SGs actually resident during the run; it is lower when the grid is too small to fill every CU (as in this 4-WG launch on 4 CUs) or when WGs finish at different times. More resident SGs give the scheduler more chances to hide latency. See [occupancy and its limiter](gpu-simt.html#occupancy-and-its-limiter).

### Coalescing

When an SG executes a global load or store, simpipe groups the active lanes' addresses into 32-byte sectors. **Transactions** counts sectors moved. **Coalescing efficiency** is the bytes the lanes requested divided by the bytes transferred:

- 100%: consecutive lanes touch consecutive words, and an SG of 32 lanes reading `f32` values moves exactly 4 sectors (128 bytes).
- 12.5%: a stride of 128 bytes or more between lanes, so every lane needs its own 32-byte sector to use 4 bytes of it.
- Above 100%: several lanes read the *same* word (a broadcast). The data is transferred once but requested by every lane. `matmul_naive.simt`, where all lanes of a row read the same element of A, reports 198.5%.

### Local-memory bank conflicts

Local memory (the per-WG scratchpad that OpenCL calls `__local`) is split into `shared_banks` banks (32 by default) of 4 bytes. Lanes that access different words in the same bank are serialized. `local bank conflicts` (`shared_bank_conflicts` in the JSON) counts the extra cycles. A stride of one word is conflict-free; a stride of 32 words puts every lane in the same bank. Lanes reading the *same* word get a free broadcast.

### Issue slots

Each scheduler, each cycle, either issues an instruction or records why it could not:

| Reason | Meaning |
|---|---|
| **issued** | An instruction was issued |
| **scoreboard** | The SGs' next instructions wait for results of earlier ones (data dependencies) |
| **memory** | SGs wait for global memory (loads in flight, atomics) |
| **pipeline** | The functional unit (ALU, SFU or LDST) was busy |
| **mem_throttle** | The next instruction is a memory access and the CU's load/store unit is held by an earlier request waiting for a free L1 MSHR or cache port (memory back-pressure) |
| **barrier** | SGs wait at `bar.sync` for the rest of their WG |
| **idle** | No SG was resident on this scheduler |
| **drained** | The scheduler's SGs have finished while others are still running |

`vector_add` spends 60% of its slots waiting for memory and issues in fewer than 8%: it is a memory-bound kernel, as expected for one addition per 12 bytes moved. The [GPU guide](gpu-simt.html#profiling-with-the-gpu-dashboard) works through examples.

## Per-instruction profile

With `sim.profile = true` (the CLI's `--profile N`, the GUI's Code tab) the statistics include `profile`: one entry per instruction address that executed. The CLI prints the hottest ones, ranked by any column with `--profile-sort`; Python returns them with `st.profile_table(sort, n)`.

| Field | Meaning |
|---|---|
| `pc`, `count` | Instruction address and how often it committed |
| `stall_cycles` | Cycles the instruction sat at the head of the window (the ROB) while nothing committed. In-order cores: cycles its issue waited |
| `stall_l1`, `stall_l2`, `stall_l3`, `stall_dram` | Out-of-order cores: the part of `stall_cycles` in which it was a load served by the L1D (or forwarded), the L2, the L3 (or deepest cache) or memory |
| `stall_store`, `stall_core` | The part in which the store buffer was full, or it waited for operands, a functional unit or its own execution |
| `l1d_misses`, `l2_misses`, `l3_misses` | Its committed loads and stores that missed in the L1D, and of those the ones that also missed in the L2 and the L3 |
| `mispredicts` | How often it was a mispredicted branch |
| `loads`, `avg_load_latency` | Its committed loads and their mean latency from issue to data, in cycles |
| `bad_spec_cycles` | Out-of-order cores: cycles of bad speculation charged to it, as the mispredicted branch (or the load squashed by a memory-order violation) that caused them |

The six stall causes add up to `stall_cycles`. A load with many `stall_dram` cycles is a candidate for prefetching or a better data layout; a branch with many `bad_spec_cycles` costs more than its `mispredicts` count suggests when it resolves late.

## Reproducing a result

The JSON statistics (`--json`, `Stats` in Python) end with a `meta` block that records what produced them:

| Field | Meaning |
|---|---|
| `simpipe_version` | Version of the simulator |
| `git_hash` | Source revision it was built from (empty when built outside a git checkout) |
| `command` | The command line, when run from the CLI (`simpipe` followed by the arguments as typed) |
| `programs` | Each program's file name (without directories), kind (`elf`, `riscv-asm`, `x86-code`, `gem5-trace`) and SHA-256 |
| `config_sha256` | SHA-256 of the configuration as compact JSON |
| `config` | The complete configuration, every parameter included: save it as a file and pass it to `-c` to rerun |

A simulation is deterministic: the same binary, configuration, arguments, standard input and environment give bit-identical statistics on every host and with any number of host threads, so there is no random seed to record. Nothing in `meta` depends on the host, the date or the working directory, and the program sees its file name as `argv[0]`, so moving a program to another directory does not change its results either. `host_seconds` and `kips` are the only fields that vary between runs.

## A short checklist

1. Check `exit code` and the program output: a correct run first.
2. Read **IPC** and the **top-down** breakdown. The largest non-retiring category says where to look.
3. For **bad speculation**, look at branch MPKI and, in the Code tab or with `--profile`, which branches are hot.
4. For **backend memory**, look at L1D and L2 MPKI, average load latency, MSHR merges and DRAM row hits.
5. For **frontend bound**, look at L1I misses, BTB misses (decode redirects) and the fetch parameters.
6. For **backend core**, look at the dispatch stalls and the functional-unit busy counts.
7. Change one parameter, run again, and compare.

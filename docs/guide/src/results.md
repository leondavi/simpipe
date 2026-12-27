---
title: Understanding results
description: How to read a simpipe report - IPC and CPI, top-down analysis, branch MPKI, cache miss rates and MPKI, MSHR merges, prefetch accuracy, DRAM row hits, and GPU SIMD efficiency, occupancy and coalescing.
lede: A simulation produces a lot of numbers. This page walks you through what each one means and how simpipe computes it, and shows which few to look at first when you want to know why a program runs the way it does, whether it runs on one core, on sixteen, or on a GPU.
---

## The report, line by line

In a hurry? [A short checklist](#a-short-checklist) at the end of the page tells you what to look at, in order.

Start with the text report that `simpipe run` prints when a program finishes. This one is CoreMark on `ooo-medium`, from the [quick start](quick-start.html), and every line is explained below.

```output
config        : ooo-medium (riscv)
stop reason   : program exited
exit code     : 0
cycles        : 1456665
instructions  : 3564371
IPC           : 2.4469
host time     : 0.338s (10541.5 KIPS)
--- core 0 [ooo]
  IPC 2.4469  CPI 0.4087  uops 3564371  squashed 2769
  branches 751728  mispredicts 5259  MPKI 1.48  accuracy 99.30%
  top-down: retiring 61.2%  bad-spec 6.7%  frontend 18.2%  backend-mem 8.4%  backend-core 5.5%
  avg ROB occ 57.2  IQ occ 30.7  avg load latency 4.0  store->load forwards 33594
l1i   accesses     387428  miss rate   0.06%  MPKI    0.07  mshr-merge 171  prefetch 342/308 useful
l1d   accesses     800422  miss rate   0.08%  MPKI    0.18  mshr-merge 528  prefetch 51/38 useful
l2    accesses        176  miss rate  86.36%  MPKI    0.04  mshr-merge 17  prefetch 135/41 useful
l3    accesses        135  miss rate 100.00%  MPKI    0.04  mshr-merge 0  prefetch 0/0 useful
dram  reads 579  writes 0  row-hit 78.9%  avg latency 108.9
energy 0.6313 mJ  avg power 1.300 W  0.177 nJ/inst  (first-order model; --energy for the breakdown)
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
| `--- multicore`, `coherence`, `noc` | Multithreaded runs only: the region of interest, the scheduler, one line per core and per software thread, and the coherence and interconnect counters ([below](#multithreaded-runs)) |
| `energy` | Estimated energy, average power and energy per instruction from the first-order energy model; `--energy` prints the per-structure breakdown (see [Energy and power](energy.html)) |
| `warning: unimplemented syscalls` | Printed only when the program made system calls simpipe does not implement: they returned `-ENOSYS` to the program and are counted in `unknown_syscalls`; `-s sim.strict_syscalls=true` stops the run at the first one instead |

`--json stats.json` (or `Stats` in Python) holds everything above and more: dispatch-stall counts, the operation mix, functional-unit busy cycles and per-cache details.

## IPC and CPI

**IPC** (instructions per cycle) is committed instructions divided by cycles; **CPI** (cycles per instruction) is its inverse. Higher IPC is better. The ceiling is the narrowest width of the machine: a 4-wide core cannot sustain more than 4.

- Compare IPC only between runs of **the same binary**. A different compiler flag or ISA changes the instruction count, and then cycles (or time) is the fair comparison.
- With several cores or hardware threads, `instructions` sums all of them and `cycles` is the cycle the last core finished, so IPC is the aggregate throughput. Each `--- core` line, and `cores[i]` in the JSON, gives that core's own IPC over its own cycles; `cores[i].threads` splits a multithreaded core's instructions per hardware thread.
- An SMT (simultaneous multithreading) core (`ooo.threads` > 1) also prints a `thread k:` line per hardware thread under its `--- core` line, from `cores[i].smt_threads` in the JSON. It shows the thread's IPC, instructions, share of the fetch cycles, ROB and issue-queue shares, and its own top-down breakdown; see [simultaneous multithreading](multicore.html#simultaneous-multithreading).
- The GUI dashboard shows all cores combined (CPI as the inverse of the aggregate IPC) and the per-core split in its *Cores and hardware threads* table. The [Cores tab](gui.html#cores-and-threads) shows each core live.
- simpipe also counts **micro-ops**. On RISC-V they usually equal instructions; on x86-64 an instruction with a memory operand becomes several micro-ops, so the uop rate can exceed the instruction rate.

## Top-down analysis

Top-down analysis answers *"what limited this program?"* Every cycle, the core has a fixed number of **dispatch slots**: the rename width (4 on `ooo-medium`). Each slot is either filled with a micro-op that will retire, or lost for exactly one reason. simpipe classifies every slot of every cycle:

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
| **Bad speculation** | Fetch is blocked waiting for a mispredicted branch to resolve, during the redirect penalty, or refilling the front end after it (until the first instructions fetched after the redirect can issue, on both core models); squashed micro-ops are moved here too | Hard-to-predict branches, memory-order violations | A better predictor (`bpred.kind`), branch-free code, `ooo.mem_dep` |
| **Frontend bound** | The back end could accept work but no micro-ops arrived | I-cache misses, taken branches limiting fetch, BTB misses, a deep front end | `ooo.fetch_width`, `ooo.max_taken_per_cycle`, `ooo.fetch_block_bytes`, a larger L1I |
| **Backend memory** | Dispatch was blocked and the oldest instruction is a memory operation still waiting, or the store buffer is full | Cache misses, DRAM latency, too few MSHRs | Larger caches, prefetchers, `mem.l1d.mshrs`, a larger ROB and load queue to overlap misses |
| **Backend core** | Dispatch was blocked for any other reason | Long dependency chains, busy functional units, a full issue queue | More functional units (`ooo.fus`), a larger `ooo.iq_size`, more ILP in the code |

Two examples from this documentation show the method at work:

- **CoreMark** on `ooo-medium`: retiring 61%, frontend 18%, backend memory 8%, bad speculation 7%. It is a well-behaved program; the biggest loss is the front end, which a wider fetch or a second taken branch per cycle would address.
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

The five memory fields add up to `backend_memory`, and the two front-end fields to `frontend_bound`. The level of a load is the deepest cache level its own access missed. On in-order cores, the instruction that counts is the next one to issue, waiting for a load's result (or for the store buffer).

### Dispatch stalls

The dashboard's **Dispatch stalls** panel and `cores[i].stalls` in the JSON count *cycles* by the reason dispatch stopped: `rob_full`, `iq_full`, `lq_full`, `sq_full`, `int_regs_full`, `fp_regs_full`, `store_buffer_full`, `serialize` (fences and system calls), `fetch_empty`, `mispredict_recovery`, `icache_stall`, plus the count of `memory_order_violations`. They refine the top-down picture: *backend bound* tells you the back end is the problem, *ROB full* or *issue queue full* tells you which structure.

## Branch prediction

```output
branches 751728  mispredicts 5259  MPKI 1.48  accuracy 99.30%
```

- **accuracy** is the fraction of branches predicted correctly (direction and target).
- **MPKI**, mispredictions per thousand instructions, is the more useful number because it is normalized by work: 1.48 MPKI means a misprediction every 676 instructions. On a modern core, each one costs roughly the pipeline refill time (front-end depth plus resolution time), so 10 MPKI is already a large loss while 1 MPKI is small.
- The JSON adds conditional, indirect and return mispredictions separately, BTB misses, and *decode redirects*: direct branches that missed in the BTB and were redirected cheaply at decode instead of at execute.

### Wrong-path execution

By default a misprediction blocks fetch until the branch resolves: the wrong path costs time but executes nothing. With `-s ooo.wrong_path=true`, the out-of-order core instead follows the predicted path, as hardware does:

- Fetch continues at the predicted target (or the fall-through) and keeps following the predictor's direction, return-stack and indirect-target predictions along the wrong path.
- The functional frontend executes the wrong-path instructions speculatively. It saves its registers at the branch, and wrong-path stores go to a store overlay instead of memory: wrong-path loads see them, nothing else does. In a multithreaded process (`sim.multithreaded`) the overlay belongs to the thread on the wrong path, so other threads never observe its stores, and those stores never break another thread's LR (load-reserved) reservation.
- The wrong-path micro-ops occupy the ROB, issue queue, load and store queues, physical registers and functional units like any other, and their loads and instruction fetches access the caches: they pollute them, and they prefetch lines the correct path may use.
- When the branch resolves, the wrong path is squashed, the frontend's registers and memory are restored exactly, the predictor's histories and return stack are repaired, and fetch resumes on the correct path after `ooo.mispredict_penalty`.

The wrong path stops early, and waits for the branch, when it reaches an instruction it must not execute: a system call, a fence or other serializing instruction, an illegal instruction, a memory fault, or a store to a page the program never allocated. The predictor tables and the BTB are only read on the wrong path: wrong-path branches neither train them nor reach the commit-time training queue. Stores never leave the store queue, so they never write the caches.

The program's results and the committed instruction and micro-op counts are identical with and without it; only the timing changes. On the bundled benchmarks the cycle counts change by 0 to 3%, mostly downwards, thanks to wrong-path instruction and data prefetching. It stays off by default so that validated results don't change.

The report then adds a line per core (CoreMark on `ooo-medium`):

```output
  wrong path: 5251 episodes  uops fetched 165476  executed 41332  loads 7338 (L1D misses 101)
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
l1d   accesses     800422  miss rate   0.08%  MPKI    0.18  mshr-merge 528  prefetch 51/38 useful
```

### Miss rate and MPKI

**Miss rate** is misses divided by accesses *at that level*. **MPKI** is misses per thousand instructions. They answer different questions:

- Miss rate describes the cache: how well it holds the accesses it sees.
- MPKI describes the cost to the program: how often an instruction has to wait for the next level.

With several cores, each core has private `l1i.N`, `l1d.N` and `l2.N` caches and shares the `l3`. A private cache's MPKI is per instruction of its own core; the shared L3's is per instruction of all cores. The `l1d_miss_rate` and `l2_miss_rate` columns of `simpipe sweep` (and of the Python and GUI sweeps) cover every core's caches of that level.

Lower levels only see the misses of the levels above, so their miss rates are often high and harmless. In the report above, the L2 misses 86% and the L3 misses 100% of their accesses, but there are only about a hundred accesses each: the MPKI is below 0.05, and CoreMark's data lives in the L1. Look at MPKI first, then at miss rates.

### MSHR merges

An MSHR (miss-status holding register) tracks one outstanding miss. When another access misses on a line that is already being fetched, it **merges** into the existing MSHR instead of sending a second request. Merges are counted as misses (they still wait for the data) but cost no extra bandwidth. Many merges mean the program touches consecutive data while the first miss is in flight, which is typical for streaming code.

The number of MSHRs (`mem.l1d.mshrs`) limits how many *different* lines can be in flight: the memory-level parallelism. The [MLP lab](teaching.html#lab-5-memory-level-parallelism) shows a 7.8 times speedup from 1 to 16 MSHRs with a 256-entry ROB.

Here is how the MSHRs are booked, in detail. A miss takes its MSHR at the first cycle at which fewer than `mshrs` entries are live, starting from the cycle it reaches the cache. An entry is live from its allocation until its data arrives. When every MSHR is held, the miss waits until enough of them are free, however many misses are queued ahead of it (`mshr_stall_cycles` counts the wait of demand misses).

The timing models don't simulate requests in time order, so an entry can be booked ahead of the cycle being simulated. Take a miss that reaches the cache earlier but is simulated after such bookings: once its latency is known, it waits for a stretch with a free MSHR as long as that latency, and its data arrives that much later. Either way, at most `mshrs` entries are ever live. Two fields of the JSON cache statistics show it:

- `mshr_peak_live` is the most entries live at once, at most `mshrs`.
- `mshr_overruns` counts the misses that made more than `mshrs` entries live at some cycle: always 0 since v0.1.7, kept as a consistency check.

### Prefetch accuracy and timeliness

```output
prefetch 51/38 useful
```

The first number is the prefetches issued, the second how many were later used by a demand access. **Prefetch accuracy** is useful divided by issued (38/51 = 75% here). Inaccurate prefetches waste bandwidth and can evict useful lines. The JSON adds `late_prefetches` (a demand access arrived while the prefetch was still in flight: useful, but it did not hide all the latency) and `dropped_prefetches` (no MSHR was free and the prefetch queue was full, or the prefetch would have waited too long: at this level or at a level below, which also serves the prefetches of the levels above from its own prefetch queue).

## DRAM

```output
dram  reads 579  writes 0  row-hit 78.9%  avg latency 108.9
```

DRAM is organized in banks, each with one open **row** (page). An access to the open row is a **row hit** and costs only the column access time (`t_cas`). An access to a different row must first close the current one (`t_rp`) and open the new one (`t_rcd`). Sequential access patterns give high row-hit rates; random patterns and bank conflicts give low ones. **avg latency** is the mean read latency in core cycles, including queuing and the controller overhead.

The JSON goes further:

- It separates `row_misses` (bank idle, or row closed by the page policy or a refresh) from `row_conflicts` (another row open).
- Bus-busy cycles show how close the channel is to saturation.
- `reordered_hits` are row hits the FR-FCFS (first-ready, first-come-first-served) scheduler served ahead of an older request to another row.
- `turnarounds` are accesses delayed by a read/write bus turnaround, and `refresh_delays` are activates delayed by a refresh.

With the default `timeout` page policy, a row is closed after `page_timeout` idle cycles. Programs with little DRAM traffic therefore show more row misses and fewer row hits than they would with an open-page policy.

## Multithreaded runs

When a pthreads or OpenMP program runs as one process on several cores (`--multithreaded`, see [Multithreaded programs](multicore.html)), the report gains a multicore section. It answers the questions you usually have about a parallel program: how long did the parallel part take, did every core get its share of the work, and where did each thread spend its time?

Here is the private-histogram run of the parallel suite on four cores. With `-q`, `--cores-report` prints the section after the summary line, followed by the table of the cores' and threads' final state, which is left out here:

```shell
simpipe run par-histogram -s cores=4 --multithreaded -s mem.noc.topology=mesh -q --cores-report -- 4 40000 private
```

```output
ooo-medium: cycles=299701 insts=1315741 ipc=4.3902 kips=7498
--- multicore: 4 cores x 1 hardware thread, 5 software threads (4 created) on 4 contexts
  region of interest: 73539 cycles (cycle 4709 to 78248, 24.5% of the run)
  scheduling: switches 12  preemptions 3  migrations 3  futex waits 5  wakeups 5
  core     IPC         insts   share  L1D miss  coh. misses
     0   2.746        823108   62.6%     0.88%           22
     1   0.552        165463   12.6%     4.40%            9
     2   0.546        163501   12.4%     2.34%            4
     3   0.546        163669   12.4%     2.46%            8
  4 busy cores: IPC min 0.546 mean 1.098 max 2.746  load imbalance (max/mean insts) 2.50
  thread         insts   share     IPC  cores         disp   migr   waits     run   ready   preem   futex    join   sleep      os
    1000        661823   50.3%   2.811  0                4      0       3   78.6%    0.0%    0.0%   21.4%    0.0%    0.0%    0.0%
    1001        162995   12.4%   2.460  1,2              2      1       0   99.9%    0.0%    0.1%    0.0%    0.0%    0.0%    0.0%
    1002        163748   12.4%   2.478  2,1              2      1       0  100.0%    0.0%    0.0%    0.0%    0.0%    0.0%    0.0%
    1003        163669   12.4%   2.465  3                2      0       1   98.9%    0.0%    0.0%    1.1%    0.0%    0.0%    0.0%
    1004        163506   12.4%   2.525  0,1              3      1       1   96.1%    2.3%    0.0%    1.6%    0.0%    0.0%    0.0%
```

Read it from the top. The parallel phase (the region of interest) takes only a quarter of the run: the main thread, 1000, fills the input and checks the result on its own, which is why core 0 has half of all instructions and the load imbalance is 2.5. The four workers (1001 to 1004) each do an eighth of the work and spend almost all of their lives running.

| Line or column | Meaning |
|---|---|
| `--- multicore` | Cores, hardware threads per core, software threads (how many the program created) and hardware contexts |
| `region of interest` | Cycles from the program's first `simpipe_roi(1)` marker to the next `simpipe_roi(0)`, and their share of the run (below) |
| `scheduling` | Context switches, preemptions (a thread switched out because its quantum expired), migrations between cores, futex waits and wake-ups; `timeouts`, `sleeps` and `os cycles` appear when they are not zero |
| core table | Per core: IPC over its own cycles, committed instructions and their share, L1D miss rate and coherence misses |
| `busy cores` | The spread of IPC over the cores that ran anything, and the load imbalance: the busiest core's instructions over the mean (1.00 is perfectly balanced) |
| `thread`, `insts`, `share` | Linux thread id (the main thread is 1000, the threads it creates 1001, 1002, ...), its instructions and their share |
| `IPC` | The thread's IPC while it was on a context |
| `cores` | The cores it ran on |
| `disp`, `migr`, `waits` | How often it was dispatched onto a context, moved to another core, and waited on a futex |
| `run` ... `os` | The share of its lifetime spent running, ready (runnable, waiting for a context after being created, woken or yielding), preempted (runnable again after its quantum expired or its affinity moved it), blocked on a futex (timed waits included), in `pthread_join`, and asleep (`nanosleep`, `clock_nanosleep`). `os` is the part of `run` spent on operating-system cycles (`sim.os.*`) |

A `pthread_join` counts as `join` when the program waits on the joined thread's exit word, as glibc does; musl's join waits on its own futex and shows up as `futex`.

Above eight cores or eight threads, the plain report keeps the table readable: it lists the eight cores with the most coherence misses and the eight threads with the most instructions, adds a summary line, and sums each level of private caches into one line. `--cores-report` lists every core and thread. The `coherence` and `noc` lines that follow count cache-to-cache transfers, invalidations, false-sharing lines, directory use and interconnect traffic; [Multithreaded programs](multicore.html#measuring-parallel-programs) explains them.

In the JSON, the section's data is under `threading` (with one record per thread: `time` by state, `history` of its last stays on a context, `context_cycles`, `affinity`, ...), `roi`, `coherence` and `noc`. Python tabulates it with `st.threads()`, `st.threads_table()` and `st.cores_table()` (see the [Python guide](python.html#multicore-results)).

### Region of interest

Most parallel programs spend part of their time setting up and checking their data on one thread. If you want to measure only the parallel phase, mark it in the program with `simpipe_roi(1)` before and `simpipe_roi(0)` after (the bundled `par-*` programs already do). simpipe then reports the cycles between the first begin marker and the next end marker as `region of interest`, and as `roi` (`begin_cycle`, `end_cycle`, `cycles`) in the JSON. The rest of the report still covers the whole run.

The markers take effect when they are fetched, so the region can lead commit by the pipeline depth, a few tens of cycles. This measurement is for multithreaded runs. A single-threaded run can instead simulate only the region with `sim.roi_only`, which multithreaded runs do not support.

### The cores report

`--cores-report` prints where every core and thread stands at the end of the run: a quick check that every thread exited and how the work was spread. It is the same snapshot as the GUI's [Cores tab](gui.html#cores-and-threads) and `Simulator.cores()` in Python:

```shell
simpipe run par-histogram -s cores=4 --multithreaded -s mem.noc.topology=mesh -q --cores-report -- 4 40000 private
```

```output
ooo-medium: cycles=299701 insts=1315741 ipc=4.3902 kips=6606
Cores at cycle 299701 (riscv ooo, 4 cores, multithreaded)
  core         insts     ipc   br mpki   l1d mr     energy  stall            hardware threads
     0        823108   2.746      0.50    0.88%   0.094 mJ  Done             exited
     1        165463   0.552      0.39    4.40%   0.047 mJ  Done             exited
     2        163501   0.546      0.26    2.34%   0.047 mJ  Done             exited
     3        163669   0.546      0.48    2.46%   0.047 mJ  Done             exited
Threads: 5 (0 running, 0 ready, 0 blocked, 5 exited); 12 context switches, 3 migrations, 5 futex waits
  tid   1000  exited    last core 0         661823 insts  pc 0x1004538
  tid   1001  exited    last core 2         162995 insts  pc 0x0
  tid   1002  exited    last core 1         163748 insts  pc 0x0
  tid   1003  exited    last core 3         163669 insts  pc 0x0
  tid   1004  exited    last core 1         163506 insts  pc 0x0
```

The `energy` column is each core's share of the run's energy: its pipeline structures and its private caches. The DRAM and the shared caches belong to no core, so the column does not add up to the total.

## GPU statistics

`simpipe gpu` prints a summary of the launch. The questions here are different from a CPU's: are enough sub-groups resident to hide latency, do their lanes stay together, and does the memory system move only the bytes the kernel needs? Here is the vector add from the [GPU guide](gpu-simt.html):

```output
kernel vector_add  grid [4, 1, 1] WG [256, 1, 1]
cycles 998  SG-insts 608  IPC 0.609  SIMD eff 100.0%
occupancy achieved 22.4% / theoretical 100.0% (limited by SGs, 4 WGs/CU)
global ld/st 64/32  transactions 256/128  coalescing 100.0%  local bank conflicts 0
L1 hit 0.0%  L2 hit 0.0%  DRAM reads 256 writes 128
L2 write-back at end: 128 lines in 222 cycles (not in the cycle count)
issue slots: issued 7.6% scoreboard 2.6% memory 60.1% pipeline 3.9% mem_throttle 0.0% barrier 0.0% idle 20.9% drained 4.8%
```

The GPU runs threads in **sub-groups (SGs)** of `warp_size` lanes, groups them into **work-groups (WGs)** (the `--block` size), and places each WG on one **compute unit (CU)**. `grid` and `WG` in the first line are the launch dimensions. At the end of a launch the L2 writes its dirty lines back to DRAM; the `L2 write-back` line gives that time separately, and its writes are included in `DRAM ... writes`. A kernel with barriers adds a `barriers` line ([below](#work-group-barriers)).

### IPC and SG instructions

GPU **IPC** counts *SG* instructions per cycle for the whole GPU (all CUs). `SG-insts` counts each instruction once per SG (`warp_insts` in the JSON); `thread_insts` counts each active lane.

### SIMD efficiency

SIMD efficiency is the average fraction of an SG's lanes that are active when it issues an instruction. 100% means no divergence and full SGs. It drops when lanes of an SG take different branch paths (the SG runs both paths with some lanes masked), and when the WG size is not a multiple of the SG size. `divergent_branches` counts branches where the lanes disagreed.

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
| **barrier** | Every SG the scheduler could issue from waits at a barrier for the rest of its WG (SGs at a barrier leave the ready pool, so any other stall reason takes precedence) |
| **idle** | No SG was resident on this scheduler |
| **drained** | The scheduler's SGs have finished while others are still running |

`vector_add` spends 60% of its slots waiting for memory and issues in fewer than 8%: it is a memory-bound kernel, as expected for one addition per 12 bytes moved. The [GPU guide](gpu-simt.html#profiling-with-the-gpu-dashboard) works through examples.

### Work-group barriers

A barrier is only as fast as the last SG of the WG to reach it. Every SG that arrives earlier sits idle, so a kernel with uneven work per SG can lose a lot of time without any single instruction looking slow. The `barriers` line measures that wait. Here is the local-memory reduction `reduce_shared` on `edu-small`:

```shell
simpipe gpu examples/gpu/reduce_shared.simt --grid 16 --block 256 \
    --buffer u32:4096:ones --buffer u32:1:zero --scalar 4096
```

```output
barriers 144  arrival skew mean 88.4 max 622  SG wait 58943 cycles  release latency 0  fence drain 0
```

The 16 WGs complete 144 barrier instances between them. The **arrival skew** of an instance is the time from its first SG arriving to its last, a direct measure of load imbalance inside a WG. The **SG wait** adds up, over every waiting SG, the cycles it spent there. The **release latency** is what `barrier.release_latency` added (0 by default), and the **fence drain** is the extra wait of barriers with a memory fence (`barrier.wait.dev`, `.sys`, `.wg`) for their WG's global memory operations to complete.

`--profile` adds the wait by SG index in the WG and a table of the barrier instructions. Early SGs wait longest:

```output
barriers: 144 executed (1152 barrier.wait and 0 barrier.arrive arrivals); arrival skew mean 81.7 max 876 cycles; release latency 0 cycles; 0 fenced, fence drain 0 cycles; SG wait 55557 cycles; barrier slots 972
SG wait by SG index in the WG: 3238 8936 7092 9114 6934 8183 4926 7134
  pc  line barrier                                SG-insts     slots     SG wait
  18    44 barrier.wait                                128        64       11620
  40    69 barrier.wait                               1024       908       43937
```

The barrier inside the reduction loop (pc 40) accounts for most of the wait. Waiting SGs leave the ready pool, so a scheduler's slot counts as `barrier` only when every SG it could issue from waits at one; while other SGs have work, the wait costs no issue slots at all. That is why a large SG wait can come with a small `barrier` share.

The same numbers are in `barrier` in the JSON (and `GpuStats.barrier` in Python):

| Field | Meaning |
|---|---|
| `executed` | Barrier instances completed (equal to `barriers`) |
| `sync_arrivals`, `arrive_arrivals` | SG arrivals at `barrier.wait` (the SG waits) and at `barrier.arrive` (it runs on); under MIMD every thread counts as an SG |
| `wait_total`, `wait_mean`, `wait_max` | Arrival skew of the instances: summed, mean and maximum |
| `release_latency_cycles` | Release latency added: `barrier.release_latency` once per barrier instance, WG collective and WG leaving the grid barrier |
| `sync_releases` | Releases of the other synchronization points: WG collectives and WGs leaving the grid barrier |
| `fenced`, `fence_drain_cycles` | Instances with a global memory fence, and the cycles they waited after the last arrival for its memory operations |
| `sg_wait_cycles` | SG-cycles spent waiting at barriers, WG collectives and the grid barrier |
| `wait_by_sg` | `sg_wait_cycles` by the SG's index in its WG (thread index under MIMD), summed over the WGs |
| `slots_by_sg` | Issue slots charged to `barrier`, by the index of the SG they were attributed to; they add up to `stalls.barrier` |
| `by_id` | `executed`, `wait_total` and `wait_max` per barrier id (0 to 15) |

The arrival skew, `executed` and `by_id` cover named barriers only; WG collectives and `grid.sync` are counted in `wg_collectives` and `grid_syncs`, and their waits in `sg_wait_cycles`. The SG wait is counted when a barrier releases, so statistics taken in the middle of a stepped launch leave out SGs still waiting; `LaunchRun.barrier_waits()` lists those. The GPU Dashboard's [Work-group barriers](gui.html#gpu-mode) card shows the same figures, and [Lab 12](teaching.html#lab-12-barriers-and-load-imbalance-in-a-work-group) measures them step by step.

## Per-instruction profile

With `sim.profile = true` (the CLI's `--profile N`, the GUI's Code tab) the statistics include `profile`: one entry per instruction address that executed. With several cores the entries of the cores are merged by address: the counters are summed and `avg_load_latency` is the mean over all the loads. The CLI prints the hottest ones, ranked by any column with `--profile-sort`; Python returns them with `st.profile_table(sort, n)`.

| Field | Meaning |
|---|---|
| `pc`, `count` | Instruction address and how often it committed |
| `stall_cycles` | Cycles the instruction sat at the head of the window (the ROB) while nothing committed. In-order cores: cycles it sat fetched at the head of its thread's queue and could not issue (a ready instruction that waits only for another thread's issue slot is not stalled) |
| `stall_l1`, `stall_l2`, `stall_l3`, `stall_dram` | The part of `stall_cycles` in which it was a load (out-of-order) or waited for one (in-order) served by the L1D (or forwarded), the L2, the L3 (or deepest cache) or memory. A load that merges into a miss already in flight (for example a late prefetch) counts the levels that miss's fetch went to |
| `stall_store`, `stall_core` | The part in which the store buffer was full, or it waited for operands, a functional unit or its own execution |
| `l1d_misses`, `l2_misses`, `l3_misses` | Its committed loads and stores that missed in the L1D, and of those the ones that also missed in the L2 and the L3 |
| `mispredicts` | How often it was a mispredicted branch |
| `loads`, `avg_load_latency` | Its committed loads and their mean latency from issue to data, in cycles |
| `bad_spec_cycles` | Cycles of bad speculation charged to it, as the mispredicted branch (or, out-of-order, the load squashed by a memory-order violation) that caused them. In-order cores: the cycles its thread sat drained after it resolved, until fetch restarted and the first instructions fetched after it could issue |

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

### The schema version

Every JSON result starts with `schema_version` (currently `1`): `simpipe run --json`, `run --sample ... --json`, `gpu --json` (one per launch for a model comparison), `gpu --plan ... --json`, `simpoint run --json` and each row of `sweep --json`, and the same documents in Python (`Stats`, `GpuStats`, the record of `run_sampled` and `PlanResult.raw` carry it as `schema_version`). It grows only when a field is removed or changes its meaning; new fields keep it, so a reader should ignore fields it does not know. A document without it comes from simpipe 0.1.7 or earlier, whose fields have the same meaning as version 1 except that the sampled estimates were never `null` (see below). `Record.flat()` leaves it out.

### Sweep rows

`simpipe sweep --json` writes one object per run: `{"schema_version", "program", "params": {key: value}, "stats": {...}}` with the run's complete statistics, or `"error"` instead of `"stats"` for a run that failed. Python's `simpipe.sweep()` returns flat rows instead: the swept keys and the chosen metrics side by side (`{"ooo.rob_size": 64, "cycles": ..., "ipc": ..., "error": None}`), with the statistics under `"stats"` only with `keep_stats=True`. The metrics of a Python row are the CSV columns of `simpipe sweep` (cycles, instructions, IPC, branch MPKI, L1D and L2 miss rates over all cores), so `row["ipc"]` equals `entry["stats"]["ipc"]` of the same point.

### Sampled runs

A sampled run (`--sample UNIT:INTERVAL`, `Simulator.run_sampled`) estimates CPI from its measured units. With fewer than two units there is no variance, hence no confidence interval and no estimate: `ipc_estimate`, `cpi_mean`, `cpi_stddev`, `cpi_ci95`, `rel_error_95` and `cycles_estimate` are `null` (`None` in Python), the report says `no estimate`, and a warning (a `RuntimeWarning` in Python) suggests a smaller interval or detailed warm-up, or more instructions. An interval of 0 is refused when the configuration is checked.

`unit_insts` and `interval_insts` are the unit and interval the run used: a unit is at least 100 instructions, and an interval at least the unit plus the detailed warm-up. A shorter one is raised to that minimum with a warning (a `RuntimeWarning` in Python), and `requested_unit_insts` and `requested_interval_insts` keep the values asked for: `--sample 100:1000` with the default warm-up runs as `100:5100`. `units` counts the units measured, one per interval (see [statistical sampling](cli.html#statistical-sampling)); `unit_samples` lists each unit's instructions and cycles, and `measured_insts` and `measured_cycles` are their sums.

## A short checklist

1. Check `exit code` and the program output: a correct run first.
2. Read **IPC** and the **top-down** breakdown. The largest non-retiring category says where to look.
3. For **bad speculation**, look at branch MPKI and, in the Code tab or with `--profile`, which branches are hot.
4. For **backend memory**, look at L1D and L2 MPKI, average load latency, MSHR merges and DRAM row hits.
5. For **frontend bound**, look at L1I misses, BTB misses (decode redirects) and the fetch parameters.
6. For **backend core**, look at the dispatch stalls and the functional-unit busy counts.
7. For a **multithreaded** program, compare the region of interest with the whole run, then look at the load imbalance, the threads' `futex` and `ready` shares, and the coherence misses.
8. For a **GPU kernel**, read the issue-slot breakdown first, then occupancy, SIMD efficiency, coalescing and, with barriers, the arrival skew.
9. Change one parameter, run again, and compare.

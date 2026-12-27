"""Generated configuration tables for docs/guide/configuration.html.

Defaults come from the preset dumps in docs/tools/data/*.json, which are the
verbatim output of `simpipe config <preset>` and `simpipe config <preset> --gpu`
(refresh them with `python3 docs/tools/build_docs.py --refresh-config`).
The descriptions and typical ranges below are maintained by hand.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

CPU_PRESETS = ["inorder-scalar", "inorder-dual", "simpipe-mt", "ooo-small", "ooo-medium", "ooo-large", "ideal"]
GPU_PRESETS = ["edu-tiny", "edu-small", "research-medium", "research-large"]

# path -> (type, meaning, typical range)
CPU: dict[str, tuple[str, str, str]] = {
    "name": ("string", "Name shown in reports. Free text.", "any"),
    "model": ("enum", "Core model used for every core: `inorder` (multithreaded in-order pipeline) or `ooo` (out-of-order superscalar).", "`inorder`, `ooo`"),
    "cores": ("int", "Cores, each with private L1 and L2 caches; L3 and DRAM are shared. Each core runs its own copy of the program, or, with `sim.multithreaded`, the threads of one process.", "1 to 16"),
    "freq_ghz": ("float", "Core clock. Converts cycles to seconds in reports and in the time programs read (`clock_gettime`, the RISC-V `time` CSR), and the DRAM timings (counted in cycles of `mem.dram.clock_ghz`) to core cycles, so a higher clock makes a DRAM access cost more cycles and the same time.", "1.0 to 6.0"),
    # ooo
    "ooo.fetch_width": ("int", "Instructions fetched per cycle.", "2 to 16"),
    "ooo.fetch_block_bytes": ("int", "Bytes per fetch block. Fetch stops at a block boundary, so this also caps fetch bandwidth.", "16 to 64"),
    "ooo.max_taken_per_cycle": ("int", "Fetch blocks started per cycle: each taken branch, and each sequential crossing of a fetch-block boundary (`ooo.fetch_block_bytes`), starts a new block.", "1 to 2"),
    "ooo.fetch_buffer": ("int", "Micro-ops buffered between fetch and rename.", "16 to 64"),
    "ooo.frontend_latency": ("int", "Cycles from fetch to rename (decode pipeline depth, including an L1I hit).", "3 to 8"),
    "ooo.rename_width": ("int", "Micro-ops renamed and dispatched per cycle.", "2 to 8"),
    "ooo.issue_width": ("int", "Micro-ops issued to functional units per cycle.", "3 to 12"),
    "ooo.commit_width": ("int", "Micro-ops retired per cycle.", "2 to 8"),
    "ooo.rob_size": ("int", "Reorder-buffer entries: the instruction window.", "32 to 512"),
    "ooo.iq_size": ("int", "Unified issue-queue (scheduler) entries.", "16 to 200"),
    "ooo.lq_size": ("int", "Load-queue entries.", "16 to 192"),
    "ooo.sq_size": ("int", "Store-queue entries.", "16 to 128"),
    "ooo.store_buffer": ("int", "Retired stores waiting to drain to the L1D.", "8 to 64"),
    "ooo.store_drain_width": ("int", "Stores the store buffer can write to the L1D per cycle.", "1 to 4"),
    "ooo.int_phys_regs": ("int", "Integer physical registers. Must exceed the architectural registers (more than 32).", "64 to 400"),
    "ooo.fp_phys_regs": ("int", "Floating-point and SIMD physical registers (more than 32).", "64 to 400"),
    "ooo.vec_phys_regs": ("int", "RISC-V vector physical registers. `0` (the default) sizes the file automatically: 32 architectural registers per hardware thread plus 32 to rename, so 64 with one thread and 96 with `ooo.threads = 2`. An explicit value must be at least 34 (the 32 architectural ones are reserved, and a vector load micro-op can write two), and with several threads at least 32 x `ooo.threads` + 2. Each destination register of a vector instruction takes one, so LMUL 8 takes eight. Ignored for x86-64.", "`0` (automatic), 48 to 256"),
    "ooo.mispredict_penalty": ("int", "Extra cycles to redirect fetch after a branch resolves as mispredicted.", "0 to 10"),
    "ooo.decode_redirect_penalty": ("int", "Bubble when a direct branch misses in the BTB and is redirected at decode.", "0 to 4"),
    "ooo.mem_dep": ("enum", "Memory-dependence policy. `store_sets`: loads speculate and a store-set predictor learns violating pairs. `conservative`: loads wait for every older store address. `oracle`: loads wait only for truly aliasing stores.", "`store_sets`, `conservative`, `oracle`"),
    "ooo.store_forward_latency": ("int", "Store-to-load forwarding latency after address generation.", "1 to 6"),
    "ooo.macro_fusion": ("bool", "x86: a single-micro-op flag-setting ALU instruction (cmp, test, add, sub, and, inc, dec) followed by a conditional branch on the flags uses one rename slot and one commit slot, as on many x86-64 cores. Only those slots are saved: the branch still takes its own reorder-buffer entry, issue-queue entry and issue slot, and issues after the flag-setter completes. No effect on RISC-V.", "`true`, `false`"),
    "ooo.fus": ("list", "Functional-unit pools; see the table below.", "see below"),
    "ooo.wrong_path": ("bool", "Wrong-path execution. After a misprediction, fetch follows the predicted path and its instructions are executed speculatively until the branch resolves: they occupy the ROB, issue queue, load/store queues and functional units, and their loads access the caches (pollution and prefetching). The architectural state is restored exactly when the branch resolves, so results and committed instruction counts do not change. `false`: fetch stalls until the branch resolves. See [wrong-path execution](results.html#wrong-path-execution).", "`true`, `false`"),
    "ooo.threads": ("int", "Hardware threads of each out-of-order core (simultaneous multithreading). Each has its own architectural registers, rename map, return-address stack, fetch buffer, reorder-buffer ring, load/store queues and store buffer; `ooo.smt` says how they share the rest. 1 keeps the single-threaded core. Every thread's architectural registers are reserved out of the physical files, so `ooo.threads` x 32 plus 2 must fit in the integer and FP files (the RISC-V vector file grows with the thread count unless `ooo.vec_phys_regs` is set). See [simultaneous multithreading](multicore.html#simultaneous-multithreading).", "1 to 8"),
    "ooo.smt.fetch_policy": ("enum", "Which thread the fetch port serves each cycle (one thread per cycle). `icount`: the thread with the fewest micro-ops in its fetch buffer and the issue queue (ties in round-robin order), which keeps a stalled thread from filling the shared window. `rr`: round robin among the threads that can fetch.", "`icount`, `rr`"),
    "ooo.smt.bpred_history": ("enum", "Branch history of simultaneous threads. The direction tables, BTB and indirect predictor are always shared and return-address stacks are always per thread. `per_thread`: each thread has its own global, path and predictor histories. `shared`: one history interleaves every thread's outcomes; a thread's wrong path reads it without changing it.", "`per_thread`, `shared`"),
    "ooo.smt.rob": ("enum", "Reorder buffer with several threads. `shared`: one pool, any thread may take any free entry. `partitioned`: each thread owns `ooo.rob_size / ooo.threads` entries (rounded down).", "`partitioned`, `shared`"),
    "ooo.smt.iq": ("enum", "Issue queue with several threads. `shared`: one pool, any thread may take any free entry. `partitioned`: each thread owns `ooo.iq_size / ooo.threads` entries (rounded down).", "`shared`, `partitioned`"),
    "ooo.smt.lq": ("enum", "Load queue with several threads. `shared`: one pool, any thread may take any free entry. `partitioned`: each thread owns `ooo.lq_size / ooo.threads` entries (rounded down).", "`partitioned`, `shared`"),
    "ooo.smt.sq": ("enum", "Store queue with several threads (committed stores keep their entry until they leave the store buffer). `shared`: one pool, any thread may take any free entry. `partitioned`: each thread owns `ooo.sq_size / ooo.threads` entries (rounded down).", "`partitioned`, `shared`"),
    "ooo.smt.regs": ("enum", "Renaming registers of every physical file with several threads (what is left after each thread's architectural registers). `shared`: one pool. `partitioned`: each thread owns an equal share of each file.", "`shared`, `partitioned`"),
    "ooo.smt.store_buffer": ("enum", "Store buffer with several threads. Each thread's committed stores drain in its own program order through the one L1D write port. `shared`: one pool, any thread may take any free entry. `partitioned`: each thread owns `ooo.store_buffer / ooo.threads` entries (rounded down).", "`partitioned`, `shared`"),
    # inorder
    "inorder.threads": ("int", "Hardware threads (fine-grained multithreading). Each thread runs a copy of the program.", "1 to 8"),
    "inorder.store_buffer": ("int", "Stores waiting to write the L1D; loads fully covered by a buffered store forward from it.", "1 to 32"),
    "inorder.fetch_width": ("int", "Instructions fetched per cycle.", "1 to 4"),
    "inorder.fetch_queue": ("int", "Per-thread fetch (instruction) queue entries.", "4 to 16"),
    "inorder.fetch_delay": ("int", "Extra fetch delay in cycles on top of the L1I access (v1 `PREFETCH_DELAY`).", "0 to 4"),
    "inorder.fetch_blocking": ("bool", "v1 semantics: a thread cannot issue a new fetch until the previous one delivered. When false, fetch is pipelined.", "`true`, `false`"),
    "inorder.issue_width": ("int", "Instructions issued per cycle (superscalar in-order when above 1).", "1 to 2"),
    "inorder.execute_stages": ("int", "Execute stages between issue and commit: the pipeline depth.", "3 to 8"),
    "inorder.forwarding": ("bool", "Bypass network: results usable after the functional-unit latency instead of at writeback.", "`true`, `false`"),
    "inorder.thread_policy": ("enum", "Thread selection. `rr` round-robin, `event` keeps a thread while its next instruction is an event (load, branch, mul/div), `coarse` switches on a stall or when `switch_quantum` expires, `icount` favours the thread with fewest instructions in flight (ties go to the thread that issued last, so equal threads are not served round-robin).", "`rr`, `event`, `coarse`, `icount`"),
    "inorder.switch_quantum": ("int", "`coarse` policy: cycles a thread may keep the core while another thread is ready. 0 = until it stalls, so a thread that never stalls monopolises the core.", "0, or 100 to 10000"),
    "inorder.switch_penalty": ("int", "`coarse` policy: issue cycles lost on each thread switch (pipeline drain and refill).", "0 to 10"),
    "inorder.branch_prediction": ("bool", "Use the branch predictor; otherwise every taken branch flushes.", "`true`, `false`"),
    "inorder.branch_resolve_stage": ("int", "Cycles after issue at which branches resolve.", "1 to execute_stages"),
    "inorder.mispredict_penalty": ("int", "Extra cycles after a misprediction resolves.", "0 to 4"),
    "inorder.fus": ("list", "Functional-unit pools (same format as `ooo.fus`).", "see below"),
    # bpred
    "bpred.kind": ("enum", "Direction predictor, by registered name: static, bimodal, gshare, tournament, TAGE, `tage_sc_l` (TAGE with a loop predictor and a statistical corrector), `perceptron` (hashed perceptron) or `perfect` (oracle). Predictors added through the extension point are selected the same way; an unknown name is an error that lists the registered ones.", "`static_not_taken`, `static_btfn`, `bimodal`, `gshare`, `tournament`, `tage`, `perfect`, `tage_sc_l`, `perceptron`"),
    "bpred.table_bits": ("int", "log2 of pattern-history-table entries (bimodal, gshare, tournament, TAGE base table).", "10 to 16"),
    "bpred.history_bits": ("int", "Global history length in bits (gshare, tournament).", "8 to 20"),
    "bpred.btb_entries": ("int", "Branch-target-buffer entries.", "512 to 16384"),
    "bpred.btb_assoc": ("int", "BTB associativity.", "1 to 8"),
    "bpred.btb_l0_entries": ("int", "Entries of a small fully associative level-0 BTB caching the most recent taken branches; its hits redirect fetch with no bubble. 0 = no level 0.", "0 to 128"),
    "bpred.btb_bubble": ("int", "Fetch bubble cycles after a correctly predicted taken branch whose target comes from the main BTB (a level-0 miss). 0 = every BTB hit is bubble-free.", "0 to 3"),
    "bpred.ras_entries": ("int", "Return-address-stack entries.", "8 to 64"),
    "bpred.indirect_bits": ("int", "log2 of indirect-target predictor entries: the path-history table (`indirect_kind = table`) or the PC-indexed base table of ITTAGE.", "8 to 12"),
    "bpred.tage_tables": ("int", "TAGE (also the TAGE inside `tage_sc_l`): number of tagged tables. Each one hashes the PC, the path history and its global history, compressed by polynomial division, into its index, and tags its entries with the history compressed again; the longest matching table predicts. Storage: 2 bits per base-table entry plus `tage_tag_bits` + 5 bits per tagged entry, 15.1 KiB in `ooo-medium` and 39.5 KiB in `ooo-large`.", "4 to 12"),
    "bpred.tage_table_bits": ("int", "TAGE: log2 entries per tagged table.", "9 to 12"),
    "bpred.tage_tag_bits": ("int", "TAGE: mean tag width in bits. Tags widen with the history length (see `tage_tag_spread`); the tagged tables take `tage_tables` x 2^`tage_table_bits` x (`tage_tag_bits` + 5) bits (15.1 KiB with the base table by default).", "8 to 12"),
    "bpred.tage_tag_spread": ("int", "TAGE: the shortest-history table's tags are this many bits narrower than `tage_tag_bits`, the longest-history table's this many wider, growing linearly in between (each within 4 to 16). 0 gives every table `tage_tag_bits`.", "0 to 4"),
    "bpred.tage_max_history": ("int", "TAGE: longest global history length in conditional branches; the tables use a geometric series from 4 up to this. A branch that repeats every n conditional branches is learnt when this is at least n.", "100 to 1000"),
    "bpred.perceptron_tables": ("int", "Perceptron: weight tables besides the PC-indexed bias table. A third of them hash the PC with the newest 2 to 64 history bits (geometric lengths); the others each hash the PC with one equal segment of the history.", "8 to 32"),
    "bpred.perceptron_table_bits": ("int", "Perceptron: log2 weights per table.", "9 to 13"),
    "bpred.perceptron_history": ("int", "Perceptron: global history bits split into the segments; at most 16 times `perceptron_tables`.", "64 to 256"),
    "bpred.loop_bits": ("int", "TAGE-SC-L: log2 entries of the loop predictor, which learns counted loops (a branch that repeats one direction a fixed number of times, then flips).", "4 to 8"),
    "bpred.sc_tables": ("int", "TAGE-SC-L: statistical-corrector tables, the bias table included. The others are indexed with global histories of 3 to 40 bits.", "1 to 8"),
    "bpred.sc_table_bits": ("int", "TAGE-SC-L: log2 counters per statistical-corrector table.", "8 to 12"),
    "bpred.indirect_kind": ("enum", "Indirect-target predictor for indirect jumps and calls (returns use the return stack): `table` (one table indexed by the PC and a path history of recent taken targets) or `ittage` (tagged tables with geometric history lengths over branch directions and indirect targets).", "`table`, `ittage`"),
    "bpred.ittage_tables": ("int", "ITTAGE: number of tagged tables.", "4 to 8"),
    "bpred.ittage_table_bits": ("int", "ITTAGE: log2 entries per tagged table.", "8 to 11"),
    "bpred.ittage_tag_bits": ("int", "ITTAGE: tag width in bits.", "9 to 13"),
    "bpred.ittage_max_history": ("int", "ITTAGE: longest history length in bits (one bit per conditional branch, four per indirect target).", "64 to 640"),
    "bpred.update_at": ("enum", "When the direction and indirect-target tables learn a branch's outcome: `commit` (when the branch commits, using the history its prediction saw; in-order cores train when the branch resolves) or `fetch` (at once, an idealisation). The return stack, BTB and histories are always updated at prediction.", "`fetch`, `commit`"),
    # mem
    "mem.perfect": ("bool", "Every access hits with L1 latency. Isolates the core from the memory system.", "`true`, `false`"),
    "mem.l1i": ("cache", "Level-1 instruction cache.", "see cache table"),
    "mem.l1d": ("cache", "Level-1 data cache.", "see cache table"),
    "mem.l2": ("cache or null", "Private level-2 cache. Set to `null` to remove the level.", "see cache table"),
    "mem.l3": ("cache or null", "Shared last-level cache. Set to `null` to remove the level.", "see cache table"),
    "mem.coherence.protocol": ("enum", "Coherence protocol of the private caches in a multithreaded run on several cores: `mesi`, `moesi` (dirty lines are shared from the owner without a write-back) or `none` (no invalidations; timing only, values stay correct). A directory at the L3 tracks the sharers; see [Multithreaded programs](multicore.html).", "`mesi`, `moesi`, `none`"),
    "mem.coherence.dir_latency": ("int", "Directory lookup latency when there is no L3 (with an L3, the lookup takes the L3 slice's hit latency).", "10 to 40"),
    "mem.coherence.directory_entries": ("int", "Entries of the coherence directory (a sparse directory or snoop filter shared by the home slices). 0 = unbounded: an entry for every line a core holds, as before. A bounded directory that needs an entry for a new line evicts the least recently used one of its set (preferring entries that track no copy) and invalidates the copies it tracked, writing dirty ones back (back-invalidations, counted in `dir_back_invalidations`).", "0, or 1024 to 1048576"),
    "mem.coherence.directory_assoc": ("int", "Ways of each set of a bounded directory (`directory_entries` must be a multiple of it); sets are indexed by line address. Ignored when the directory is unbounded.", "4 to 16"),
    "mem.noc.topology": ("enum", "On-chip interconnect between the cores and the L3 slices. `none`: a monolithic L3 whose hit latency includes the trip there (as before). `crossbar`: one traversal of `hop_latency` per message, contention at each destination port. `ring`: bidirectional, shortest direction. `mesh`: 2-D grid, X-then-Y routing. Needs an L3.", "`none`, `crossbar`, `ring`, `mesh`"),
    "mem.noc.l3_slices": ("int", "L3 slices, interleaved by cache-line address; the L3's size (in whole KiB, rounded down) and MSHRs are divided among them (the first `mshrs % slices` slices get one MSHR more, and every slice has at least one) and each has `mem.l3.ports`. 0 = one per core when a topology is set, else a monolithic L3.", "0, or 1 to 64"),
    "mem.noc.hop_latency": ("int", "Cycles per hop (router and link) on a ring or mesh, or for the crossbar traversal.", "1 to 4"),
    "mem.noc.link_bytes": ("int", "Bytes a link carries per cycle; a message of b bytes occupies each link of its path for ceil(b / link_bytes) cycles (a cache line plus an 8-byte header with data, 8 bytes without).", "16 to 64"),
    "mem.noc.mesh_columns": ("int", "Mesh columns (0 = the smallest near-square grid that holds the cores and slices).", "0, 2 to 8"),
    "mem.noc.mc_placement": ("enum", "Where the memory controllers sit. `none`: behind the L3 slices, so a DRAM request takes no network hops (as before). `corners` or `edges`: one controller per DRAM channel (`mem.dram.channels`) on the interconnect; a slice's miss crosses the network to the controller of the line's channel and the data comes back, and write-backs to memory travel the same way. On a mesh `corners` uses the four corners (two controllers diagonally opposite) and `edges` the middles of the edges; on a ring both spread the controllers evenly (`edges` half a spacing further); on a crossbar each controller has a port. Needs a topology.", "`none`, `corners`, `edges`"),
    "mem.phys_alloc": ("enum", "Placement of the cores' addresses in physical memory: `identity`, or `random_4k` (each 4 KiB page on a pseudo-random, deterministic frame, as an OS allocator scatters pages; physically indexed L2/L3 sets and DRAM banks then see page-random placement, and prefetchers do not cross pages).", "`identity`, `random_4k`"),
    # sim
    "sim.max_insts": ("int", "Stop after this many committed instructions per thread (0 = run to completion). With `sim.multithreaded`, over all threads together.", "0 or more"),
    "sim.max_cycles": ("int", "Stop after this many cycles (0 = no limit). A run stops at 2^50 cycles in any case (`cycle limit reached`), a limit that only a long sleep of a multithreaded program reaches.", "0 or more"),
    "sim.warmup_insts": ("int", "Instructions executed functionally first, warming caches and predictors.", "0 to 10^8"),
    "sim.fast_forward_insts": ("int", "Instructions skipped purely functionally, without warming.", "0 or more"),
    "sim.roi_only": ("bool", "Time only the region between `simpipe_roi(1)` and `simpipe_roi(0)`. The rest of the program still runs, untimed, so its output and exit code are complete.", "`true`, `false`"),
    "sim.pipeview_capacity": ("int", "Keep pipeline timestamps for the last N micro-ops (0 = off). Needed for Kanata logs and `Simulator.pipeview()`.", "0 to 100000"),
    "sim.strict_syscalls": ("bool", "Stop with an error at the first unimplemented Linux system call instead of returning ENOSYS (calls are always counted in the statistics).", "`true`, `false`"),
    "sim.strict_memory": ("bool", "Stop with an error at a load or store to a page the program never mapped (outside its ELF segments, stack, heap and mmaps), such as a null or wild pointer. Off: such loads read zero and stores create the page.", "`true`, `false`"),
    "sim.max_guest_mem_mb": ("int", "Stop with an error when the memory a program has written exceeds this many MiB, per hardware thread, instead of exhausting the host (0 = no limit). The files it writes share the limit (writes beyond it fail with ENOSPC).", "512 to 65536"),
    "sim.sample_interval": ("int", "Time-series sample interval in cycles (0 = off).", "0, 1000 to 100000"),
    "sim.max_samples": ("int", "Most time-series samples kept (0 = no limit). When the series reaches it, adjacent samples merge in pairs and the interval doubles, so a long run keeps covering the whole run in a bounded series that equals the one a run with the coarser interval records. The current interval is the spacing of the last two samples. An odd value merges like the even number below it.", "0, or 2 to 1048576 (default 65536)"),
    "sim.profile": ("bool", "Per-PC cycle attribution profile (hot spots).", "`true`, `false`"),
    "sim.echo_stdout": ("bool", "Echo program output while simulating.", "`true`, `false`"),
    "sim.deadlock_cycles": ("int", "Abort if nothing commits for this many cycles (deadlock guard).", "10^5 to 10^7"),
    "sim.sampling.unit_insts": ("int", "SMARTS: instructions measured in detail per sampling unit.", "1000 to 100000"),
    "sim.sampling.detail_warmup_insts": ("int", "SMARTS: detailed but unmeasured warm-up before each unit; below 2000 the IPC estimate is biased low.", "2000 to 10000"),
    "sim.sampling.interval_insts": ("int", "SMARTS: distance between unit starts; the gap is functionally warmed.", "10^5 to 10^7"),
    "sim.multithreaded": ("bool", "Run the program as one multithreaded process: the threads it creates (pthreads, `clone`) share its memory and are scheduled onto every hardware context (`cores` x `inorder.threads` or `ooo.threads`), with coherent caches. `sim.max_insts` then counts the instructions of all threads together. Off: every hardware context runs its own copy of the program. See [Multithreaded programs](multicore.html).", "`true`, `false`"),
    "sim.thread_quantum": ("int", "Multithreaded runs: instructions a thread may run before it is preempted in favour of a ready thread, when there are more runnable threads than hardware contexts (round robin). 0 = a thread keeps its context until it blocks, yields or exits.", "10^4 to 10^6"),
    "sim.thread_placement": ("enum", "Multithreaded runs: where a thread that becomes runnable goes when several hardware contexts are idle and allowed. `spread`: the lowest-numbered context, which puts one thread on each core before using a core's second hardware thread. `compact`: fill every hardware context of a core before the next core. Matters only with several hardware contexts per core (`inorder.threads`). See [Scheduling](multicore.html#how-threads-run).", "`spread`, `compact`"),
    "sim.os.syscall_cycles": ("int", "Multithreaded timing runs: cycles every system call spends in the kernel. The hardware context fetches nothing meanwhile; the cycles are counted as `os_cycles` of the context and the thread. 0 = system calls take no time.", "0, 100 to 2000"),
    "sim.os.context_switch_cycles": ("int", "Multithreaded timing runs: cycles to put a thread on a hardware context (saving and restoring registers, scheduler work), paid by that context before the thread runs. The main thread's first dispatch is free. 0 = switches take no time.", "0, 1000 to 10000"),
    "sim.os.futex_wake_cycles": ("int", "Multithreaded timing runs: extra cycles per thread a futex wake (or a thread exit) wakes, paid by the waking thread's context, on top of `sim.os.syscall_cycles`.", "0, 100 to 1000"),
    # gpu (heterogeneous mode)
    "gpu.preset": ("string", "GPU preset attached to the CPU for heterogeneous runs: the program drives it through the device system calls of `examples/hetero/simpipe_gpu.h`, on the CPU's clock and DRAM. Empty = no GPU. `simpipe run --gpu-preset` sets it.", "empty, `edu-tiny`, `edu-small`, `research-medium`, `research-large`"),
    "gpu.set": ("list", "Overrides of the attached GPU's configuration as `KEY=VALUE` strings with dotted paths, for example `[\"l2_slices=4\"]` (`simpipe run --gpu-set`).", "any GPU parameter"),
    # energy
    "energy.vdd": ("float", "Supply voltage of the energy model, in volts. The default parameter table is for 0.8 V; dynamic energies scale with (vdd / 0.8)^2 and static powers with vdd / 0.8.", "0.6 to 1.1"),
    "energy.dynamic_scale": ("float", "Factor applied to every per-event energy (for calibration or what-if studies).", "0.1 to 10"),
    "energy.static_scale": ("float", "Factor applied to every static (leakage) power; 0 removes static energy.", "0 to 10"),
    "energy.overrides": ("table", "Energy parameters that replace the defaults, by name, for example `{\"l1d.access_pj\" = 25, \"core.static_mw\" = 40}`. `simpipe config --energy-table` lists the names, units and defaults.", "names from the table"),
    "energy.table": ("string", "File (TOML or JSON) with a flat table of energy parameters (name = value) that replace the defaults; `energy.overrides` win over it. Empty: none.", "a path, or empty"),
    # vector
    "vector.vlen": ("int", "RISC-V VLEN: bits per vector register, a power of two. Programs read it from `vlenb` and through the `vl` that `vsetvli` returns, so compiled vector code adapts to it. ELEN is 64.", "128 to 1024"),
    "vector.datapath_bits": ("int", "Bits of a vector register the vector unit processes per cycle (one beat): `datapath_bits / SEW` elements per cycle. An instruction over a full register takes `vlen / datapath_bits` beats per register of its group.", "64 to vlen"),
    # custom units
    "custom.units": ("list", "Custom units of every core, reached by the RISC-V custom-0 instruction `cx.<slot>.<func>` (and the `SIMPIPE_CX` system call): at most four, one per slot. Each entry has the fields of the custom-unit table below.", "0 to 4 entries"),
}

# Fields of one custom unit (custom.units[i]).
CUSTOM_UNIT: dict[str, tuple[str, str, str, str]] = {
    "name": ("string", "-", "Unique name; also the name of the unit's functional-unit pool in the statistics.", "[a-z][a-z0-9_]{0,15}"),
    "slot": ("int", "0", "funct3 of the `cx` instruction; unique.", "0 to 3"),
    "impl": ("string", "-", "`builtin:mac_array`, `builtin:dot`, or `python:<module>:<qualname>` (a Python component; needs Python components enabled).", "see the guide"),
    "params": ("table", "{}", "Parameters of the implementation, for example `{ m = 4, n = 4, k = 16, dtype = \"i8\" }` for `builtin:mac_array`.", "per implementation"),
    "path": ("string", "\"\"", "Python components: directory put on `sys.path`, relative to the file that sets it.", "a path, or empty"),
    "count": ("int", "1", "Units per core (calls in flight at once when blocking).", "1 to 64"),
    "latency": ("int", "1", "Result latency in cycles; a unit may return a different latency per call (built-ins add their compute time).", "1 to 1048576"),
    "pipelined": ("bool", "true", "A unit accepts a new call every cycle (true) or is busy for the whole latency.", "true, false"),
    "interval": ("int", "0", "Cycles between calls on one unit (0: from `pipelined`).", "0 to 1048576"),
    "serialize": ("bool", "false", "The instruction serializes like a fence.", "true, false"),
    "mem": ("string", "\"cached\"", "`cached`: the lines the unit reads and writes go through the core's L1D when the call issues (misses, MSHRs, coherence and DRAM contention included). `bandwidth`: only the `mem_bytes_per_cycle` term.", "cached, bandwidth"),
    "mem_bytes_per_cycle": ("float", "0", "`cached`: a throughput cap of the unit's memory port (0 = none). `bandwidth`: the only memory timing (0 = untimed).", "0 to 1024"),
    "energy_pj": ("float", "0", "Energy of one call (0 = 50 pJ): the `op.customN_pj` parameter of the unit's slot.", "0 to 100000"),
}

CACHE: dict[str, tuple[str, str, str]] = {
    "name": ("string", "Name used in reports (`l1i`, `l1d`, `l2`, `l3`).", "any"),
    "size_kb": ("int", "Capacity in KiB (at most 1 GiB and 16,777,216 lines).", "8 to 65536"),
    "assoc": ("int", "Ways per set.", "1 to 32"),
    "line_bytes": ("int", "Line size in bytes.", "32 to 128"),
    "hit_latency": ("int", "Tag and data access latency in cycles.", "1 to 60"),
    "mshrs": ("int", "Miss-status holding registers: outstanding misses. Limits memory-level parallelism: a miss allocates at the first cycle with fewer than `mshrs` entries live and otherwise waits, however many misses are queued. The cache statistics `mshr_peak_live` and `mshr_overruns` report the most entries live at once and the misses resolved out of time order that exceeded the limit.", "1 to 128"),
    "ports": ("int", "Accesses accepted per cycle.", "1 to 4"),
    "replacement": ("enum", "Replacement policy: `lru`, `plru` (tree pseudo-LRU), `srrip` (2-bit RRIP), `random`, `drrip` (set dueling between SRRIP and bimodal RRIP insertion), `ship` (PC-signature-based insertion over RRIP), or a policy registered in `mem/replacement/` (see the guide's Extending page).", "`lru`, `plru`, `srrip`, `random`, `drrip`, `ship`"),
    "write_miss": ("enum", "Write-miss policy: `fetch` (write-allocate), `validate` (allocate without fetching; a later read of a line that stores wrote only in part fetches it), `no_allocate`.", "`fetch`, `validate`, `no_allocate`"),
    "prefetcher": ("object", "Prefetcher: `{kind = \"none\"}`, `{kind = \"next_line\", degree = N}`, `{kind = \"stride\", degree = N, table = M}` (PC-indexed), `{kind = \"stream\", degree = N, distance = D, streams = S}` (ascending and descending streams, up to D lines ahead) or `{kind = \"best_offset\", degree = N}` (learns the most timely line offset).", "degree 1 to 8"),
    "prefetch_throttle": ("bool", "Throttle the next-line prefetcher by its accuracy: every 256 prefetches, below 25% useful it issues on every 4th, then every 16th trigger; above 50% it steps back up.", "`true`, `false`"),
    "inclusion": ("enum", "Relation to the levels above (L2 and L3; L1s must be `non_inclusive`): `non_inclusive` (lines filled at every level, replaced independently), `inclusive` (replacing a line here invalidates it above, writing back a dirty copy) or `exclusive` (a hit moves the line up, misses fill only the level above, and lines replaced above move here: a victim cache with the combined capacity; its prefetcher trains on the misses from above and fills this level, and its replacement policy learns from those misses).", "`non_inclusive`, `inclusive`, `exclusive`"),
}

DRAM: dict[str, tuple[str, str, str]] = {
    "preset": ("enum", "DRAM technology. Setting it loads the preset into the device keys (`clock_ghz`, every `t_*`, `banks`, `bank_groups`, `row_bytes`, `bytes_per_cycle`, `channels`) and rescales `overhead` and `page_timeout` to the new clock; keys set after it, or beside it in a file, override single values. `custom` keeps the keys as written. See the DRAM technologies section above.", "`custom`, `ddr4-3200`, `ddr5-4800`, `ddr5-6400`, `lpddr5-6400`, `hbm2e`"),
    "clock_ghz": ("float", "Clock whose cycles the timing keys, `overhead`, `page_timeout` and `bytes_per_cycle` count. Each value `n` costs `ceil(n x freq_ghz / clock_ghz)` core cycles. A preset sets the device's command clock (the keys are then JEDEC nCK values); the default 3.0 is a reference clock equal to the CPU presets' clock. 0 = the keys are core cycles and do not follow `freq_ghz` (the behaviour before 0.1.4).", "0, 0.8 to 3.2"),
    "t_cas": ("int", "Column access latency (row hit, tCL), in `clock_ghz` cycles.", "14 to 52"),
    "t_rcd": ("int", "Row activate to column command, in `clock_ghz` cycles.", "14 to 52"),
    "t_rp": ("int", "Precharge latency, in `clock_ghz` cycles.", "14 to 52"),
    "t_ras": ("int", "Minimum time a row stays open after activation.", "34 to 110"),
    "t_rrd": ("int", "Minimum spacing of activates to different banks of a channel (tRRD_S: different bank groups, or every activate without groups).", "2 to 16"),
    "t_rrd_l": ("int", "Activate spacing within one bank group (tRRD_L). 0 = `t_rrd`. Used when `bank_groups > 1`.", "0, 6 to 16"),
    "t_faw": ("int", "Window in which at most four activates may be issued per channel.", "16 to 90"),
    "t_ccd": ("int", "Minimum spacing of column commands to the same bank (tCCD_S; usually the burst length).", "2 to 8"),
    "t_ccd_l": ("int", "Column command spacing within one bank group (tCCD_L), enforced across the banks of the group. 0 = `t_ccd`. Used when `bank_groups > 1`.", "0, 4 to 16"),
    "t_wtr": ("int", "Write-to-read turnaround: a read column waits this long after the end of write data on its channel (tWTR_S).", "4 to 22"),
    "t_wtr_l": ("int", "Write-to-read turnaround after write data of the same bank group (tWTR_L). 0 = `t_wtr`. Used when `bank_groups > 1`.", "0, 10 to 32"),
    "t_rtw": ("int", "Read-to-write turnaround: a write column waits this long after a read column on its channel.", "8 to 22"),
    "t_cwl": ("int", "Write latency (CWL / WL): write data starts this long after its column command (read data after `t_cas`). Added in 0.1.5; default DDR4-3200 CWL 16 tCK.", "8 to 50"),
    "t_wr": ("int", "Write recovery (tWR): a row is precharged no earlier than this long after the end of its last write's data. Added in 0.1.5; default 15 ns.", "24 to 96"),
    "t_rtp": ("int", "Read to precharge (tRTP): a row is precharged no earlier than this long after its last read column. Added in 0.1.5; default 7.5 ns.", "6 to 24"),
    "t_refi": ("int", "Refresh interval: every channel is refreshed (all banks) this often; 0 disables refresh. DDR4: 7.8 us. It must exceed a refresh plus the longest row cycle (`t_rfc + t_rcd + max(t_ras, max(t_ccd, burst) + max(t_rtp, t_cwl + burst + t_wr)) + t_rp`).", "0, 3000 to 25000"),
    "t_rfc": ("int", "Refresh cycle time: the banks of a channel are unavailable this long per refresh. DDR4 8 Gb: 350 ns.", "200 to 1100"),
    "banks": ("int", "Banks per channel.", "8 to 32"),
    "bank_groups": ("int", "Bank groups per channel; must divide `banks`. Consecutive `interleave_bytes` chunks of a channel rotate through the groups. 1 = no bank groups (the `_l` keys are not used).", "1, 4, 8"),
    "row_bytes": ("int", "Row (page) size in bytes.", "1024 to 8192"),
    "bytes_per_cycle": ("float", "Data bandwidth of each channel, in bytes per `clock_ghz` cycle (bus width x transfers per clock).", "4 to 32"),
    "channels": ("int", "Independent channels (DDR5 subchannels, LPDDR5 channels, HBM pseudo-channels).", "1 to 32"),
    "interleave_bytes": ("int", "Address interleaving granularity across channels.", "64 to 4096"),
    "mapping": ("enum", "Address mapping: `linear` (channel from the bits above `interleave_bytes`, row groups rotate through banks), `bank_hash` (bank offset by a hash of the row), `wide` (also the channel offset by a hash of all upper bits, so power-of-two strides use every channel).", "`linear`, `bank_hash`, `wide`"),
    "overhead": ("int", "Fixed controller and interconnect overhead, in `clock_ghz` cycles.", "10 to 200"),
    "write_queue": ("int", "Write-queue high watermark per channel. Writes are served in write mode, entered at this watermark or when no read waits, and left below half of it once reads wait.", "16 to 64"),
    "scheduler": ("enum", "Bank scheduling: `fr_fcfs` (row hits first, capped by `frfcfs_cap`) or `fcfs` (arrival order).", "`fr_fcfs`, `fcfs`"),
    "frfcfs_cap": ("int", "FR-FCFS-Cap: after this many accesses to an open row, requests stop overtaking an older request to another row of the bank (0 = no cap).", "0, 4 to 32"),
    "page_policy": ("enum", "Row-buffer policy: `open` (close on a conflict), `closed` (precharge after the last queued access), `timeout` (precharge after `page_timeout` idle cycles).", "`open`, `closed`, `timeout`"),
    "page_timeout": ("int", "Idle `clock_ghz` cycles before a row is closed under the `timeout` policy.", "50 to 2000"),
}

GPU: dict[str, tuple[str, str, str]] = {
    "name": ("string", "Name shown in reports.", "any"),
    "num_sms": ("int", "Compute Units (CUs).", "1 to 128"),
    "warp_size": ("int", "Threads per Sub-Group (SG): the SG size.", "8, 16, 32, 64"),
    "max_warps_per_sm": ("int", "Resident SG slots per CU (occupancy limit).", "16 to 64"),
    "max_blocks_per_sm": ("int", "Resident Work-Groups (WGs) per CU (occupancy limit).", "8 to 32"),
    "regs_per_sm": ("int", "32-bit registers per CU, divided among resident threads (occupancy limit).", "16384 to 65536"),
    "reg_alloc_granularity": ("int", "Registers are allocated per thread in multiples of this.", "1 to 8"),
    "max_regs_per_thread": ("int", "Largest register count a kernel may use.", "63 to 255"),
    "shared_mem_per_sm": ("int", "Local memory per CU in bytes (occupancy limit); OpenCL `__local` and `.local` data live here.", "16384 to 229376"),
    "schedulers_per_sm": ("int", "SG schedulers (CU partitions). SG slot w belongs to scheduler w mod N.", "1 to 4"),
    "issue_width": ("int", "Instructions each scheduler can issue per cycle, from different SGs.", "1 to 2"),
    "scheduler": ("enum", "SG scheduling policy: `lrr` loose round-robin, `gto` greedy-then-oldest, `two_level`.", "`lrr`, `gto`, `two_level`"),
    "two_level_active": ("int", "Active-set size of the two-level scheduler.", "4 to 16"),
    "alu": ("pipe", "ALU pipeline: `units` per CU, `lanes` per unit (initiation interval = SG size / lanes), `latency` (cycles from issue to the results of every lane, the passes over a narrow unit included: never less than the initiation interval).", "lanes 8 to 32"),
    "sfu": ("pipe", "Special-function pipeline (rcp, sqrt, sin, div, ...); `latency` as for `alu`, never less than the initiation interval.", "lanes 4 to 16"),
    "ldst": ("pipe", "Load/store pipeline.", "lanes 16 to 32"),
    "int_div_latency": ("int", "Integer div/rem latency.", "20 to 60"),
    "shfl_latency": ("int", "SG shuffle and vote latency.", "2 to 10"),
    "shared_latency": ("int", "Local-memory access latency (plus conflict degree - 1).", "20 to 40"),
    "shared_banks": ("int", "Local-memory banks.", "16 to 32"),
    "shared_bank_bytes": ("int", "Bytes per bank word.", "4 to 8"),
    "sector_bytes": ("int", "Coalescing and cache sector size.", "32"),
    "atomic_serialize_cycles": ("int", "Cycles of one atomic pass at its serialization point; lanes on the same address take one pass each.", "1 to 8"),
    "atomic_unit": ("enum", "L2 atomic serialization points: `sector` (atomics to one 32-byte sector take turns) or `address`.", "`sector`, `address`"),
    "warm_caches": ("bool", "Keep cache contents and DRAM open rows between launches on the same device (default: cold caches).", "false, true"),
    "block_launch_latency": ("int", "Cycles before a newly dispatched WG starts.", "0 to 100"),
    "cta_dispatch_per_cycle": ("int", "New WGs each CU accepts per cycle.", "1 to 4"),
    "kernel_launch_latency": ("int", "Fixed cycles paid by every kernel launch before the first WG starts.", "0 to 5000"),
    "host_threads": ("int", "Host threads that simulate CUs in parallel (0 = automatic). Results are identical for any value.", "0 to the host core count"),
    "exec_model": ("enum", "Execution model: `simt` (lockstep SGs with a reconvergence stack), `its` (independent thread scheduling: per-thread PCs with convergence barriers) or `mimd` (every thread an independent scalar context).", "`simt`, `its`, `mimd`"),
    "its": ("table", "ITS settings: `yield_backedges` = backward branches of a loop that reads memory the running lanes may take with the loop's watched state unchanged (a spin), with no lane arriving at a convergence barrier in between, before the waiting lanes are released (forward progress; default 2). The watched state is what can end the loop: its branch and exit predicates, the registers they are computed from within the loop, and the results of its loads and atomics (a count of attempts is not watched). A loop whose watched state changes yields after 32 times as many; loops that compute in registers never yield.", "`yield_backedges` 1 to 64"),
    "mimd": ("table", "MIMD settings: `cores_per_sm` (scalar cores per CU; 0 = ALU units x lanes), `threads_per_core` (0 = SIMT thread capacity / cores), `thread_policy` (`rr` or `gto`), `coalesce_window` (cycles; 0 = no merging of requests from different threads).", "see the GPU README"),
    "l1": ("cache", "Per-CU L1 data cache (write-through, no-write-allocate).", "see cache fields"),
    "l2": ("cache", "L2 shared by all CUs (write-back, write-validate).", "see cache fields"),
    "dram": ("dram", "Device DRAM, same fields as the CPU DRAM model; its timings count cycles of `dram.clock_ghz` (1.4 in the presets, so they are GPU cycles at the default clock). `dram.preset` loads a DRAM technology as for the CPU.", "see DRAM fields"),
    "clock_ghz": ("float", "GPU core clock, the only GPU clock. Converts cycles to seconds (energy and power, the roofline's GOP/s and GB/s) and the DRAM timings to GPU cycles: at a higher clock a DRAM access costs more cycles and the same time.", "1.0 to 2.5"),
    "timeline_interval": ("int", "Per-CU timeline sample interval in cycles (0 = off).", "0, 50 to 1000"),
    "max_cycles": ("int", "Abort the launch after this many cycles (0 = no limit).", "0 or more"),
    "l2_slices": ("int", "Address-interleaved L2 slices. `l2.size_kb`, `l2.ports` and `l2.mshrs` are totals divided among the slices; each slice has its own sets, ports and MSHRs. 1 = one L2.", "1, or the DRAM channel count"),
    "xbar": ("table", "Crossbar between the CUs' L1s and the L2 slices: `latency` (cycles between ports), `port_bytes` (bytes per cycle per port and direction; 0 = unlimited), `interleave_bytes` (bytes per slice before the next; a power of two). The default, latency 0 and unlimited bandwidth, has no timing effect.", "latency 0 to 40, port_bytes 0 or 16 to 128"),
    "host_link": ("table", "Host-device link of timed copies (streams, launch plans, heterogeneous mode): `latency` (GPU cycles per copy), `bandwidth_gbs` (GB/s per direction, converted to bytes per cycle at `clock_ghz`; files that still give the older `bytes_per_cycle` are converted at their clock), `full_duplex` (uploads and downloads overlap). A copy of b bytes takes latency + ceil(b x clock_ghz / bandwidth_gbs) cycles.", "latency 500 to 5000, bandwidth_gbs 4 to 64"),
    "matrix": ("table", "Matrix unit (`tmac`): `units` per CU split among the schedulers (0 = none), `macs_per_cycle` (f16/bf16 multiply-accumulates per cycle per unit), `int8_macs_per_cycle` (8-bit), `latency` (cycles from the end of a tile's occupancy of `ceil(M*N*K / rate)` cycles to its result).", "units 1 to 4, 64 to 1024 MAC/cycle"),
    "memory_model": ("enum", "Global memory model: `coherent` (every access takes effect at issue) or `relaxed` (stores reach other CUs via the L2, L1 hits can be stale until a fence or acquire).", "`coherent`, `relaxed`"),
    "energy": ("table", "Energy model: the same `vdd`, `dynamic_scale`, `static_scale`, `overrides` and `table` as the CPU `energy` keys; `simpipe config --gpu --energy-table` lists the parameters. Seconds come from the GPU `clock_ghz`.", "see the Energy page"),
    "barrier": ("table", "Work-group barrier timing: `release_latency` = cycles from the completion of a barrier instance (its last arrival, and for `barrier.wait.dev` the completion of the arriving SGs' global memory operations) until its waiting SGs can issue again; added once per instance. 0 = they resume the cycle after the last arrival.", "`release_latency` 0 to 40"),
    "custom_units": ("list", "Custom units reached by `xop.<name>[.<func>] D, A[, B[, C]]`, one table per unit: `name` (lowercase, unique), `impl` (`builtin:tile_mma`, `builtin:sg_dot`, or `python:<module>:<class>` for a Python component, which must be enabled), `params` (for the implementation; `tile_mma`: `m`, `n`, `k` 8 or 16, `input` `f16`/`bf16`/`s8`/`i8`/`u8`, `macs_per_cycle`: with a rate, busy `ceil(m*n*k / macs_per_cycle)` cycles and D ready `latency` cycles after that, as `tmac`), `path` (Python: directory put on `sys.path`, relative to the file), `units` (per CU, split among the schedulers), `latency` (result latency from issue, at least the occupancy), `interval` (cycles a unit is busy per SG instruction), `energy_pj` (per SG instruction; 0 = 50 pJ). Empty = none.", "0 to 4 units"),
}


def _load(data: Path, kind: str, name: str) -> dict[str, Any]:
    return json.loads((data / f"{kind}-{name}.json").read_text())


def _fmt(v: Any) -> str:
    if v is None:
        return "<code>null</code>"
    if isinstance(v, bool):
        return f"<code>{'true' if v else 'false'}</code>"
    if isinstance(v, dict):
        if "kind" in v:
            rest = ", ".join(f"{k}={x}" for k, x in v.items() if k != "kind")
            return f"<code>{html.escape(v['kind'])}</code>" + (f" <small>({html.escape(rest)})</small>" if rest else "")
        return "<code>" + html.escape(json.dumps(v)) + "</code>"
    if isinstance(v, float):
        return f"<code>{v:.1f}</code>" if v.is_integer() else f"<code>{v:g}</code>"
    if isinstance(v, str):
        return f"<code>{html.escape(v)}</code>"
    return f"<code>{v}</code>"


def _md_code(s: str) -> str:
    """Tiny inline renderer for the hand-written descriptions (backticks only)."""
    parts = s.split("`")
    return "".join(html.escape(p) if i % 2 == 0 else f"<code>{html.escape(p)}</code>" for i, p in enumerate(parts))


def _get(tree: dict, path: str) -> Any:
    node: Any = tree
    for p in path.split("."):
        node = node[p] if isinstance(node, dict) else None
    return node


def _table(caption: str, rows: list[list[str]], head: list[str], cls: str = "dtable dtable--params") -> str:
    th = "".join(f'<th scope="col">{h}</th>' for h in head)
    body = []
    for r in rows:
        tds = "".join(f'<td data-label="{html.escape(head[k])}">{c}</td>' for k, c in enumerate(r))
        body.append(f"<tr>{tds}</tr>")
    return (f'<div class="table-scroll" tabindex="0" role="region" aria-label="{html.escape(caption)}">'
            f'<table class="{cls}"><caption>{caption}</caption><thead><tr>{th}</tr></thead><tbody>{"".join(body)}</tbody></table></div>')


def _section(title: str, hid: str, intro: str) -> str:
    return (f'<h3 id="{hid}">{title}<a class="anchor" href="#{hid}" aria-label="Link to this section">'
            f'<svg class="icon" aria-hidden="true"><use href="#i-link"/></svg></a></h3><p>{intro}</p>')


def config_tables(data: Path) -> str:
    tree = _load(data, "cpu", "ooo-medium")
    head = ["Parameter", "Type", "Default", "Meaning", "Typical range"]
    out = []
    groups = [
        ("Top level", "ref-top", "The root of the tree.", [k for k in CPU if "." not in k]),
        ("ooo: out-of-order core", "ref-ooo", "Used when <code>model = \"ooo\"</code>.", [k for k in CPU if k.startswith("ooo.")]),
        ("inorder: in-order multithreaded core", "ref-inorder", "Used when <code>model = \"inorder\"</code>. Defaults shown are the values stored in <code>ooo-medium</code>; the in-order presets change them.", [k for k in CPU if k.startswith("inorder.")]),
        ("bpred: branch prediction", "ref-bpred", "Shared by both core models.", [k for k in CPU if k.startswith("bpred.")]),
        ("mem: memory system", "ref-mem", "Cache levels are objects with the fields listed in the next table.", [k for k in CPU if k.startswith("mem.")]),
        ("sim: simulation control", "ref-sim", "Stop conditions, warm-up, instrumentation and sampling.", [k for k in CPU if k.startswith("sim.")]),
        ("gpu: heterogeneous mode", "ref-gpu-attach", "A GPU driven by the CPU program (see the CPU + GPU simulation page).", [k for k in CPU if k.startswith("gpu.")]),
        ("energy: energy and power model", "ref-energy", "Settings of the first-order energy model (see <a href=\"energy.html\">Energy and power</a>).", [k for k in CPU if k.startswith("energy.")]),
        ("vector: RISC-V vector unit", "ref-vector", "The V extension: register length and the width of the vector datapath. The vector functional units are the <code>vec</code> and <code>vecdiv</code> pools in <code>ooo.fus</code> and <code>inorder.fus</code>.", [k for k in CPU if k.startswith("vector.")]),
        ("custom: custom units", "ref-custom", "Hardware units reached by the custom instruction <code>cx</code>; empty by default.", [k for k in CPU if k.startswith("custom.")]),
    ]
    missing = set()
    seen = set(CPU)

    def leaves(node: Any, p: str):
        if isinstance(node, dict) and not ("kind" in node and p.endswith("prefetcher")):
            for k, v in node.items():
                yield from leaves(v, f"{p}.{k}" if p else k)
        else:
            yield p
    for leaf in leaves(tree, ""):
        if leaf.startswith(("mem.l1i.", "mem.l1d.", "mem.l2.", "mem.l3.", "mem.dram.", "ooo.fus", "inorder.fus")):
            continue
        if leaf not in seen:
            missing.add(leaf)
    if missing:
        raise SystemExit(f"config_reference.py: undocumented parameters: {sorted(missing)}")

    for title, hid, intro, keys in groups:
        rows = []
        for k in keys:
            typ, meaning, rng = CPU[k]
            v = _get(tree, k)
            default = "see below" if k.endswith(".fus") else ("object" if isinstance(v, dict) and "size_kb" in v else _fmt(v))
            rows.append([f"<code>{k}</code>", typ, default, _md_code(meaning), _md_code(rng)])
        out.append(_section(title, hid, intro))
        out.append(_table(f"{title} (defaults from ooo-medium)", rows, head))

    # caches
    levels = ["l1i", "l1d", "l2", "l3"]
    rows = []
    for f, (typ, meaning, rng) in CACHE.items():
        rows.append([f"<code>{f}</code>", typ] + [_fmt(tree["mem"][lv][f]) if tree["mem"][lv] else "-" for lv in levels]
                    + [_md_code(meaning)])
    out.append(_section("Cache fields: mem.l1i, mem.l1d, mem.l2, mem.l3", "ref-cache",
                        "Every cache level has the same fields. Address them as <code>mem.l1d.size_kb</code>, <code>mem.l2.prefetcher</code> and so on."))
    out.append(_table("Cache fields (defaults from ooo-medium)", rows,
                      ["Field", "Type", "l1i", "l1d", "l2", "l3", "Meaning"], "dtable dtable--params dtable--cache"))
    # dram
    undocumented = sorted(set(tree["mem"]["dram"]) - set(DRAM))
    if undocumented:
        raise SystemExit(f"config_reference.py: undocumented DRAM parameters: {undocumented}")
    rows = [[f"<code>mem.dram.{f}</code>", typ, _fmt(tree["mem"]["dram"][f]), _md_code(m), _md_code(r)] for f, (typ, m, r) in DRAM.items()]
    out.append(_section("mem.dram: DRAM", "ref-dram",
                        "A banked DRAM controller model. The defaults model single-channel DDR4-3200 without bank groups, in cycles of a 3 GHz reference clock; <code>preset</code> loads other technologies."))
    out.append(_table("DRAM fields (defaults from ooo-medium)", rows, head))
    # functional units
    rows = []
    for pool in tree["ooo"]["fus"]:
        def _op(o: dict[str, Any]) -> str:
            if o.get("interval"):
                return f"{o['class']} {o['latency']} (one every {o['interval']})"
            return f"{o['class']} {o['latency']}{'' if o['pipelined'] else ' (blocking)'}"
        ops = ", ".join(_op(o) for o in pool["ops"])
        rows.append([f"<code>{pool['name']}</code>", str(pool["count"]), html.escape(ops)])
    out.append(_section("Functional units: ooo.fus and inorder.fus", "ref-fus",
                        "A list of pools. Each pool has a <code>name</code>, a <code>count</code> of units and the "
                        "operation classes it serves with their latency in cycles. Pipelined units accept a new operation every cycle; "
                        "blocking units are busy for the whole latency, or for <code>interval</code> cycles when it is set (partially pipelined "
                        "units such as dividers). Integer and FP division have their own pools, so a divide does not block the multiplier "
                        "or the FP adders. Index pools by position, for example <code>-s ooo.fus.1.count=2</code> adds a second multiplier."))
    out.append(_table("ooo.fus in ooo-medium", rows, ["Pool", "Count", "Operation classes and latency (cycles)"]))
    # custom units
    rows = [[f"<code>{f}</code>", typ, _md_code(default), _md_code(m), _md_code(r)] for f, (typ, default, m, r) in CUSTOM_UNIT.items()]
    out.append(_section("Custom unit fields: custom.units", "ref-custom-unit",
                        "One entry of <code>custom.units</code> (an array of tables, <code>[[custom.units]]</code> in TOML). "
                        "Each unit adds a functional-unit pool named after it, serving the class <code>customN</code> of its slot."))
    out.append(_table("Custom unit fields", rows, head))
    return "\n".join(out)


PRESET_ROWS = [
    ("model", "Core model"), ("ooo.fetch_width", "Fetch width"), ("ooo.rename_width", "Rename width"),
    ("ooo.issue_width", "Issue width"), ("ooo.commit_width", "Commit width"), ("ooo.rob_size", "ROB"),
    ("ooo.iq_size", "Issue queue"), ("ooo.lq_size", "Load / store queue"),
    ("inorder.threads", "Threads"), ("inorder.issue_width", "In-order issue width"), ("inorder.execute_stages", "Execute stages"),
    ("inorder.forwarding", "Forwarding"), ("bpred.kind", "Branch predictor"), ("mem.perfect", "Perfect memory"),
    ("mem.l1d.size_kb", "L1D (KiB)"), ("mem.l2.size_kb", "L2 (KiB)"), ("mem.l3.size_kb", "L3 (KiB)"),
]


def preset_table(data: Path) -> str:
    trees = {p: _load(data, "cpu", p) for p in CPU_PRESETS}
    rows = []
    for path, label in PRESET_ROWS:
        cells = []
        for p in CPU_PRESETS:
            t = trees[p]
            ooo = t["model"] == "ooo"
            if (path.startswith("ooo.") and not ooo) or (path.startswith("inorder.") and ooo):
                cells.append('<span class="na">-</span>')
                continue
            if path == "ooo.lq_size":
                cells.append(f"{t['ooo']['lq_size']} / {t['ooo']['sq_size']}")
                continue
            try:
                v = _get(t, path)
            except TypeError:
                v = None
            if path.startswith("mem.l") and v is None:
                cells.append('<span class="na">none</span>')
            elif isinstance(v, bool):
                cells.append("yes" if v else "no")
            else:
                cells.append(html.escape(str(v).replace("_", " ")))
        rows.append([label] + cells)
    head = ["Parameter"] + [f"<code>{p}</code>" for p in CPU_PRESETS]
    th = "".join(f'<th scope="col">{h}</th>' for h in head)
    body = "".join("<tr>" + f'<th scope="row">{r[0]}</th>' + "".join(f"<td>{c}</td>" for c in r[1:]) + "</tr>" for r in rows)
    return (f'<div class="table-scroll" tabindex="0" role="region" aria-label="CPU presets compared">'
            f'<table class="dtable dtable--matrix"><caption>Key parameters of the CPU presets (from <code>simpipe config &lt;preset&gt;</code>)</caption>'
            f"<thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>")


def gpu_tables(data: Path) -> str:
    trees = {p: _load(data, "gpu", p) for p in GPU_PRESETS}
    t = trees["edu-small"]
    missing = [k for k in t if k not in GPU]
    if missing:
        raise SystemExit(f"config_reference.py: undocumented GPU parameters: {missing}")
    rows = []
    for k, (typ, meaning, rng) in GPU.items():
        v = t[k]
        if isinstance(v, dict) and "units" in v and "lanes" in v:
            d = f"<code>{v['units']}</code> units, <code>{v['lanes']}</code> lanes, latency <code>{v['latency']}</code>"
        elif isinstance(v, dict) and "size_kb" in v:
            d = f"<code>{v['size_kb']}</code> KiB, {v['assoc']}-way, {v['line_bytes']} B lines, hit <code>{v['hit_latency']}</code>"
        elif isinstance(v, dict) and "t_cas" in v:
            d = f"tCAS <code>{v['t_cas']}</code>, {v['channels']} channels, {v['bytes_per_cycle']:g} B/cycle each at {v['clock_ghz']:g} GHz"
        elif isinstance(v, dict):
            d = ", ".join(f"{kk} <code>{html.escape(str(vv))}</code>" for kk, vv in v.items())
        else:
            d = _fmt(v)
        rows.append([f"<code>{k}</code>", typ, d, _md_code(meaning), _md_code(rng)])
    out = [_table("GPU parameters (defaults from edu-small)", rows, ["Parameter", "Type", "Default", "Meaning", "Typical range"])]
    keys = [("num_sms", "CUs"), ("warp_size", "SG size"), ("max_warps_per_sm", "Max SGs / CU"), ("max_blocks_per_sm", "Max WGs / CU"),
            ("regs_per_sm", "Registers / CU"), ("shared_mem_per_sm", "Local memory / CU (bytes)"), ("schedulers_per_sm", "Schedulers / CU"),
            ("scheduler", "Scheduler"), ("matrix.units", "Matrix units / CU"), ("matrix.macs_per_cycle", "Matrix MACs / cycle / unit (16-bit)"), ("l1.size_kb", "L1 (KiB)"), ("l2.size_kb", "L2 (KiB)"), ("dram.channels", "DRAM channels")]
    head = ["Parameter"] + [f"<code>{p}</code>" for p in GPU_PRESETS]
    th = "".join(f'<th scope="col">{h}</th>' for h in head)
    body = "".join("<tr>" + f'<th scope="row">{lab}</th>' + "".join(f"<td>{html.escape(str(_get(trees[p], k)))}</td>" for p in GPU_PRESETS) + "</tr>" for k, lab in keys)
    out.append(f'<div class="table-scroll" tabindex="0" role="region" aria-label="GPU presets compared">'
               f'<table class="dtable dtable--matrix"><caption>GPU presets compared (from <code>simpipe config &lt;preset&gt; --gpu</code>)</caption>'
               f"<thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>")
    return "\n".join(out)

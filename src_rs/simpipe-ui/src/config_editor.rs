//! Generic configuration editor driven by the serde JSON tree of a config.
//! Works for both `SimConfig` (CPU) and `GpuConfig`.

use eframe::egui::{self, RichText};
use serde_json::{json, Map, Value};

use crate::theme;
use crate::widgets::{self, Icon};

/// Human label, unit suffix and explanation for well-known parameters.
pub fn meta(path: &str) -> Option<(&'static str, &'static str, &'static str)> {
    Some(match path {
        "model" => ("Core model", "", "Out-of-order superscalar core or multithreaded in-order pipeline."),
        "cores" => ("Cores", "", "Cores, each running a copy of the program, or the threads of one (multithreaded)."),
        "freq_ghz" => (
            "Clock",
            " GHz",
            "Core clock: converts cycles to seconds (also the time programs read), and the DRAM timings (at the DRAM clock) to core cycles.",
        ),
        "clock_ghz" => {
            ("GPU clock", " GHz", "GPU core clock: converts cycles to seconds (energy, roofline rates) and the DRAM timings (at the DRAM clock) to GPU cycles.")
        }
        "name" => ("Name", "", "Configuration name shown in reports."),
        "ooo.fetch_width" => ("Fetch width", " inst", "Instructions fetched per cycle."),
        "ooo.fetch_block_bytes" => ("Fetch block", " B", "Bytes per fetch block; fetch stops at block boundaries."),
        "ooo.max_taken_per_cycle" => (
            "Fetch blocks / cycle",
            "",
            "Fetch blocks started per cycle: each taken branch, and each sequential crossing of a fetch-block boundary, starts a new block.",
        ),
        "ooo.fetch_buffer" => ("Fetch buffer", " uops", "Capacity of the buffer between fetch and rename."),
        "ooo.frontend_latency" => ("Front-end depth", " cyc", "Cycles from fetch to rename (decode pipeline)."),
        "ooo.rename_width" => ("Rename width", " uops", "Micro-ops renamed and dispatched per cycle."),
        "ooo.issue_width" => ("Issue width", " uops", "Micro-ops issued to functional units per cycle."),
        "ooo.commit_width" => ("Commit width", " uops", "Micro-ops retired per cycle."),
        "ooo.rob_size" => ("ROB entries", "", "Reorder-buffer capacity: maximum micro-ops in flight."),
        "ooo.macro_fusion" => ("Macro-fusion", "", "x86: fuse a flag-setting ALU op with the next conditional branch."),
        "ooo.wrong_path" => (
            "Wrong-path execution",
            "",
            "Fetch and execute the predicted path after a misprediction until it resolves.",
        ),
        "ooo.threads" => (
            "SMT threads",
            "",
            "Simultaneous hardware threads per core; each keeps its own registers, rename map and queues.",
        ),
        "ooo.smt.fetch_policy" => {
            ("SMT fetch policy", "", "icount: the thread with the fewest micro-ops queued; rr: round robin.")
        }
        "ooo.smt.bpred_history" => {
            ("SMT branch history", "", "per_thread: private histories over shared tables; shared: one history.")
        }
        "ooo.smt.rob" => ("SMT ROB", "", "shared: one pool; partitioned: an equal share per thread."),
        "ooo.smt.iq" => ("SMT issue queue", "", "shared: one pool; partitioned: an equal share per thread."),
        "ooo.smt.lq" => ("SMT load queue", "", "shared: one pool; partitioned: an equal share per thread."),
        "ooo.smt.sq" => ("SMT store queue", "", "shared: one pool; partitioned: an equal share per thread."),
        "ooo.smt.regs" => ("SMT rename registers", "", "shared: one pool; partitioned: an equal share per thread."),
        "ooo.smt.store_buffer" => ("SMT store buffer", "", "shared: one pool; partitioned: an equal share per thread."),
        "ooo.store_drain_width" => {
            ("Store drain width", "/cyc", "Stores written from the store buffer to the L1D per cycle.")
        }
        "inorder.store_buffer" => {
            ("Store buffer", " entries", "Stores waiting to write the L1D; covered loads forward.")
        }
        "inorder.fetch_blocking" => ("Blocking fetch", "", "Fetch waits for the previous fetch group to deliver."),
        "inorder.switch_quantum" => {
            ("Switch quantum", " cyc", "COARSE: switch threads after this many cycles (0 = only on stalls).")
        }
        "inorder.switch_penalty" => ("Switch penalty", " cyc", "COARSE: cycles lost when switching threads."),
        "bpred.btb_l0_entries" => {
            ("L0 BTB entries", "", "Small BTB that redirects taken branches with no bubble (0 = off).")
        }
        "bpred.btb_bubble" => {
            ("Taken-branch bubble", " cyc", "Fetch bubble for a taken branch that misses the L0 BTB.")
        }
        "bpred.update_at" => ("Train at", "", "fetch = instantly with the outcome; commit = when the branch retires."),
        "mem.coherence.protocol" => {
            ("Coherence", "", "mesi, moesi or none: keeps the cores' private caches coherent in multithreaded runs.")
        }
        "mem.coherence.dir_latency" => ("Directory latency", " cyc", "Directory lookup when there is no L3."),
        "mem.noc.topology" => {
            ("Interconnect", "", "none (monolithic L3), crossbar, ring or mesh between cores and L3 slices.")
        }
        "mem.noc.l3_slices" => {
            ("L3 slices", "", "Address-interleaved L3 slices (0 = one per core with an interconnect).")
        }
        "mem.noc.hop_latency" => ("Hop latency", " cyc", "Cycles per ring or mesh hop, or per crossbar traversal."),
        "mem.noc.link_bytes" => ("Link width", " B/cyc", "Bytes a link carries per cycle."),
        "mem.noc.mesh_columns" => ("Mesh columns", "", "Columns of the mesh (0 = near-square)."),
        "mem.noc.mc_placement" => (
            "Memory controllers",
            "",
            "none (behind the L3, no hops), corners or edges: one controller per DRAM channel on the network.",
        ),
        "mem.coherence.directory_entries" => {
            ("Directory entries", "", "Bounded directory size (0 = unbounded); evictions invalidate the copies.")
        }
        "mem.coherence.directory_assoc" => ("Directory ways", "", "Ways of each set of a bounded directory."),
        "sim.multithreaded" => {
            ("Multithreaded", "", "Run the program's threads (pthreads) on all hardware contexts, sharing memory.")
        }
        "sim.thread_quantum" => {
            ("Thread quantum", " inst", "Instructions before a thread yields to a ready one (0 = never preempt).")
        }
        "sim.thread_placement" => (
            "Thread placement",
            "",
            "spread: one thread per core first; compact: fill a core's hardware threads first.",
        ),
        "sim.os.syscall_cycles" => {
            ("System call cost", " cyc", "Multithreaded timing runs: cycles every system call spends in the kernel.")
        }
        "sim.os.context_switch_cycles" => {
            ("Context switch cost", " cyc", "Cycles to put a thread on a hardware context before it runs.")
        }
        "sim.os.futex_wake_cycles" => {
            ("Futex wake cost", " cyc", "Extra cycles per thread a futex wake (or a thread exit) wakes.")
        }
        "mem.phys_alloc" => {
            ("Physical frames", "", "identity, or random_4k: a deterministic scattering of 4 KiB pages per core.")
        }
        "sim.max_insts" => ("Instruction limit", "", "Stop after this many instructions per thread (0 = none)."),
        "sim.max_cycles" => ("Cycle limit", " cyc", "Stop after this many cycles (0 = none)."),
        "sim.warmup_insts" => {
            ("Warm-up", " inst", "Instructions run functionally first, warming caches and predictors.")
        }
        "sim.fast_forward_insts" => ("Fast-forward", " inst", "Instructions skipped functionally without warming."),
        "sim.roi_only" => ("Region of interest only", "", "Time only the code between the ROI markers."),
        "sim.pipeview_capacity" => {
            ("Pipeline capture", " uops", "Micro-ops kept for the pipeline view and Kanata export.")
        }
        "sim.profile" => ("Per-PC profile", "", "Collect per-instruction execution and stall counts."),
        "sim.deadlock_cycles" => ("Deadlock timeout", " cyc", "Stop with an error if nothing commits for this long."),
        "sim.echo_stdout" => ("Echo output", "", "Print the program's output while it runs."),
        "sim.sample_interval" => ("Sample interval", " cyc", "Cycles between time-series samples."),
        "sim.max_samples" => (
            "Max samples",
            "",
            "Most time-series samples kept (0 = no limit); beyond it adjacent samples merge in pairs and the interval doubles.",
        ),
        "sim.strict_syscalls" => ("Strict system calls", "", "Stop at the first unimplemented system call."),
        "vector.vlen" => ("VLEN", " bits", "Bits per vector register (RISC-V V); compiled vector code adapts to it."),
        "vector.datapath_bits" => {
            ("Vector datapath", " bits", "Bits of a vector register processed per cycle (one beat).")
        }
        "sim.sampling.unit_insts" => ("Sampling unit", " inst", "Instructions measured in detail per sample."),
        "sim.sampling.interval_insts" => ("Sampling interval", " inst", "Instructions between samples."),
        "sim.sampling.detail_warmup_insts" => {
            ("Detailed warm-up", " inst", "Detailed instructions before each measured unit.")
        }
        "ooo.iq_size" => ("Issue queue", " entries", "Unified scheduler capacity."),
        "ooo.lq_size" => ("Load queue", " entries", "In-flight loads."),
        "ooo.sq_size" => ("Store queue", " entries", "In-flight stores."),
        "ooo.store_buffer" => ("Store buffer", " entries", "Committed stores waiting to drain into the L1D."),
        "ooo.int_phys_regs" => ("Integer phys regs", "", "Integer physical register file size."),
        "ooo.fp_phys_regs" => ("FP phys regs", "", "Floating-point physical register file size."),
        "ooo.mispredict_penalty" => {
            ("Mispredict penalty", " cyc", "Extra cycles to redirect fetch after a mispredicted branch resolves.")
        }
        "ooo.decode_redirect_penalty" => ("BTB-miss bubble", " cyc", "Bubble when a direct branch misses in the BTB."),
        "ooo.mem_dep" => (
            "Memory dependence",
            "",
            "conservative: wait for older store addresses; store_sets: speculate and learn; oracle: perfect.",
        ),
        "ooo.store_forward_latency" => ("Store forwarding", " cyc", "Latency of store-to-load forwarding."),
        "inorder.threads" => ("Hardware threads", "", "Fine-grained multithreading: threads share one pipeline."),
        "inorder.fetch_width" => ("Fetch width", " inst", "Instructions fetched per request."),
        "inorder.fetch_queue" => ("Fetch queue", " inst", "Per-thread instruction queue."),
        "inorder.fetch_delay" => ("Extra fetch delay", " cyc", "Additional fetch latency (the legacy PREFETCH_DELAY)."),
        "inorder.issue_width" => ("Issue width", " inst", "Instructions issued per cycle."),
        "inorder.execute_stages" => ("Execute stages", "", "Pipeline depth between issue and commit."),
        "inorder.forwarding" => ("Bypass network", "", "Results usable after their latency instead of at writeback."),
        "inorder.thread_policy" => {
            ("Thread policy", "", "rr, event (stay on event instructions), coarse (switch on stall), icount.")
        }
        "inorder.branch_prediction" => ("Branch prediction", "", "Without prediction every taken branch flushes."),
        "inorder.branch_resolve_stage" => ("Branch resolve stage", "", "Cycles after issue at which branches resolve."),
        "inorder.mispredict_penalty" => ("Mispredict penalty", " cyc", "Extra refill cycles after a misprediction."),
        "bpred.kind" => (
            "Predictor",
            "",
            "Direction predictor: TAGE, TAGE-SC-L, perceptron, tournament, gshare, bimodal, static or perfect.",
        ),
        "bpred.table_bits" => ("Table size", " bits", "log2 of pattern-table entries."),
        "bpred.history_bits" => ("Global history", " bits", "History length for gshare and tournament."),
        "bpred.btb_entries" => ("BTB entries", "", "Branch target buffer capacity."),
        "bpred.btb_assoc" => ("BTB ways", "", "BTB associativity."),
        "bpred.ras_entries" => ("Return stack", " entries", "Return address stack depth."),
        "bpred.indirect_bits" => ("Indirect table", " bits", "log2 of indirect-target predictor entries."),
        "bpred.tage_tables" => ("TAGE tables", "", "Number of tagged tables."),
        "bpred.tage_table_bits" => ("TAGE table size", " bits", "log2 entries per tagged table."),
        "bpred.tage_tag_bits" => ("TAGE tag", " bits", "Tag width."),
        "bpred.tage_max_history" => ("TAGE max history", " bits", "Longest history length."),
        "bpred.perceptron_tables" => ("Perceptron tables", "", "Weight tables, one per history segment."),
        "bpred.perceptron_table_bits" => ("Perceptron table size", " bits", "log2 weights per table."),
        "bpred.perceptron_history" => ("Perceptron history", " bits", "Global history split between the tables."),
        "bpred.loop_bits" => ("Loop predictor", " bits", "TAGE-SC-L: log2 loop-predictor entries."),
        "bpred.sc_tables" => ("Corrector tables", "", "TAGE-SC-L: statistical-corrector tables."),
        "bpred.sc_table_bits" => ("Corrector table size", " bits", "TAGE-SC-L: log2 counters per table."),
        "bpred.indirect_kind" => ("Indirect predictor", "", "table = PC and path hash; ittage = tagged tables."),
        "bpred.ittage_tables" => ("ITTAGE tables", "", "Number of tagged tables."),
        "bpred.ittage_table_bits" => ("ITTAGE table size", " bits", "log2 entries per tagged table."),
        "bpred.ittage_tag_bits" => ("ITTAGE tag", " bits", "Tag width."),
        "bpred.ittage_max_history" => ("ITTAGE max history", " bits", "Longest history length."),
        "mem.perfect" => ("Perfect memory", "", "Every access hits with L1 latency (isolates the core)."),
        "num_sms" => ("CUs", "", "Number of Compute Units (CUs) on the GPU (num_sms)."),
        "warp_size" => ("SG size", " threads", "Threads per Sub-Group (SG), which issue together (warp_size)."),
        "max_warps_per_sm" => ("Max SGs / CU", "", "Resident SG slots per CU (max_warps_per_sm)."),
        "max_blocks_per_sm" => ("Max WGs / CU", "", "Resident Work-Groups (WGs) per CU (max_blocks_per_sm)."),
        "regs_per_sm" => ("Registers / CU", "", "32-bit registers per CU (limits occupancy; regs_per_sm)."),
        "reg_alloc_granularity" => ("Register granularity", "", "Registers are allocated per SG in multiples of this."),
        "max_regs_per_thread" => ("Max regs / thread", "", "Upper bound on registers a kernel may use."),
        "shared_mem_per_sm" => ("Local Memory / CU", " B", "Local Memory capacity per CU (shared_mem_per_sm)."),
        "schedulers_per_sm" => ("Schedulers / CU", "", "SG schedulers (issue partitions) per CU (schedulers_per_sm)."),
        "issue_width" => ("Issue width", "", "Instructions each scheduler may issue per cycle."),
        "scheduler" => ("SG scheduler", "", "lrr: round robin; gto: greedy-then-oldest; two_level: small active set."),
        "two_level_active" => ("Active set", " SGs", "Two-level scheduler: SGs competing for issue."),
        "int_div_latency" => ("Integer divide", " cyc", "Latency of integer division."),
        "shfl_latency" => ("Shuffle latency", " cyc", "SG shuffle latency."),
        "shared_latency" => ("Local Memory latency", " cyc", "Local Memory access latency (shared_latency)."),
        "shared_banks" => ("Local Memory banks", "", "Local Memory banks; conflicts serialize (shared_banks)."),
        "shared_bank_bytes" => ("Bank width", " B", "Bytes per Local Memory bank (shared_bank_bytes)."),
        "sector_bytes" => ("Sector size", " B", "Global-memory transaction granularity."),
        "atomic_serialize_cycles" => {
            ("Atomic serialization", " cyc", "Cycles of one atomic pass (one per lane on the same address).")
        }
        "atomic_unit" => ("Atomic unit", "", "sector: atomics to one sector take turns; address: per address."),
        "warm_caches" => ("Warm caches", "", "Keep cache contents between launches (default: cold)."),
        "block_launch_latency" => {
            ("WG launch latency", " cyc", "Cycles to launch a Work-Group (block_launch_latency).")
        }
        "cta_dispatch_per_cycle" => {
            ("WG dispatch rate", "/cyc", "New WGs each CU accepts per cycle (cta_dispatch_per_cycle).")
        }
        "kernel_launch_latency" => ("Kernel launch", " cyc", "Fixed overhead paid by every kernel launch."),
        "host_threads" => (
            "Host threads",
            "",
            "Host threads that simulate CUs in parallel (0 = automatic). Results are identical for any value.",
        ),
        "timeline_interval" => ("Timeline interval", " cyc", "Sampling interval of the timeline (0 = off)."),
        "max_cycles" => ("Cycle limit", " cyc", "Stop after this many cycles (0 = none)."),
        "units" => ("Units", "", "Pipelines of this kind per CU."),
        "lanes" => ("Lanes", "", "SIMD lanes per pipeline."),
        "latency" => ("Latency", " cyc", "Result latency."),
        "exec_model" => (
            "Execution model",
            "",
            "simt: lockstep SGs with a reconvergence stack; its: per-thread PCs and convergence barriers; \
             mimd: every thread on its own scalar core context.",
        ),
        "its.yield_backedges" => (
            "Yield after back-edges",
            "",
            "ITS: threads waiting at a convergence barrier are released when the running threads of their SG \
             spin (take this many backward branches of a loop that reads memory, with unchanged registers \
             and no thread arriving at the barrier in between): forward progress for spin locks.",
        ),
        "mimd.cores_per_sm" => ("Cores / CU", "", "MIMD: scalar in-order cores per CU (0 = alu.units x alu.lanes)."),
        "mimd.threads_per_core" => {
            ("Threads / core", "", "MIMD: hardware thread contexts per core (0 = Max SGs / CU x SG size / cores).")
        }
        "mimd.thread_policy" => ("Thread policy", "", "MIMD: rr = fine-grained round robin; gto = switch on stall."),
        "matrix.units" => {
            ("Matrix units / CU", "", "Matrix units (tmac) per CU, split among the schedulers (0 = none).")
        }
        "matrix.macs_per_cycle" => {
            ("Matrix rate (16-bit)", " MAC/cyc", "f16 / bf16 multiply-accumulates per cycle per matrix unit.")
        }
        "matrix.int8_macs_per_cycle" => {
            ("Matrix rate (8-bit)", " MAC/cyc", "8-bit integer multiply-accumulates per cycle per matrix unit.")
        }
        "matrix.latency" => ("Matrix latency", " cyc", "Cycles from the end of a tile's occupancy to its result."),
        "memory_model" => (
            "Memory model",
            "",
            "coherent: every access takes effect at once; relaxed: stores reach other CUs via the L2 and L1 hits \
             can be stale until a fence (membar) or acquire.",
        ),
        "mimd.coalesce_window" => (
            "Coalescing window",
            " cyc",
            "MIMD: merge a global request into one to the same sector made by a core of the CU within this many \
             cycles (0 = no coalescing across threads).",
        ),
        "barrier.release_latency" => (
            "Barrier release",
            " cyc",
            "Cycles from the completion of a WG barrier (last arrival, and the fence of a scoped barrier) until its \
             waiting SGs issue again; added once per barrier instance.",
        ),
        "l2_slices" => ("L2 slices", "", "Address-interleaved L2 slices; size, ports and MSHRs are split among them."),
        "xbar.latency" => ("Crossbar latency", " cyc", "Cycles a packet takes between a CU port and an L2 slice port."),
        "xbar.port_bytes" => {
            ("Crossbar port width", " B/cyc", "Bytes per cycle of each crossbar port and direction (0 = unlimited).")
        }
        "xbar.interleave_bytes" => ("Slice interleave", " B", "Consecutive bytes mapped to one L2 slice."),
        "host_link.latency" => ("Copy latency", " cyc", "Fixed cost of every host-device copy."),
        "host_link.bytes_per_cycle" => ("Link bandwidth", " B/cyc", "Host-device bytes per cycle in each direction."),
        "host_link.full_duplex" => ("Full duplex", "", "Uploads and downloads use separate directions and overlap."),
        "gpu.preset" => ("Attached GPU", "", "GPU preset the program drives (heterogeneous mode; empty = none)."),
        "gpu.set" => ("GPU overrides", "", "KEY=VALUE overrides of the attached GPU's configuration."),
        "ooo.vec_phys_regs" => {
            (
                "Vector phys regs",
                "",
                "Physical vector registers (RISC-V V reserves 32 per thread); 0 = automatic, 32 x threads + 32.",
            )
        }
        "sim.strict_memory" => (
            "Strict memory",
            "",
            "Stop at a load or store to a page the program never mapped (null or wild pointers) instead of reading zero.",
        ),
        "sim.max_guest_mem_mb" => (
            "Guest memory limit",
            " MiB",
            "Stop when a program's written memory exceeds this, per hardware thread (0 = no limit).",
        ),
        "energy.table" => (
            "Energy table file",
            "",
            "TOML or JSON file of name = value energy parameters (empty = none); overrides win over it.",
        ),
        "energy.overrides" => (
            "Energy overrides",
            "",
            "Energy parameters replacing the defaults, by name (simpipe config --energy-table lists them).",
        ),
        "mem.dram.scheduler" | "dram.scheduler" => (
            "DRAM scheduler",
            "",
            "fr_fcfs: row hits first (up to the FR-FCFS cap); fcfs: strict arrival order per bank.",
        ),
        _ => {
            let leaf = path.rsplit('.').next().unwrap_or(path);
            return match leaf {
                "name" => Some(("Name", "", "Name of this cache in the statistics.")),
                "size_kb" => Some(("Size", " KB", "Capacity.")),
                "assoc" => Some(("Associativity", " ways", "Ways per set.")),
                "line_bytes" => Some(("Line size", " B", "Cache line size.")),
                "hit_latency" => Some(("Hit latency", " cyc", "Tag + data access latency.")),
                "mshrs" => Some(("MSHRs", "", "Outstanding misses supported.")),
                "ports" => Some(("Ports", "", "Accesses accepted per cycle.")),
                "replacement" => Some((
                    "Replacement",
                    "",
                    "lru, plru, srrip, random, drrip (set dueling SRRIP / bimodal RRIP) or ship (PC-signature insertion).",
                )),
                "inclusion" => Some((
                    "Inclusion",
                    "",
                    "Relation to the levels above: non_inclusive, inclusive (back-invalidates) or exclusive (victim cache).",
                )),
                "vdd" => Some(("Supply voltage", " V", "Energy model: dynamic energy scales with V squared, leakage with V.")),
                "dynamic_scale" => Some(("Dynamic energy scale", "", "Energy model: factor on every per-event energy.")),
                "static_scale" => Some(("Static power scale", "", "Energy model: factor on every leakage power.")),
                "write_miss" => Some((
                    "Write miss",
                    "",
                    "fetch (write-allocate), validate (allocate without fetch) or no_allocate.",
                )),
                "preset" => Some((
                    "DRAM technology",
                    "",
                    "Loads a JEDEC-style preset into the DRAM keys (custom = keep the keys as they are).",
                )),
                "clock_ghz" => Some((
                    "DRAM clock",
                    " GHz",
                    "Clock the DRAM timings count cycles of; converted to core cycles (0 = already core cycles).",
                )),
                "t_cas" => Some(("tCAS", " clk", "Column access latency (row hit), in DRAM clocks.")),
                "t_rcd" => Some(("tRCD", " clk", "Row activate latency, in DRAM clocks.")),
                "t_rp" => Some(("tRP", " clk", "Precharge latency, in DRAM clocks.")),
                "t_ras" => Some(("tRAS", " clk", "Minimum row-open time.")),
                "t_rrd" => Some(("tRRD_S", " clk", "Activate-to-activate spacing (different bank groups).")),
                "t_rrd_l" => Some(("tRRD_L", " clk", "Activate spacing within a bank group (0 = tRRD_S).")),
                "t_faw" => Some(("tFAW", " clk", "Four-activate window.")),
                "t_ccd" => Some(("tCCD_S", " clk", "Column-to-column spacing (same bank, or different groups).")),
                "t_ccd_l" => Some(("tCCD_L", " clk", "Column spacing within a bank group (0 = tCCD_S).")),
                "bank_groups" => Some(("Bank groups", "", "Bank groups per channel (1 = none).")),
                "banks" => Some(("Banks", "", "Banks per channel.")),
                "row_bytes" => Some(("Row size", " B", "DRAM row (page) size.")),
                "bytes_per_cycle" => Some(("Bandwidth", " B/clk", "Data bandwidth per channel, per DRAM clock.")),
                "channels" => Some(("Channels", "", "Independent DRAM channels.")),
                "interleave_bytes" => Some(("Interleave", " B", "Channel interleaving granularity.")),
                "overhead" => {
                    Some(("Controller overhead", " clk", "Fixed controller and interconnect latency, in DRAM clocks."))
                }
                "write_queue" => Some(("Write queue", " entries", "Writes buffered before a drain burst.")),
                "t_refi" => Some(("tREFI", " clk", "Refresh interval (0 = no refresh).")),
                "t_rfc" => Some(("tRFC", " clk", "Refresh duration: the channel is blocked.")),
                "t_wtr" => Some(("tWTR_S", " clk", "Write-to-read turnaround (different bank groups).")),
                "t_wtr_l" => Some(("tWTR_L", " clk", "Write-to-read turnaround within a bank group (0 = tWTR_S).")),
                "t_rtw" => Some(("tRTW", " clk", "Read-to-write turnaround.")),
                "t_cwl" => Some(("CWL", " clk", "Write latency: write data starts this long after its column.")),
                "t_wr" => Some(("tWR", " clk", "Write recovery: end of write data to precharge.")),
                "t_rtp" => Some(("tRTP", " clk", "Read column to precharge.")),
                "page_policy" => Some(("Page policy", "", "open, closed, or timeout (close idle rows).")),
                "page_timeout" => {
                    Some(("Page timeout", " clk", "Idle DRAM clocks before a row closes (timeout policy)."))
                }
                "frfcfs_cap" => Some(("FR-FCFS cap", "", "Row hits that may overtake an older request (0 = FCFS).")),
                "mapping" => Some(("Address mapping", "", "linear, bank_hash, or wide (also hashes the channel).")),
                "prefetch_throttle" => {
                    Some(("Prefetch throttle", "", "Slow down a prefetcher whose prefetches are rarely used."))
                }
                "units" => Some(("Units", "", "Pipelines of this kind per CU.")),
                "lanes" => Some(("Lanes", "", "SIMD lanes per pipeline.")),
                "latency" => Some(("Latency", " cyc", "Result latency.")),
                _ => None,
            };
        }
    })
}

/// Display order of top-level CPU sections.
const CPU_ORDER: [(&str, &str); 9] = [
    ("ooo", "Out-of-order core"),
    ("inorder", "In-order pipeline"),
    ("bpred", "Branch predictor"),
    ("mem", "Memory hierarchy"),
    ("sim", "Simulation control"),
    ("energy", "Energy model"),
    ("vector", "Vector unit (RISC-V V)"),
    ("gpu", "Attached GPU (CPU + GPU)"),
    ("", ""),
];

static DIR_KINDS: std::sync::OnceLock<Vec<&'static str>> = std::sync::OnceLock::new();
static IND_KINDS: std::sync::OnceLock<Vec<&'static str>> = std::sync::OnceLock::new();

/// Names from a predictor registry, collected once.
fn registered(
    cell: &'static std::sync::OnceLock<Vec<&'static str>>,
    f: fn() -> Vec<&'static str>,
) -> &'static [&'static str] {
    cell.get_or_init(f).as_slice()
}

/// Known enum-valued keys and their variants.
fn enum_variants(path: &[String]) -> Option<&'static [&'static str]> {
    let key = path.last()?.as_str();
    let parent = if path.len() >= 2 { path[path.len() - 2].as_str() } else { "" };
    Some(match (parent, key) {
        (_, "model") => &["inorder", "ooo"],
        ("bpred", "kind") => registered(&DIR_KINDS, || simpipe_core::bpred::DirKind::all().map(|k| k.name()).collect()),
        ("bpred", "indirect_kind") => {
            registered(&IND_KINDS, || simpipe_core::bpred::IndirectKind::all().map(|k| k.name()).collect())
        }
        ("mimd", "thread_policy") => &["rr", "gto"],
        (_, "thread_policy") => &["rr", "event", "coarse", "icount"],
        (_, "exec_model") => &["simt", "its", "mimd"],
        (_, "mem_dep") => &["conservative", "store_sets", "oracle"],
        ("smt", "fetch_policy") => &["icount", "rr"],
        ("smt", "bpred_history") => &["per_thread", "shared"],
        ("smt", "rob" | "iq" | "lq" | "sq" | "regs" | "store_buffer") => &["shared", "partitioned"],
        (_, "replacement") => replacement_names(),
        (_, "inclusion") => &["non_inclusive", "inclusive", "exclusive"],
        (_, "write_miss") => &["fetch", "validate", "no_allocate"],
        ("dram", "scheduler") => &["fr_fcfs", "fcfs"],
        (_, "scheduler") => &["lrr", "gto", "two_level"],
        (_, "atomic_unit") => &["sector", "address"],
        (_, "memory_model") => &["coherent", "relaxed"],
        (_, "update_at") => &["fetch", "commit"],
        (_, "page_policy") => &["open", "closed", "timeout"],
        (_, "mapping") => &["linear", "bank_hash", "wide"],
        (_, "phys_alloc") => &["identity", "random_4k"],
        ("dram", "preset") => simpipe_core::mem::DRAM_PRESET_NAMES,
        ("coherence", "protocol") => &["mesi", "moesi", "none"],
        ("noc", "topology") => &["none", "crossbar", "ring", "mesh"],
        ("sim", "thread_placement") => &["spread", "compact"],
        ("noc", "mc_placement") => &["none", "corners", "edges"],
        (_, "class") => &[
            "nop", "int_alu", "int_mul", "int_div", "fp_add", "fp_mul", "fp_fma", "fp_div", "fp_sqrt", "fp_cvt",
            "fp_misc", "simd_alu", "simd_mul", "load", "store", "atomic", "branch", "jump", "system", "fence",
            "vec_alu", "vec_mul", "vec_fp", "vec_div", "vec_perm", "prefetch",
        ],
        _ => return None,
    })
}

/// JSON pointer of the `preset` key of the DRAM object at dotted `path`.
fn dram_pointer(path: &str) -> String {
    format!("/{}/preset", path.replace('.', "/"))
}

/// The label row of a list or map editor.
fn list_header(ui: &mut egui::Ui, path: &[String]) {
    let key = path.join(".");
    let (label, tip) = match meta(&key) {
        Some((l, _, t)) => (l.to_string(), t),
        None => (path.last().cloned().unwrap_or_default().replace('_', " "), ""),
    };
    let r = ui.label(RichText::new(label).family(theme::semibold()).color(theme::TEXT));
    if !tip.is_empty() {
        r.on_hover_text(tip);
    }
}

/// Text typed into the "add" field of a list or map editor, kept between
/// frames.
fn pending_text(ui: &egui::Ui, salt: egui::Id) -> String {
    ui.data(|d| d.get_temp::<String>(salt)).unwrap_or_default()
}

/// Editor for a list of strings (such as `gpu.set`): edit, remove and add
/// entries. Returns true if the list changed.
fn string_list(ui: &mut egui::Ui, path: &[String], arr: &mut Vec<Value>, id: &str) -> bool {
    let mut changed = false;
    list_header(ui, path);
    let mut remove = None;
    for (i, item) in arr.iter_mut().enumerate() {
        ui.horizontal(|ui| {
            let mut text = item.as_str().unwrap_or_default().to_string();
            if ui.add(egui::TextEdit::singleline(&mut text).desired_width(220.0)).changed() {
                *item = Value::String(text);
                changed = true;
            }
            if widgets::icon_button(ui, Icon::Close, "Remove this entry").clicked() {
                remove = Some(i);
            }
        });
    }
    if let Some(i) = remove {
        arr.remove(i);
        changed = true;
    }
    let salt = ui.scope_id().with((id, path.join("."), "add"));
    let mut text = pending_text(ui, salt);
    ui.horizontal(|ui| {
        let r = ui.add(egui::TextEdit::singleline(&mut text).hint_text("key=value").desired_width(220.0));
        let enter = r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
        if (widgets::button(ui, None, "Add", widgets::Kind::Ghost).clicked() || enter) && !text.trim().is_empty() {
            arr.push(Value::String(text.trim().to_string()));
            text.clear();
            changed = true;
        }
    });
    ui.data_mut(|d| d.insert_temp(salt, text));
    changed
}

/// Editor for a map from names to numbers (such as `energy.overrides`):
/// edit and remove values, add a name with a value. Returns true if the map
/// changed.
fn number_map(ui: &mut egui::Ui, path: &[String], map: &mut Map<String, Value>, id: &str) -> bool {
    let mut changed = false;
    list_header(ui, path);
    let mut remove = None;
    for (k, v) in map.iter_mut() {
        ui.horizontal(|ui| {
            ui.label(RichText::new(k).color(theme::TEXT_2));
            let mut x = v.as_f64().unwrap_or(0.0);
            let speed = drag_speed(x.abs());
            if ui.add(egui::DragValue::new(&mut x).speed(speed).max_decimals(6)).changed() {
                *v = json!(x);
                changed = true;
            }
            if widgets::icon_button(ui, Icon::Close, "Remove this entry").clicked() {
                remove = Some(k.clone());
            }
        });
    }
    if let Some(k) = remove {
        map.remove(&k);
        changed = true;
    }
    let salt = ui.scope_id().with((id, path.join("."), "add"));
    let mut text = pending_text(ui, salt);
    ui.horizontal(|ui| {
        let r = ui.add(egui::TextEdit::singleline(&mut text).hint_text("name = value").desired_width(220.0));
        let enter = r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
        if widgets::button(ui, None, "Add", widgets::Kind::Ghost).clicked() || enter {
            if let Some((name, value)) = parse_named_number(&text) {
                map.insert(name, json!(value));
                text.clear();
                changed = true;
            }
        }
    });
    ui.data_mut(|d| d.insert_temp(salt, text));
    changed
}

/// `name = value` or `name=value` with a number: the entry to add.
fn parse_named_number(text: &str) -> Option<(String, f64)> {
    let (name, value) = text.split_once('=')?;
    let name = name.trim();
    let value: f64 = value.trim().parse().ok()?;
    (!name.is_empty() && value.is_finite()).then(|| (name.to_string(), value))
}

/// The registered replacement policies.
fn replacement_names() -> &'static [&'static str] {
    static NAMES: std::sync::OnceLock<Vec<&'static str>> = std::sync::OnceLock::new();
    NAMES.get_or_init(simpipe_core::mem::replacement::names)
}

/// Default value of a prefetcher of the given kind (the registry's defaults).
pub fn prefetcher_of(kind: &str) -> Value {
    simpipe_core::mem::prefetch::default_of(kind)
        .and_then(|p| serde_json::to_value(p).ok())
        .unwrap_or_else(|| json!({"kind": "none"}))
}

/// Set a value by dotted path inside a JSON tree. Returns false if a parent is missing.
#[cfg(test)]
pub fn set_path(root: &mut Value, path: &str, v: Value) -> bool {
    let mut node = root;
    let parts: Vec<&str> = path.split('.').collect();
    for (i, p) in parts.iter().enumerate() {
        let last = i + 1 == parts.len();
        node = match node {
            Value::Object(m) => {
                if last {
                    m.insert(p.to_string(), v);
                    return true;
                }
                match m.get_mut(*p) {
                    Some(n) => n,
                    None => return false,
                }
            }
            Value::Array(a) => {
                let Ok(idx) = p.parse::<usize>() else { return false };
                if idx >= a.len() {
                    return false;
                }
                if last {
                    a[idx] = v;
                    return true;
                }
                &mut a[idx]
            }
            _ => return false,
        };
    }
    false
}

pub struct ConfigEditor {
    /// Defaults used when an optional (null) section is enabled.
    pub defaults: Value,
    pub filter: String,
}

impl ConfigEditor {
    pub fn new(defaults: Value) -> Self {
        ConfigEditor { defaults, filter: String::new() }
    }

    /// Draw the editor. Returns true if anything changed.
    pub fn ui(&mut self, ui: &mut egui::Ui, value: &mut Value, id: &str) -> bool {
        // Choosing a DRAM technology loads it into the DRAM keys.
        let presets: Vec<(&str, Option<Value>)> =
            ["mem.dram", "dram"].iter().map(|p| (*p, value.pointer(&dram_pointer(p)).cloned())).collect();
        let changed = self.draw(ui, value, id);
        if changed {
            for (p, before) in presets {
                let now = value.pointer(&dram_pointer(p)).cloned();
                if now.is_some() && now != before {
                    // An unknown name cannot be chosen from the list.
                    let _ = simpipe_core::mem::dram_presets::after_set(value, &format!("{p}.preset"));
                }
            }
        }
        changed
    }

    fn draw(&mut self, ui: &mut egui::Ui, value: &mut Value, id: &str) -> bool {
        let mut changed = false;
        ui.horizontal(|ui| {
            widgets::icon(ui, Icon::Search, 16.0, theme::TEXT_3);
            ui.add(
                egui::TextEdit::singleline(&mut self.filter)
                    .hint_text("Search parameters")
                    .desired_width(f32::INFINITY),
            );
        });
        ui.add_space(6.0);
        let filter = self.filter.to_lowercase();
        let Value::Object(map) = value else { return false };
        if map.contains_key("model") && map.contains_key("ooo") {
            // CPU: core basics first, then only the active core model.
            let model = map.get("model").and_then(|m| m.as_str()).unwrap_or("ooo").to_string();
            ui.label(theme::caption("Core"));
            egui::Grid::new((id, "core")).num_columns(2).spacing([10.0, 6.0]).min_col_width(140.0).show(ui, |ui| {
                for k in ["model", "cores", "freq_ghz"] {
                    if let Some(v) = map.get_mut(k) {
                        let p = vec![k.to_string()];
                        if Self::matches(&filter, &p, v) {
                            changed |= self.row(ui, &p, v, id);
                        }
                    }
                }
            });
            ui.add_space(6.0);
            for (k, title) in CPU_ORDER.iter().filter(|(k, _)| !k.is_empty()) {
                if (*k == "ooo" && model != "ooo") || (*k == "inorder" && model != "inorder") {
                    continue;
                }
                if let Some(v) = map.get_mut(*k) {
                    let path = vec![k.to_string()];
                    changed |= self.section(ui, &path, v, &filter, id, title, *k != "sim" && *k != "energy");
                }
            }
        } else {
            changed |= self.object_body(ui, &[], value, &filter, id, 0);
        }
        changed
    }

    /// A collapsible top-level section with a friendly title.
    #[allow(clippy::too_many_arguments)]
    fn section(
        &mut self,
        ui: &mut egui::Ui,
        path: &[String],
        v: &mut Value,
        filter: &str,
        id: &str,
        title: &str,
        open: bool,
    ) -> bool {
        if !Self::matches(filter, path, v) {
            return false;
        }
        let mut changed = false;
        egui::CollapsingHeader::new(RichText::new(title).family(theme::semibold()).size(13.5).color(theme::TEXT))
            .id_salt((id, path.join(".")))
            .default_open(open || !filter.is_empty())
            .show(ui, |ui| {
                changed |= self.object_body(ui, path, v, filter, id, 1);
            });
        ui.add_space(2.0);
        changed
    }

    /// One labelled parameter row inside a 2-column grid.
    fn row(&mut self, ui: &mut egui::Ui, p: &[String], c: &mut Value, id: &str) -> bool {
        let key = p.join(".");
        let (label, unit, tip) = match meta(&key) {
            Some((l, u, t)) => (l.to_string(), u, t),
            None => (p.last().cloned().unwrap_or_default().replace('_', " "), "", ""),
        };
        let def = self.defaults.pointer(&format!("/{}", p.join("/"))).cloned();
        let differs = def.as_ref().map(|d| d != c).unwrap_or(false) && !key.starts_with("sim.");
        let lr = ui.horizontal(|ui| {
            if differs {
                widgets::icon(ui, Icon::Dot, 8.0, theme::ACCENT).on_hover_text("Changed from the preset");
            } else {
                ui.add_space(8.0 + ui.spacing().item_spacing.x);
            }
            ui.label(RichText::new(&label).color(theme::TEXT_2))
        });
        if !tip.is_empty() {
            lr.inner.on_hover_text(tip);
        }
        let changed = self.leaf_unit(ui, p, c, id, unit);
        ui.end_row();
        changed
    }

    fn object_body(
        &mut self,
        ui: &mut egui::Ui,
        path: &[String],
        v: &mut Value,
        filter: &str,
        id: &str,
        depth: usize,
    ) -> bool {
        let mut changed = false;
        let Value::Object(map) = v else { return false };
        let keys: Vec<String> = map.keys().cloned().collect();
        egui::Grid::new((id, "grid", path.join("."))).num_columns(2).spacing([10.0, 5.0]).min_col_width(140.0).show(
            ui,
            |ui| {
                for k in keys.iter() {
                    let c = map.get_mut(k).unwrap();
                    if c.is_object() || c.is_array() || (c.is_null() && matches!(k.as_str(), "l2" | "l3")) {
                        continue;
                    }
                    let mut p = path.to_vec();
                    p.push(k.clone());
                    if !Self::matches(filter, &p, c) {
                        continue;
                    }
                    changed |= self.row(ui, &p, c, id);
                }
            },
        );
        // GPU: only the parameters of the selected execution model.
        let model = map.get("exec_model").and_then(|m| m.as_str()).map(str::to_string);
        let inactive = |k: &str| model.as_deref().is_some_and(|m| matches!(k, "its" | "mimd") && k != m);
        // Caches in hierarchy order.
        let mut subs: Vec<String> = keys
            .iter()
            .filter(|k| {
                let c = &map[k.as_str()];
                (c.is_object() || c.is_array() || (c.is_null() && matches!(k.as_str(), "l2" | "l3"))) && !inactive(k)
            })
            .cloned()
            .collect();
        let rank = |k: &str| ["l1i", "l1d", "l2", "l3", "dram", "fus"].iter().position(|x| *x == k).unwrap_or(9);
        subs.sort_by_key(|k| rank(k));
        for k in subs {
            let c = map.get_mut(&k).unwrap();
            let mut p = path.to_vec();
            p.push(k.clone());
            changed |= self.node(ui, &p, c, filter, id, depth + 1);
        }
        changed
    }

    fn matches(filter: &str, path: &[String], v: &Value) -> bool {
        if filter.is_empty() {
            return true;
        }
        if path.iter().any(|p| p.to_lowercase().contains(filter)) {
            return true;
        }
        match v {
            Value::Object(m) => m.iter().any(|(k, c)| {
                let mut p = path.to_vec();
                p.push(k.clone());
                Self::matches(filter, &p, c)
            }),
            Value::Array(a) => a.iter().enumerate().any(|(i, c)| {
                let mut p = path.to_vec();
                p.push(i.to_string());
                Self::matches(filter, &p, c)
            }),
            _ => false,
        }
    }

    fn node(
        &mut self,
        ui: &mut egui::Ui,
        path: &[String],
        v: &mut Value,
        filter: &str,
        id: &str,
        depth: usize,
    ) -> bool {
        if !Self::matches(filter, path, v) {
            return false;
        }
        let key = path.last().cloned().unwrap_or_default();
        let label = key.replace('_', " ");
        let mut changed = false;
        let nullable = matches!(key.as_str(), "l2" | "l3");
        match v {
            Value::Null if nullable => {
                ui.horizontal(|ui| {
                    let mut on = false;
                    if ui
                        .checkbox(
                            &mut on,
                            RichText::new(format!("{} (not present)", label.to_uppercase())).color(theme::TEXT_3),
                        )
                        .changed()
                        && on
                    {
                        let def = self
                            .defaults
                            .pointer(&format!("/{}", path.join("/")))
                            .cloned()
                            .filter(|d| !d.is_null())
                            .unwrap_or_else(|| self.defaults.pointer("/mem/l2").cloned().unwrap_or(json!({})));
                        *v = def;
                        changed = true;
                    }
                });
            }
            Value::Object(map)
                if key == "prefetcher" || map.contains_key("kind") && path.iter().any(|p| p == "prefetcher") =>
            {
                changed |= self.prefetcher(ui, path, v, id);
            }
            Value::Object(map) if path.len() == 2 && path[0] == "energy" && key == "overrides" => {
                changed |= number_map(ui, path, map, id);
            }
            Value::Object(_) => {
                let title = match key.as_str() {
                    "l1i" => "L1 instruction cache".to_string(),
                    "l1d" => "L1 data cache".to_string(),
                    "l2" => "L2 cache".to_string(),
                    "l3" => "L3 cache (shared)".to_string(),
                    "dram" => "DRAM".to_string(),
                    "l1" => "L1 cache (per CU)".to_string(),
                    "alu" | "sfu" | "ldst" => format!("{} pipeline", key.to_uppercase()),
                    _ => label.clone(),
                };
                let open = depth == 0 && matches!(key.as_str(), "ooo" | "inorder" | "bpred");
                let header = egui::CollapsingHeader::new(
                    RichText::new(title).family(theme::semibold()).size(13.0).color(theme::TEXT),
                )
                .id_salt((id, path.join(".")))
                .default_open(open || !filter.is_empty());
                let mut disable = false;
                header.show(ui, |ui| {
                    if nullable
                        && widgets::button(ui, Some(Icon::Close), "Remove level", widgets::Kind::Ghost)
                            .on_hover_text("Remove this cache level")
                            .clicked()
                    {
                        disable = true;
                    }
                    changed |= self.object_body(ui, path, v, filter, id, depth);
                });
                if disable {
                    *v = Value::Null;
                    changed = true;
                }
            }
            Value::Array(arr) if key == "set" || (!arr.is_empty() && arr.iter().all(Value::is_string)) => {
                changed |= string_list(ui, path, arr, id);
            }
            Value::Array(arr) if key == "fus" => {
                egui::CollapsingHeader::new(
                    RichText::new("Functional units").family(theme::semibold()).size(13.0).color(theme::TEXT),
                )
                .id_salt((id, path.join(".")))
                .default_open(!filter.is_empty())
                .show(ui, |ui| {
                    changed |= fu_table(ui, arr, id);
                });
            }
            Value::Array(arr) => {
                egui::CollapsingHeader::new(RichText::new(label).family(theme::semibold()).color(theme::TEXT))
                    .id_salt((id, path.join(".")))
                    .show(ui, |ui| {
                        for (i, c) in arr.iter_mut().enumerate() {
                            let mut p = path.to_vec();
                            p.push(i.to_string());
                            ui.horizontal(|ui| {
                                ui.label(format!("[{i}]"));
                                if c.is_object() || c.is_array() {
                                    changed |= self.node(ui, &p, c, filter, id, depth + 1);
                                } else {
                                    changed |= self.leaf(ui, &p, c, id);
                                }
                            });
                        }
                    });
            }
            _ => {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(label).color(theme::TEXT_DIM));
                    changed |= self.leaf(ui, path, v, id);
                });
            }
        }
        changed
    }

    fn prefetcher(&mut self, ui: &mut egui::Ui, path: &[String], v: &mut Value, id: &str) -> bool {
        let mut changed = false;
        let kind = v.get("kind").and_then(|k| k.as_str()).unwrap_or("none").to_string();
        ui.horizontal(|ui| {
            ui.label(RichText::new("Prefetcher").color(theme::TEXT_2));
            let mut sel = kind.clone();
            egui::ComboBox::from_id_salt((id, path.join("."), "pf")).selected_text(&sel).show_ui(ui, |ui| {
                for k in simpipe_core::mem::prefetch::names() {
                    ui.selectable_value(&mut sel, k.to_string(), k);
                }
            });
            if sel != kind {
                *v = prefetcher_of(&sel);
                changed = true;
            }
            if let Value::Object(m) = v {
                for (k, n) in m.iter_mut().filter(|(k, _)| k.as_str() != "kind") {
                    ui.label(k.as_str());
                    let mut p = path.to_vec();
                    p.push(k.clone());
                    changed |= self.leaf(ui, &p, n, id);
                }
            }
        });
        changed
    }

    fn leaf(&mut self, ui: &mut egui::Ui, path: &[String], v: &mut Value, id: &str) -> bool {
        self.leaf_unit(ui, path, v, id, "")
    }

    fn leaf_unit(&mut self, ui: &mut egui::Ui, path: &[String], v: &mut Value, id: &str, unit: &str) -> bool {
        let mut changed = false;
        match v {
            Value::Bool(b) => changed = ui.checkbox(b, "").changed(),
            Value::Number(n) => {
                if let Some(u) = n.as_u64() {
                    let mut x = u;
                    if ui.add(egui::DragValue::new(&mut x).speed(drag_speed(u as f64)).suffix(unit)).changed() {
                        *v = json!(x);
                        changed = true;
                    }
                } else if let Some(i) = n.as_i64() {
                    let mut x = i;
                    if ui.add(egui::DragValue::new(&mut x)).changed() {
                        *v = json!(x);
                        changed = true;
                    }
                } else {
                    let mut x = n.as_f64().unwrap_or(0.0);
                    if ui.add(egui::DragValue::new(&mut x).speed(0.01).max_decimals(3).suffix(unit)).changed() {
                        *v = json!(x);
                        changed = true;
                    }
                }
            }
            Value::String(s) => {
                if let Some(vars) = enum_variants(path) {
                    let mut sel = s.clone();
                    egui::ComboBox::from_id_salt((id, path.join("."))).selected_text(&sel).show_ui(ui, |ui| {
                        for var in vars {
                            ui.selectable_value(&mut sel, var.to_string(), *var);
                        }
                    });
                    if sel != *s {
                        *s = sel;
                        changed = true;
                    }
                } else {
                    changed = ui.add(egui::TextEdit::singleline(s).desired_width(140.0)).changed();
                }
            }
            Value::Null => {
                ui.label(RichText::new("-").color(theme::TEXT_3));
            }
            _ => {
                ui.label("…");
            }
        }
        changed
    }
}

fn drag_speed(v: f64) -> f64 {
    (v.abs() / 50.0).clamp(0.05, 1000.0)
}

/// Editable table of functional-unit pools.
fn fu_table(ui: &mut egui::Ui, arr: &mut [Value], id: &str) -> bool {
    let mut changed = false;
    for (pi, pool) in arr.iter_mut().enumerate() {
        let Some(m) = pool.as_object_mut() else { continue };
        let name = m.get("name").and_then(|n| n.as_str()).unwrap_or("pool").to_string();
        ui.horizontal(|ui| {
            ui.label(RichText::new(&name).family(theme::semibold()).color(theme::TEXT));
            ui.label(theme::hint("units"));
            if let Some(Value::Number(n)) = m.get("count") {
                let mut c = n.as_u64().unwrap_or(1);
                if ui.add(egui::DragValue::new(&mut c).range(1..=64)).changed() {
                    m.insert("count".into(), json!(c));
                    changed = true;
                }
            }
        });
        if let Some(Value::Array(ops)) = m.get_mut("ops") {
            egui::Grid::new((id, "fu", pi)).num_columns(3).spacing([8.0, 2.0]).striped(true).show(ui, |ui| {
                for op in ops.iter_mut() {
                    let Some(o) = op.as_object_mut() else { continue };
                    let class = o.get("class").and_then(|c| c.as_str()).unwrap_or("?").to_string();
                    ui.label(RichText::new(class.replace('_', " ")).color(theme::TEXT_2));
                    let mut lat = o.get("latency").and_then(|l| l.as_u64()).unwrap_or(1);
                    if ui.add(egui::DragValue::new(&mut lat).range(1..=200).suffix(" cyc")).changed() {
                        o.insert("latency".into(), json!(lat));
                        changed = true;
                    }
                    let mut pipe = o.get("pipelined").and_then(|p| p.as_bool()).unwrap_or(true);
                    if ui.checkbox(&mut pipe, "pipelined").changed() {
                        o.insert("pipelined".into(), json!(pipe));
                        changed = true;
                    }
                    ui.end_row();
                }
            });
        }
        ui.add_space(4.0);
    }
    changed
}

/// Flatten a JSON object (used for display/diffs).
pub fn flatten(v: &Value, prefix: &str, out: &mut Map<String, Value>) {
    match v {
        Value::Object(m) => {
            for (k, c) in m {
                let p = if prefix.is_empty() { k.clone() } else { format!("{prefix}.{k}") };
                flatten(c, &p, out);
            }
        }
        other => {
            out.insert(prefix.to_string(), other.clone());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use simpipe_core::config::{preset, SimConfig};

    #[test]
    fn set_path_and_roundtrip() {
        let cfg = preset("ooo-medium").unwrap();
        let mut v = serde_json::to_value(&cfg).unwrap();
        assert!(set_path(&mut v, "ooo.rob_size", json!(77)));
        assert!(set_path(&mut v, "mem.l3", Value::Null));
        assert!(set_path(&mut v, "mem.l1d.prefetcher", prefetcher_of("next_line")));
        assert!(set_path(&mut v, "ooo.fus.0.count", json!(3)));
        assert!(!set_path(&mut v, "nope.x", json!(1)));
        let back: SimConfig = serde_json::from_value(v).unwrap();
        assert_eq!(back.ooo.rob_size, 77);
        assert!(back.mem.l3.is_none());
        assert_eq!(back.ooo.fus[0].count, 3);
        assert_eq!(back.mem.l1d.prefetcher, simpipe_core::mem::Prefetcher::NextLine { degree: 1 });
    }

    #[test]
    fn enums_are_known() {
        let p = |s: &[&str]| s.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        assert!(enum_variants(&p(&["bpred", "kind"])).unwrap().contains(&"tage"));
        assert!(enum_variants(&p(&["bpred", "kind"])).unwrap().contains(&"tage_sc_l"));
        assert_eq!(enum_variants(&p(&["bpred", "indirect_kind"])).unwrap(), &["table", "ittage"]);
        assert!(enum_variants(&p(&["ooo", "mem_dep"])).unwrap().contains(&"store_sets"));
        assert!(enum_variants(&p(&["ooo", "rob_size"])).is_none());
        // Every variant offered must deserialize.
        for kind in enum_variants(&p(&["bpred", "kind"])).unwrap() {
            let mut v = serde_json::to_value(preset("ooo-small").unwrap()).unwrap();
            set_path(&mut v, "bpred.kind", json!(kind));
            serde_json::from_value::<SimConfig>(v).unwrap();
        }
        // GPU execution models and MIMD thread policies.
        for m in enum_variants(&p(&["exec_model"])).unwrap() {
            for pol in enum_variants(&p(&["mimd", "thread_policy"])).unwrap() {
                let mut v = serde_json::to_value(simpipe_core::gpu::preset("edu-small").unwrap()).unwrap();
                set_path(&mut v, "exec_model", json!(m));
                set_path(&mut v, "mimd.thread_policy", json!(pol));
                let c: simpipe_core::gpu::GpuConfig = serde_json::from_value(v).unwrap();
                c.validate().unwrap();
            }
        }
        // Every DRAM technology offered loads and validates, CPU and GPU.
        for name in enum_variants(&p(&["mem", "dram", "preset"])).unwrap() {
            let mut v = serde_json::to_value(preset("ooo-small").unwrap()).unwrap();
            set_path(&mut v, "mem.dram.preset", json!(name));
            simpipe_core::mem::dram_presets::after_set(&mut v, "mem.dram.preset").unwrap();
            let c: SimConfig = serde_json::from_value(v).unwrap();
            c.validate().unwrap();
            assert_eq!(c.mem.dram.preset, *name);
            let mut v = serde_json::to_value(simpipe_core::gpu::preset("edu-small").unwrap()).unwrap();
            set_path(&mut v, "dram.preset", json!(name));
            simpipe_core::mem::dram_presets::after_set(&mut v, "dram.preset").unwrap();
            let c: simpipe_core::gpu::GpuConfig = serde_json::from_value(v).unwrap();
            c.validate().unwrap();
        }
        for pf in simpipe_core::mem::prefetch::names() {
            let mut v = serde_json::to_value(preset("ooo-small").unwrap()).unwrap();
            set_path(&mut v, "mem.l2.prefetcher", prefetcher_of(pf));
            let c = serde_json::from_value::<SimConfig>(v).unwrap();
            assert_eq!(c.mem.l2.as_ref().unwrap().prefetcher.kind(), pf);
            c.validate().unwrap();
        }
        // Every replacement policy and inclusion policy offered is valid.
        for r in enum_variants(&p(&["mem", "l2", "replacement"])).unwrap() {
            for inc in enum_variants(&p(&["mem", "l2", "inclusion"])).unwrap() {
                let mut v = serde_json::to_value(preset("ooo-small").unwrap()).unwrap();
                set_path(&mut v, "mem.l2.replacement", json!(r));
                set_path(&mut v, "mem.l2.inclusion", json!(inc));
                serde_json::from_value::<SimConfig>(v).unwrap().validate().unwrap();
            }
        }
    }

    /// Every string leaf of every CPU and GPU preset: where the editor offers
    /// choices, the current value is one of them and every choice
    /// deserializes; where it offers none, the key takes free text (an enum
    /// key without choices would make the editor accept invalid values).
    #[test]
    fn enum_choices_match_the_engine_for_every_string_key() {
        fn leaves(v: &Value, path: &mut Vec<String>, out: &mut Vec<(Vec<String>, String)>) {
            match v {
                Value::Object(m) => {
                    for (k, x) in m {
                        path.push(k.clone());
                        leaves(x, path, out);
                        path.pop();
                    }
                }
                Value::Array(a) => {
                    for (i, x) in a.iter().enumerate() {
                        path.push(i.to_string());
                        leaves(x, path, out);
                        path.pop();
                    }
                }
                Value::String(s) => out.push((path.clone(), s.clone())),
                _ => {}
            }
        }
        type Check = fn(Value) -> bool;
        let cpu: Check = |v| serde_json::from_value::<SimConfig>(v).is_ok();
        let gpu: Check = |v| serde_json::from_value::<simpipe_core::gpu::GpuConfig>(v).is_ok();
        let mut trees: Vec<(String, Value, Check)> = vec![];
        for (name, _) in simpipe_core::config::PRESETS {
            trees.push((name.to_string(), serde_json::to_value(preset(name).unwrap()).unwrap(), cpu));
        }
        for name in simpipe_core::gpu::PRESETS {
            trees.push((
                name.to_string(),
                serde_json::to_value(simpipe_core::gpu::preset(name).unwrap()).unwrap(),
                gpu,
            ));
        }
        let mut problems = vec![];
        for (name, tree, ok) in &trees {
            let mut out = vec![];
            leaves(tree, &mut vec![], &mut out);
            for (path, value) in out {
                let dotted = path.join(".");
                let ptr = format!("/{}", path.join("/"));
                let with = |s: &str| {
                    let mut t = tree.clone();
                    *t.pointer_mut(&ptr).unwrap() = json!(s);
                    t
                };
                match enum_variants(&path) {
                    Some(vs) => {
                        if !vs.contains(&value.as_str()) {
                            problems.push(format!("{name}: {dotted} = {value:?} is not among {vs:?}"));
                        }
                        for v in vs {
                            if !ok(with(v)) {
                                problems.push(format!("{name}: {dotted} offers {v:?}, which does not deserialize"));
                            }
                        }
                    }
                    None => {
                        if !ok(with("no-such-choice")) {
                            problems.push(format!("{name}: {dotted} is an enum without choices in the editor"));
                        }
                    }
                }
            }
        }
        problems.sort();
        problems.dedup();
        assert!(problems.is_empty(), "{}", problems.join("\n"));
    }

    /// Every parameter of every CPU and GPU preset has a label and an
    /// explanation in the editor (list elements by their field name).
    #[test]
    fn every_parameter_has_a_label() {
        fn walk(v: &Value, path: &mut Vec<String>, out: &mut std::collections::BTreeSet<String>) {
            match v {
                // The prefetcher has its own picker, labelled "Prefetcher".
                Value::Object(_) if path.last().is_some_and(|k| k == "prefetcher") => {}
                // A removed cache level is a checkbox naming the level.
                Value::Null if path.last().is_some_and(|k| k == "l2" || k == "l3") => {}
                Value::Object(m) if path.last().is_none_or(|k| k != "overrides") => {
                    for (k, x) in m {
                        path.push(k.clone());
                        walk(x, path, out);
                        path.pop();
                    }
                }
                // Functional-unit rows have their own table; string lists and
                // maps are labelled as a whole.
                Value::Array(a) if a.iter().any(|x| x.is_object()) => {}
                _ => {
                    out.insert(path.join("."));
                }
            }
        }
        let mut keys = std::collections::BTreeSet::new();
        for (name, _) in simpipe_core::config::PRESETS {
            walk(&serde_json::to_value(preset(name).unwrap()).unwrap(), &mut vec![], &mut keys);
        }
        for name in simpipe_core::gpu::PRESETS {
            walk(&serde_json::to_value(simpipe_core::gpu::preset(name).unwrap()).unwrap(), &mut vec![], &mut keys);
        }
        let missing: Vec<&String> = keys.iter().filter(|k| meta(k).is_none_or(|m| m.2.is_empty())).collect();
        assert!(missing.is_empty(), "no label: {missing:?}");
        // The engine counts fetch blocks, sequential block crossings included.
        let (label, _, tip) = meta("ooo.max_taken_per_cycle").unwrap();
        assert!(label.contains("Fetch blocks") && tip.contains("fetch-block boundary"), "{label}: {tip}");
    }

    #[test]
    fn named_numbers_parse_for_the_map_editor() {
        assert_eq!(parse_named_number("l1d_read_pj = 12.5"), Some(("l1d_read_pj".into(), 12.5)));
        assert_eq!(parse_named_number("x=3"), Some(("x".into(), 3.0)));
        assert_eq!(parse_named_number("x"), None);
        assert_eq!(parse_named_number(" = 3"), None);
        assert_eq!(parse_named_number("x = big"), None);
        assert_eq!(parse_named_number("x = inf"), None);
    }
}

//! Generic configuration editor driven by the serde JSON tree of a config.
//! Works for both `SimConfig` (CPU) and `GpuConfig`.

use std::cell::Cell;

use eframe::egui::{
    self, pos2, vec2, Align, Align2, Color32, CornerRadius, FontId, Layout, Margin, Rect, Response, RichText, Sense,
    Stroke, StrokeKind,
};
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
        "ooo.macro_fusion" => ("Macro-fusion", "", "x86: a flag-setting ALU op and the next conditional branch share one rename and one commit slot."),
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
        "bpred.tage_tag_bits" => ("TAGE tag", " bits", "Mean tag width (tags widen with the history length)."),
        "bpred.tage_tag_spread" => {
            ("TAGE tag spread", " bits", "Shortest-history tags this much narrower than the mean, longest this much wider.")
        }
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
        "custom_units" | "custom.units" => (
            "Custom units",
            "",
            "Custom hardware units reached by custom instructions; defined in the architecture file.",
        ),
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
             spin (take this many backward branches of a loop whose exit depends on memory, with the values \
             that decide its exit unchanged and no thread arriving at the barrier in between): forward \
             progress for spin locks.",
        ),
        "its.drift_backedges" => (
            "Yield after drifting back-edges",
            "",
            "ITS: the bound for loops whose exit depends on memory but whose watched values keep changing \
             (a poll with a timeout counter): waiting threads are released after this many of their \
             backward branches with no thread arriving at the barrier.",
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
             can be stale until a fence or an acquire.",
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
        "host_link.latency" => ("Copy latency", " cyc", "Fixed cost of every host-device copy, in GPU cycles."),
        "host_link.bandwidth_gbs" => (
            "Link bandwidth",
            " GB/s",
            "Host-device bandwidth in each direction; at a higher GPU clock a transfer takes more cycles, the same time.",
        ),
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

/// Text typed into the "add" field of a list or map editor, kept between
/// frames.
fn pending_text(ui: &egui::Ui, salt: egui::Id) -> String {
    ui.data(|d| d.get_temp::<String>(salt)).unwrap_or_default()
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

// ------------------------------------------------------------------ layout
/// Height of a parameter row.
const ROW_H: f32 = 28.0;
/// Height of a field inside a row.
const FIELD_H: f32 = 24.0;
/// Room at the left of a row for its changed marker.
const GUTTER: f32 = 12.0;
/// Space between a numeric field and its unit.
const UNIT_GAP: f32 = 6.0;
/// Size of the unit after a numeric field.
const UNIT_SIZE: f32 = 11.5;
/// Size of a parameter's label.
const LABEL_SIZE: f32 = 13.0;

/// The columns of a row: the label from the gutter to the control edge
/// `ctrl`, numeric fields `field` wide from it with their unit after them,
/// and dropdowns and text fields from it to the right edge. Every row of the
/// pane shares the edge, so the controls line up.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Cols {
    left: f32,
    right: f32,
    ctrl: f32,
    field: f32,
}

impl Cols {
    /// The columns of rows from `left` to `right`, with units up to `unit_w` wide.
    fn new(left: f32, right: f32, unit_w: f32) -> Cols {
        let w = right - left;
        let ctrl_w = (w * 0.46).clamp(120.0, 200.0).min(w - GUTTER - 64.0).max(96.0);
        let field = (ctrl_w - unit_w - UNIT_GAP).max(48.0);
        Cols { left, right, ctrl: right - ctrl_w, field }
    }

    fn label(&self, row: Rect) -> Rect {
        Rect::from_min_max(pos2(self.left + GUTTER, row.top()), pos2(self.ctrl - 10.0, row.bottom()))
    }

    fn field(&self, row: Rect) -> Rect {
        Rect::from_center_size(pos2(self.ctrl + self.field / 2.0, row.center().y), vec2(self.field, FIELD_H))
    }

    fn wide(&self, row: Rect) -> Rect {
        Rect::from_min_max(
            pos2(self.ctrl, row.center().y - FIELD_H / 2.0),
            pos2(self.right, row.center().y + FIELD_H / 2.0),
        )
    }
}

/// Width of the widest unit shown after a numeric field.
fn unit_width(ui: &egui::Ui) -> f32 {
    ["entries", "MAC/cyc", "threads", "B/cyc"]
        .iter()
        .map(|u| widgets::text_width(ui, u, FontId::proportional(UNIT_SIZE)))
        .fold(0.0, f32::max)
}

/// A layout that puts its widgets, and the text inside them (the number of
/// a field), at the right.
fn right_aligned() -> Layout {
    Layout::right_to_left(Align::Center).with_main_align(Align::Max)
}

/// Lays `add` out inside `rect` with `layout`.
fn place<R>(ui: &mut egui::Ui, rect: Rect, layout: Layout, add: impl FnOnce(&mut egui::Ui) -> R) -> R {
    ui.scope_builder(egui::UiBuilder::new().max_rect(rect).layout(layout), add).inner
}

/// The look of the editor's fields: inset (darker than the card), with a
/// border that brightens on hover and turns to the accent while editing.
fn field_style(ui: &mut egui::Ui) {
    let s = ui.style_mut();
    s.spacing.interact_size.y = FIELD_H;
    s.spacing.button_padding.x = 6.0;
    s.drag_value_text_style = egui::TextStyle::Name("field".into());
    s.text_styles.insert(egui::TextStyle::Name("field".into()), FontId::monospace(12.0));
    let w = &mut s.visuals.widgets;
    for (v, fill, stroke) in [
        (&mut w.inactive, theme::BG, theme::BORDER),
        (&mut w.hovered, theme::mix(theme::BG, theme::HOVER, 0.5), theme::BORDER_STRONG),
        (&mut w.active, theme::BG, theme::ACCENT),
        (&mut w.open, theme::BG, theme::BORDER_STRONG),
    ] {
        v.bg_fill = fill;
        v.weak_bg_fill = fill;
        v.bg_stroke = Stroke::new(1.0, stroke);
        v.corner_radius = CornerRadius::same(5);
    }
}

// ------------------------------------------------------------- the editor
/// The context of one frame of the editor.
struct Ctx<'a> {
    id: &'a str,
    /// The search, lowercase ("" = none).
    filter: String,
    show_all: bool,
    defaults: &'a Value,
    unit_w: f32,
    /// Whether the machine has an L3 (some coherence keys apply without one).
    l3: bool,
    /// Sections to open (dotted paths), the first scrolled into view.
    open: &'a [String],
    scroll: Cell<bool>,
    /// Parameters left out because the current choices do not use them.
    hidden: Cell<usize>,
}

impl Ctx<'_> {
    fn searching(&self) -> bool {
        !self.filter.is_empty()
    }

    /// Whether to show something the current choices do not use.
    fn show_unused(&self) -> bool {
        self.show_all || self.searching()
    }
}

pub struct ConfigEditor {
    /// Defaults used when an optional (null) section is enabled.
    pub defaults: Value,
    pub filter: String,
    /// Also show the parameters the current choices do not use (they are
    /// still applied; for example the TAGE sizes with a bimodal predictor).
    pub show_all: bool,
    /// Sections to open (dotted paths such as `mem.l3`); the first is
    /// scrolled into view once. For screenshots.
    pub open: Vec<String>,
}

impl ConfigEditor {
    pub fn new(defaults: Value) -> Self {
        ConfigEditor { defaults, filter: String::new(), show_all: false, open: Vec::new() }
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

    /// The search field and the "Show all" switch, above the scrolling
    /// parameters (`ui` draws them).
    pub fn search_ui(&mut self, ui: &mut egui::Ui, id: &str) {
        let hidden: usize = ui.data(|d| d.get_temp(hidden_id(id))).unwrap_or(0);
        self.search_row(ui, id, hidden);
    }

    fn draw(&mut self, ui: &mut egui::Ui, value: &mut Value, id: &str) -> bool {
        let hidden_id = hidden_id(id);
        ui.spacing_mut().item_spacing.y = 2.0;
        let l3 = value.pointer("/mem/l3").is_some_and(|v| !v.is_null());
        let cx = Ctx {
            id,
            filter: self.filter.trim().to_lowercase(),
            show_all: self.show_all,
            defaults: &self.defaults,
            unit_w: unit_width(ui),
            l3,
            open: &self.open,
            scroll: Cell::new(!self.open.is_empty()),
            hidden: Cell::new(0),
        };
        // Room for the scroll bar, which floats over the content.
        let mut changed = false;
        egui::Frame::new().inner_margin(Margin { left: 0, right: 8, top: 0, bottom: 0 }).show(ui, |ui| {
            let Value::Object(map) = value else { return };
            if map.contains_key("model") && map.contains_key("ooo") {
                changed = cpu_cards(ui, &cx, map);
            } else {
                changed = gpu_cards(ui, &cx, map);
            }
        });
        let (scrolled, hidden) = (!cx.scroll.get(), cx.hidden.get());
        if scrolled {
            self.open.clear();
        }
        ui.data_mut(|d| d.insert_temp(hidden_id, hidden));
        changed
    }

    /// The search field, and the switch that shows every parameter.
    fn search_row(&mut self, ui: &mut egui::Ui, id: &str, hidden: usize) {
        let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 30.0), Sense::hover());
        let edit_id = egui::Id::unique(("config_search", id.to_string()));
        let focused = ui.memory(|m| m.has_focus(edit_id));
        let p = ui.painter();
        let stroke = if focused { theme::ACCENT } else { theme::BORDER };
        p.rect(rect, CornerRadius::same(7), theme::BG, Stroke::new(1.0, stroke), StrokeKind::Inside);
        widgets::paint_icon(
            p,
            Rect::from_center_size(pos2(rect.left() + 16.0, rect.center().y), vec2(14.0, 14.0)),
            Icon::Search,
            theme::TEXT_3,
        );
        let clear_w = if self.filter.is_empty() { 0.0 } else { 28.0 };
        let edit_r =
            Rect::from_min_max(pos2(rect.left() + 30.0, rect.top()), pos2(rect.right() - 6.0 - clear_w, rect.bottom()));
        let r = place(ui, edit_r, Layout::left_to_right(Align::Center), |ui| {
            ui.add(
                egui::TextEdit::singleline(&mut self.filter)
                    .id(edit_id)
                    .frame(egui::Frame::NONE)
                    .hint_text("Search parameters")
                    .align(Align2::LEFT_CENTER)
                    .min_size(vec2(0.0, edit_r.height()))
                    .desired_width(f32::INFINITY),
            )
        });
        if r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.filter.clear();
        }
        if clear_w > 0.0 {
            let cr = Rect::from_center_size(pos2(rect.right() - 18.0, rect.center().y), vec2(24.0, 24.0));
            if place(ui, cr, Layout::left_to_right(Align::Center), |ui| {
                widgets::icon_button(ui, Icon::Close, "Clear the search (Esc)")
            })
            .clicked()
            {
                self.filter.clear();
            }
        }
        ui.add_space(4.0);
        // "Show all": the parameters the current choices do not use.
        let (row, _) = ui.allocate_exact_size(vec2(ui.available_width(), 22.0), Sense::hover());
        let note = if !self.filter.trim().is_empty() {
            String::new()
        } else if self.show_all {
            "Unused parameters are dimmed".to_string()
        } else if hidden > 0 {
            format!("{hidden} not used by the current choices")
        } else {
            String::new()
        };
        let sw = Rect::from_min_size(pos2(row.right() - 30.0, row.center().y - 8.5), vec2(30.0, 17.0));
        let p = ui.painter();
        p.text(
            pos2(row.left() + 2.0, row.center().y),
            Align2::LEFT_CENTER,
            note,
            FontId::proportional(12.0),
            theme::TEXT_3,
        );
        let lw = widgets::text_width(ui, "Show all", FontId::proportional(12.0));
        let label_r = Rect::from_min_max(pos2(sw.left() - 8.0 - lw, row.top()), pos2(sw.left() - 6.0, row.bottom()));
        let lr = place(ui, label_r, Layout::right_to_left(Align::Center), |ui| {
            ui.add(
                egui::Label::new(RichText::new("Show all").size(12.0).color(theme::TEXT_2))
                    .selectable(false)
                    .sense(Sense::CLICK),
            )
        });
        let mut on = self.show_all;
        let resp =
            place(ui, sw, Layout::left_to_right(Align::Center), |ui| widgets::switch(ui, &mut on)).labelled_by(lr.id);
        let tip = "Also show the parameters the current choices do not use (they are still applied), \
                   for example the TAGE sizes with a bimodal predictor";
        resp.on_hover_text(tip);
        if lr.on_hover_text(tip).clicked() {
            on = !on;
        }
        self.show_all = on;
    }
}

/// Where the editor `id` keeps the number of parameters it left out.
fn hidden_id(id: &str) -> egui::Id {
    egui::Id::unique(("config_hidden", id.to_string()))
}

/// The cards of a CPU configuration: the core basics, then each section
/// (the inactive core model's only with "Show all").
fn cpu_cards(ui: &mut egui::Ui, cx: &Ctx, map: &mut Map<String, Value>) -> bool {
    let mut changed = false;
    let core_keys = ["model", "cores", "freq_ghz"];
    let core_changed: usize =
        core_keys.iter().filter(|k| map.get(**k).is_some_and(|v| cx.defaults.get(**k).is_some_and(|d| d != v))).count();
    let core_hit = core_keys.iter().any(|k| map.get(*k).is_some_and(|v| subtree_hit(&cx.filter, &[k.to_string()], v)));
    if !cx.searching() || core_hit {
        let (c, _) = card(ui, cx, "core", "Core", core_changed, true, |ui| {
            let mut changed = false;
            for k in core_keys {
                if let Some(v) = map.get_mut(k) {
                    let p = vec![k.to_string()];
                    if subtree_hit(&cx.filter, &p, v) {
                        changed |= param(ui, cx, &p, v, None);
                    }
                }
            }
            changed
        });
        changed |= c;
    }
    let model = map.get("model").and_then(|m| m.as_str()).unwrap_or("ooo").to_string();
    for (k, title) in CPU_ORDER.iter().filter(|(k, _)| !k.is_empty()) {
        let why = match (*k, model.as_str()) {
            ("ooo", m) if m != "ooo" => Some("Used by the out-of-order core model."),
            ("inorder", m) if m != "inorder" => Some("Used by the in-order core model."),
            _ => None,
        };
        let Some(v) = map.get_mut(*k) else { continue };
        let path = vec![k.to_string()];
        if why.is_some() && !cx.show_all {
            cx.hidden.set(cx.hidden.get() + leaf_count(v));
            continue;
        }
        changed |= section_card(ui, cx, &path, v, title, *k != "sim" && *k != "energy", why);
    }
    if let Some(units) = map.get("custom").and_then(|c| c.get("units")).and_then(|u| u.as_array()) {
        if !units.is_empty() && (!cx.searching() || "custom units".contains(&cx.filter)) {
            custom_units_card(ui, cx, units);
        }
    }
    changed
}

/// The groups of a GPU configuration's top-level keys, as cards.
const GPU_GROUPS: [(&str, &str, &[&str]); 8] = [
    ("device", "Device", &["name", "num_sms", "clock_ghz", "exec_model", "its", "mimd", "memory_model"]),
    (
        "cu",
        "Compute unit",
        &[
            "warp_size",
            "max_warps_per_sm",
            "max_blocks_per_sm",
            "regs_per_sm",
            "reg_alloc_granularity",
            "max_regs_per_thread",
            "schedulers_per_sm",
            "issue_width",
            "scheduler",
            "two_level_active",
        ],
    ),
    ("pipes", "Pipelines", &["alu", "sfu", "ldst", "matrix", "int_div_latency", "shfl_latency"]),
    (
        "local",
        "Local Memory and barriers",
        &["shared_mem_per_sm", "shared_latency", "shared_banks", "shared_bank_bytes", "barrier"],
    ),
    (
        "memory",
        "Memory hierarchy",
        &["sector_bytes", "atomic_serialize_cycles", "atomic_unit", "l1", "l2", "l2_slices", "xbar", "dram"],
    ),
    (
        "launch",
        "Host and launch",
        &["host_link", "kernel_launch_latency", "block_launch_latency", "cta_dispatch_per_cycle"],
    ),
    ("energy", "Energy model", &["energy"]),
    ("sim", "Simulation control", &["max_cycles", "timeline_interval", "host_threads", "warm_caches"]),
];

/// The cards of a GPU configuration: its top-level keys in groups, with any
/// key no group names in a last card.
fn gpu_cards(ui: &mut egui::Ui, cx: &Ctx, map: &mut Map<String, Value>) -> bool {
    let mut changed = false;
    let known: Vec<&str> = GPU_GROUPS.iter().flat_map(|g| g.2.iter().copied()).chain(["custom_units"]).collect();
    let rest: Vec<String> = map.keys().filter(|k| !known.contains(&k.as_str())).cloned().collect();
    let groups = GPU_GROUPS
        .iter()
        .map(|(salt, title, keys)| (*salt, *title, keys.iter().map(|k| k.to_string()).collect::<Vec<_>>()))
        .chain((!rest.is_empty()).then_some(("other", "Other", rest)));
    for (salt, title, keys) in groups {
        // Only the keys this configuration has.
        let keys: Vec<String> = keys.into_iter().filter(|k| map.contains_key(k)).collect();
        if keys.is_empty() {
            continue;
        }
        if cx.searching() && !keys.iter().any(|k| subtree_hit(&cx.filter, std::slice::from_ref(k), &map[k])) {
            continue;
        }
        let n: usize = keys.iter().map(|k| changed_count(&map[k], cx.defaults.get(k))).sum();
        let open = salt != "sim" && salt != "energy" && salt != "other";
        let (c, _) = card(ui, cx, salt, title, n, open, |ui| match keys.as_slice() {
            // A single object (the energy model) is the card itself.
            [k] if map[k].is_object() => {
                let path = vec![k.clone()];
                let Some(Value::Object(inner)) = map.get_mut(k) else { return false };
                let keys = ordered_keys(&path, inner);
                group_body(ui, cx, &path, inner, &keys, None)
            }
            _ => group_body(ui, cx, &[], map, &keys, None),
        });
        changed |= c;
    }
    if let Some(units) = map.get("custom_units").and_then(|u| u.as_array()) {
        if !units.is_empty() && (!cx.searching() || "custom units".contains(&cx.filter)) {
            custom_units_card(ui, cx, units);
        }
    }
    changed
}

/// A top-level section (an object) as a card.
fn section_card(
    ui: &mut egui::Ui,
    cx: &Ctx,
    path: &[String],
    v: &mut Value,
    title: &str,
    open: bool,
    why: Option<&'static str>,
) -> bool {
    if !subtree_hit(&cx.filter, path, v) {
        return false;
    }
    // The run controls (`sim.`) do not count as changes of the machine.
    let n = if path[0] == "sim" { 0 } else { changed_count(v, cx.defaults.pointer(&pointer(path))) };
    let key = path.join(".");
    let (changed, hdr) = card(ui, cx, &key, title, n, open, |ui| {
        if let Some(w) = why {
            unused_note(ui, w);
        }
        let Value::Object(map) = v else { return false };
        let keys: Vec<String> = ordered_keys(path, map);
        group_body(ui, cx, path, map, &keys, why)
    });
    if let Some(def) = cx.defaults.pointer(&pointer(path)).filter(|_| n > 0) {
        let mut reverted = false;
        hdr.context_menu(|ui| {
            if ui.button("Revert this section to the preset").clicked() {
                *v = def.clone();
                reverted = true;
                ui.close();
            }
        });
        if reverted {
            return true;
        }
    }
    changed
}

/// A hint under a header: what the parameters below are used by.
fn unused_note(ui: &mut egui::Ui, why: &str) {
    ui.add_space(2.0);
    ui.horizontal(|ui| {
        ui.add_space(GUTTER);
        widgets::icon(ui, Icon::Info, 12.0, theme::TEXT_3);
        ui.label(RichText::new(why).size(12.0).color(theme::TEXT_3));
    });
    ui.add_space(2.0);
}

/// The body of a card or subsection: the scalar `keys` of `map` (under
/// `path`) as rows, then its objects and lists as subsections, the ones the
/// current choices do not use left out (or dimmed with "Show all").
fn group_body(
    ui: &mut egui::Ui,
    cx: &Ctx,
    path: &[String],
    map: &mut Map<String, Value>,
    keys: &[String],
    inherited: Option<&'static str>,
) -> bool {
    let mut changed = false;
    // What the choices leave unused, decided before anything is edited.
    let why: Vec<Option<&'static str>> =
        keys.iter().map(|k| inherited.or_else(|| unused(path, k, map, cx.l3))).collect();
    let is_sub = |k: &str, v: &Value| v.is_object() || v.is_array() || (v.is_null() && matches!(k, "l2" | "l3"));
    for pass in [false, true] {
        for (k, w) in keys.iter().zip(&why) {
            let Some(v) = map.get_mut(k) else { continue };
            if is_sub(k, v) != pass {
                continue;
            }
            let mut p = path.to_vec();
            p.push(k.clone());
            if !subtree_hit(&cx.filter, &p, v) {
                continue;
            }
            if w.is_some() && !cx.show_unused() {
                cx.hidden.set(cx.hidden.get() + leaf_count(v));
                continue;
            }
            changed |= if pass { node(ui, cx, &p, v, *w) } else { param(ui, cx, &p, v, *w) };
        }
    }
    changed
}

/// The keys of `map` (under `path`) in the order the configuration declares
/// them, then any others alphabetically.
fn ordered_keys(path: &[String], map: &Map<String, Value>) -> Vec<String> {
    let prefix = path.join(".");
    let mut keys: Vec<(usize, String)> = map
        .keys()
        .map(|k| {
            let full = if prefix.is_empty() { k.clone() } else { format!("{prefix}.{k}") };
            (decl_rank(&full), k.clone())
        })
        .collect();
    keys.sort();
    keys.into_iter().map(|(_, k)| k).collect()
}

/// Position of a dotted key in the declaration order of the configuration
/// structures (the order `simpipe config` prints), or `usize::MAX`.
fn decl_rank(key: &str) -> usize {
    static RANKS: std::sync::OnceLock<std::collections::HashMap<String, usize>> = std::sync::OnceLock::new();
    let ranks = RANKS.get_or_init(|| {
        let mut out = std::collections::HashMap::new();
        if let Some(c) = simpipe_core::config::preset("ooo-medium").and_then(|c| serde_json::to_string(&c).ok()) {
            record_key_order(&c, &mut out);
        }
        if let Some(g) = simpipe_core::gpu::preset("edu-small").and_then(|c| serde_json::to_string(&c).ok()) {
            record_key_order(&g, &mut out);
        }
        out
    });
    ranks.get(key).copied().unwrap_or(usize::MAX)
}

/// Record the dotted path of every object key of the JSON text `json`, in
/// the order of the text (objects inside lists are left out).
fn record_key_order(json: &str, out: &mut std::collections::HashMap<String, usize>) {
    // Each open container: whether it is an object, and its dotted path.
    let mut stack: Vec<(bool, Option<String>)> = Vec::new();
    let mut pending: Option<String> = None;
    let mut expect_key = false;
    let mut chars = json.chars();
    while let Some(c) = chars.next() {
        match c {
            '{' | '[' => {
                let path = match stack.last() {
                    None => Some(String::new()),
                    Some((true, Some(_))) => pending.take(),
                    _ => None,
                };
                stack.push((c == '{', path));
                expect_key = c == '{';
            }
            '}' | ']' => {
                stack.pop();
                pending = None;
                expect_key = false;
            }
            ',' => expect_key = stack.last().is_some_and(|s| s.0),
            '"' => {
                let mut s = String::new();
                while let Some(c) = chars.next() {
                    match c {
                        '\\' => {
                            if let Some(e) = chars.next() {
                                s.push(e);
                            }
                        }
                        '"' => break,
                        c => s.push(c),
                    }
                }
                if expect_key {
                    if let Some((true, Some(parent))) = stack.last() {
                        let full = if parent.is_empty() { s } else { format!("{parent}.{s}") };
                        let n = out.len();
                        out.entry(full.clone()).or_insert(n);
                        pending = Some(full);
                    }
                    expect_key = false;
                }
            }
            _ => {}
        }
    }
}

/// JSON pointer of a path.
fn pointer(path: &[String]) -> String {
    format!("/{}", path.join("/"))
}

/// Leaves (parameters) of a value; a list counts as one.
fn leaf_count(v: &Value) -> usize {
    match v {
        Value::Object(m) => m.values().map(leaf_count).sum(),
        _ => 1,
    }
}

/// Parameters of `v` that differ from `def` (lists compare as a whole, as
/// the "changed" count of the panel does; the `sim.` run controls aside).
fn changed_count(v: &Value, def: Option<&Value>) -> usize {
    match (v, def) {
        (Value::Object(m), Some(Value::Object(d))) => m.iter().map(|(k, x)| changed_count(x, d.get(k))).sum(),
        (Value::Object(m), _) => m.values().map(|x| changed_count(x, None)).sum(),
        (x, Some(d)) => usize::from(x != d),
        (_, None) => 1,
    }
}

/// The panel's "changed" count: parameters of the configuration `v` that
/// differ from `def` (or that `def` lacks), the `sim.` run controls aside.
/// The same count as comparing the two trees flattened, without building
/// them (it runs every frame).
pub fn changed_params(v: &Value, def: &Value) -> usize {
    match v {
        Value::Object(m) => {
            m.iter().filter(|(k, _)| k.as_str() != "sim").map(|(k, x)| changed_count(x, def.get(k))).sum()
        }
        other => changed_count(other, Some(def)),
    }
}

/// Human label, unit and explanation of the parameter at `path`.
fn describe(path: &[String], key: &str) -> (String, &'static str, &'static str) {
    let prefetch = path.len() >= 2 && path[path.len() - 2] == "prefetcher";
    let m = if prefetch { prefetch_meta(path.last().map_or("", |s| s.as_str())) } else { meta(key) };
    match m {
        Some((l, u, t)) => (l.to_string(), u.trim(), t),
        None => (path.last().cloned().unwrap_or_default().replace('_', " "), "", ""),
    }
}

/// Labels of the parameters of the prefetchers.
fn prefetch_meta(leaf: &str) -> Option<(&'static str, &'static str, &'static str)> {
    Some(match leaf {
        "degree" => ("Degree", " lines", "Lines prefetched per trigger."),
        "table" => ("Table entries", "", "Entries of the PC-indexed stride table."),
        "distance" => ("Distance", " lines", "How far ahead of the demand stream the prefetches run."),
        "streams" => ("Streams", "", "Streams tracked at once."),
        _ => return None,
    })
}

/// Whether the search `filter` (lowercase, "" = none) finds the parameter at
/// `path` or anything below it: by key or by label.
fn subtree_hit(filter: &str, path: &[String], v: &Value) -> bool {
    if filter.is_empty() || path.iter().any(|p| p.to_lowercase().contains(filter)) {
        return true;
    }
    let key = path.join(".");
    if describe(path, &key).0.to_lowercase().contains(filter) {
        return true;
    }
    if let Some(t) = path.last().map(|k| group_title(k).to_lowercase()) {
        if t.contains(filter) {
            return true;
        }
    }
    match v {
        Value::Object(m) => m.iter().any(|(k, c)| {
            let mut p = path.to_vec();
            p.push(k.clone());
            subtree_hit(filter, &p, c)
        }),
        Value::Array(a) => a.iter().enumerate().any(|(i, c)| {
            let mut p = path.to_vec();
            p.push(i.to_string());
            subtree_hit(filter, &p, c)
        }),
        // A functional-unit table is found by its pools' names and its
        // operations' classes too.
        Value::String(s)
            if path.iter().any(|k| k == "fus") && matches!(key.rsplit('.').next(), Some("name" | "class")) =>
        {
            let s = s.to_lowercase();
            s.contains(filter) || s.replace('_', " ").contains(filter)
        }
        _ => false,
    }
}

/// The parameter at `parent.key` is not used by the current choices: why
/// (what uses it), or None. `siblings` is the object holding it; `l3` says
/// whether the machine has an L3. The values stay as they are and are still
/// applied; they are only left out of the panel.
fn unused(parent: &[String], key: &str, siblings: &Map<String, Value>, l3: bool) -> Option<&'static str> {
    let s = |k: &str| siblings.get(k).and_then(|v| v.as_str()).unwrap_or("");
    let n = |k: &str| siblings.get(k).and_then(|v| v.as_f64()).unwrap_or(0.0);
    let owner = parent.last().map_or("", |p| p.as_str());
    match owner {
        "bpred" => {
            let kind = s("kind");
            let known = DirKindUse::of(kind)?;
            match key {
                "table_bits" if !known.table => {
                    Some("Used by the bimodal, gshare, tournament, TAGE and TAGE-SC-L predictors.")
                }
                "history_bits" if !known.history => Some("Used by the gshare and tournament predictors."),
                "tage_tables" | "tage_table_bits" | "tage_tag_bits" | "tage_tag_spread" | "tage_max_history"
                    if !known.tage =>
                {
                    Some("Used by the TAGE and TAGE-SC-L predictors.")
                }
                "loop_bits" | "sc_tables" | "sc_table_bits" if !known.sc_l => Some("Used by the TAGE-SC-L predictor."),
                "perceptron_tables" | "perceptron_table_bits" | "perceptron_history" if !known.perceptron => {
                    Some("Used by the perceptron predictor.")
                }
                "indirect_bits" if s("indirect_kind") == "ittage" => Some("Used by the table indirect predictor."),
                "ittage_tables" | "ittage_table_bits" | "ittage_tag_bits" | "ittage_max_history"
                    if s("indirect_kind") == "table" =>
                {
                    Some("Used by the ITTAGE indirect predictor.")
                }
                _ => None,
            }
        }
        "ooo" if key == "smt" && n("threads") <= 1.0 => Some("Used with more than one SMT thread."),
        "inorder" => match key {
            "thread_policy" if n("threads") <= 1.0 => Some("Used with more than one hardware thread."),
            "switch_quantum" | "switch_penalty" if n("threads") <= 1.0 || s("thread_policy") != "coarse" => {
                Some("Used by the coarse thread policy with more than one hardware thread.")
            }
            _ => None,
        },
        "sim"
            if matches!(key, "thread_quantum" | "thread_placement" | "os")
                && siblings.get("multithreaded") == Some(&Value::Bool(false)) =>
        {
            Some("Used by multithreaded runs.")
        }
        "noc" => match key {
            "hop_latency" | "link_bytes" | "mc_placement" if s("topology") == "none" => {
                Some("Used with an interconnect (crossbar, ring or mesh).")
            }
            "mesh_columns" if s("topology") != "mesh" => Some("Used by the mesh interconnect."),
            _ => None,
        },
        "coherence" => match key {
            "protocol" => None,
            _ if s("protocol") == "none" => Some("Used with a coherence protocol."),
            "dir_latency" if l3 => Some("Used when there is no L3."),
            "directory_assoc" if n("directory_entries") == 0.0 => {
                Some("Used by a bounded directory (Directory entries above 0).")
            }
            _ => None,
        },
        "dram" => match key {
            "page_timeout" if s("page_policy") != "timeout" => Some("Used by the timeout page policy."),
            "frfcfs_cap" if s("scheduler") != "fr_fcfs" => Some("Used by the FR-FCFS scheduler."),
            "t_rrd_l" | "t_ccd_l" | "t_wtr_l" if n("bank_groups") <= 1.0 => Some("Used with more than one bank group."),
            "t_rfc" if n("t_refi") == 0.0 => Some("Used with refresh (tREFI above 0)."),
            _ => None,
        },
        "matrix" if key != "units" && n("units") == 0.0 => Some("Used when the CUs have matrix units."),
        _ if key == "prefetch_throttle" => {
            let kind = siblings.get("prefetcher").and_then(|p| p.get("kind")).and_then(|k| k.as_str());
            (kind == Some("none")).then_some("Used with a prefetcher.")
        }
        // GPU, top level.
        "" => match key {
            "two_level_active" if siblings.contains_key("scheduler") && s("scheduler") != "two_level" => {
                Some("Used by the two-level SG scheduler.")
            }
            "its" if siblings.contains_key("exec_model") && s("exec_model") != "its" => {
                Some("Used by the ITS execution model.")
            }
            "mimd" if siblings.contains_key("exec_model") && s("exec_model") != "mimd" => {
                Some("Used by the MIMD execution model.")
            }
            _ => None,
        },
        _ => None,
    }
}

/// Which tables a direction predictor uses (None for a kind this table does
/// not know: then everything shows).
struct DirKindUse {
    table: bool,
    history: bool,
    tage: bool,
    sc_l: bool,
    perceptron: bool,
}

impl DirKindUse {
    fn of(kind: &str) -> Option<DirKindUse> {
        let u = |table, history, tage, sc_l, perceptron| Some(DirKindUse { table, history, tage, sc_l, perceptron });
        match kind {
            "static_not_taken" | "static_btfn" | "perfect" => u(false, false, false, false, false),
            "bimodal" => u(true, false, false, false, false),
            "gshare" | "tournament" => u(true, true, false, false, false),
            "tage" => u(true, false, true, false, false),
            "tage_sc_l" => u(true, false, true, true, false),
            "perceptron" => u(false, false, false, false, true),
            _ => None,
        }
    }
}

/// The parameters of `root` under `section` that the panel shows by default
/// (without "Show all"): for tests and documentation.
#[cfg(test)]
fn visible_keys(root: &Value, section: &str) -> Vec<String> {
    let l3 = root.pointer("/mem/l3").is_some_and(|v| !v.is_null());
    let path: Vec<String> = section.split('.').map(str::to_string).collect();
    let Some(Value::Object(map)) = root.pointer(&pointer(&path)) else { return vec![] };
    let mut out = vec![];
    for k in ordered_keys(&path, map) {
        if unused(&path, &k, map, l3).is_none() {
            out.push(k);
        }
    }
    out
}

/// Title of a subsection.
fn group_title(key: &str) -> String {
    match key {
        "l1i" => "L1 instruction cache".into(),
        "l1d" => "L1 data cache".into(),
        "l2" => "L2 cache".into(),
        "l3" => "L3 cache (shared)".into(),
        "dram" => "DRAM".into(),
        "l1" => "L1 cache (per CU)".into(),
        "fus" => "Functional units".into(),
        "smt" => "Multithreading (SMT)".into(),
        "coherence" => "Coherence".into(),
        "noc" => "Interconnect".into(),
        "sampling" => "Sampling".into(),
        "os" => "Operating system costs".into(),
        "alu" | "sfu" => format!("{} pipeline", key.to_uppercase()),
        "ldst" => "LD/ST pipeline".into(),
        "matrix" => "Matrix units".into(),
        "its" => "Independent thread scheduling".into(),
        "mimd" => "MIMD cores".into(),
        "xbar" => "Crossbar".into(),
        "host_link" => "Host link".into(),
        "barrier" => "Barriers".into(),
        "overrides" => "Energy overrides".into(),
        "set" => "GPU overrides".into(),
        "energy" => "Energy model".into(),
        k => {
            let t = k.replace('_', " ");
            let mut c = t.chars();
            c.next().map(|f| f.to_uppercase().collect::<String>() + c.as_str()).unwrap_or_default()
        }
    }
}

// ----------------------------------------------------------------- chrome
/// A card: a header that opens and closes it (with the number of changed
/// values), and its body. Returns whether the body changed anything, and
/// the header (for a context menu).
fn card(
    ui: &mut egui::Ui,
    cx: &Ctx,
    key: &str,
    title: &str,
    changed: usize,
    default_open: bool,
    body: impl FnOnce(&mut egui::Ui) -> bool,
) -> (bool, Response) {
    let id = egui::Id::unique(("config_card", cx.id.to_string(), key.to_string()));
    let mut state = egui::collapsing_header::CollapsingState::load_with_default_open(ui.ctx(), id, default_open);
    let wanted = cx.open.iter().any(|o| o == key);
    if wanted {
        state.set_open(true);
    }
    let mut out = false;
    let frame = egui::Frame::new()
        .fill(theme::CARD)
        .stroke(Stroke::new(1.0, theme::BORDER))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin { left: 6, right: 8, top: 3, bottom: 3 });
    let hdr = frame
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            let open = cx.searching() || state.is_open();
            let (hdr, _) = header(ui, title, open, changed, true, None);
            if wanted && cx.scroll.replace(false) {
                hdr.scroll_to_me(Some(Align::TOP));
            }
            if hdr.clicked() && !cx.searching() {
                state.toggle(ui);
            }
            let add = |ui: &mut egui::Ui| {
                // Set once for the card: every field inherits it.
                field_style(ui);
                let r = ui.available_rect_before_wrap();
                ui.painter().hline(r.left() + 6.0..=r.right(), r.top(), Stroke::new(1.0, theme::BORDER));
                ui.add_space(3.0);
                out = body(ui);
                ui.add_space(3.0);
            };
            if cx.searching() {
                add(ui);
            } else {
                state.show_body_unindented(ui, add);
            }
            hdr
        })
        .inner;
    ui.add_space(8.0);
    (out, hdr)
}

/// A header row: a chevron, the title, the number of changed values and,
/// for an optional level, a switch that adds or removes it (`present`).
/// Cards have a larger title; subsections a caption. Returns the header and
/// whether the switch was toggled.
fn header(
    ui: &mut egui::Ui,
    title: &str,
    open: bool,
    changed: usize,
    card: bool,
    present: Option<bool>,
) -> (Response, bool) {
    let h = if card { 32.0 } else { 28.0 };
    let openable = present != Some(false);
    let sense = if openable { Sense::click() } else { Sense::hover() };
    let (rect, resp) = ui.allocate_exact_size(vec2(ui.available_width(), h), sense);
    let title_s = title.to_string();
    resp.widget_info(|| egui::WidgetInfo::selected(egui::Role::DisclosureTriangle, openable, open, &title_s));
    let hovered = resp.hovered() && openable;
    let p = ui.painter().clone();
    if hovered {
        let bg =
            if card { theme::mix(theme::CARD, theme::HOVER, 0.5) } else { theme::mix(theme::CARD, theme::HOVER, 0.4) };
        p.rect_filled(rect, CornerRadius::same(5), bg);
    }
    if resp.has_focus() {
        p.rect_stroke(rect, CornerRadius::same(5), Stroke::new(2.0, theme::ACCENT), StrokeKind::Inside);
    }
    // Chevron: right when closed, down when open.
    let c = pos2(rect.left() + 9.0, rect.center().y);
    if openable {
        let col = if hovered { theme::TEXT_2 } else { theme::TEXT_3 };
        let t = ui.ctx().animate_bool_responsive(resp.id.with("chev"), open);
        let a = egui::emath::Rot2::from_angle(t * std::f32::consts::FRAC_PI_2);
        let s = 3.5;
        let pts = [vec2(-s * 0.5, -s), vec2(s * 0.5, 0.0), vec2(-s * 0.5, s)].map(|v| c + a * v);
        p.line(pts.to_vec(), Stroke::new(1.6, col));
    }
    let x0 = rect.left() + 20.0;
    // Right side first: the switch, then the changed count.
    let mut right = rect.right() - 2.0;
    let mut toggled = false;
    if let Some(on) = present {
        let sw = Rect::from_min_size(pos2(right - 30.0, rect.center().y - 8.5), vec2(30.0, 17.0));
        let mut v = on;
        let r = place(ui, sw, Layout::left_to_right(Align::Center), |ui| widgets::switch(ui, &mut v));
        let tip = if on { format!("Remove the {title}") } else { format!("Add the {title}") };
        r.on_hover_text(tip);
        toggled = v != on;
        right = sw.left() - 10.0;
    }
    // An absent level says so (in amber when the preset has it).
    let absent = present == Some(false);
    if changed > 0 && !absent {
        let text = format!("{changed} changed");
        let g = p.layout_no_wrap(text, FontId::new(10.5, theme::semibold()), theme::WARN);
        let br = Rect::from_min_max(
            pos2(right - g.size().x - 12.0, rect.center().y - 9.0),
            pos2(right, rect.center().y + 9.0),
        );
        p.rect(
            br,
            CornerRadius::same(9),
            theme::mix(theme::CARD, theme::WARN, 0.14),
            Stroke::new(1.0, theme::mix(theme::CARD, theme::WARN, 0.4)),
            StrokeKind::Inside,
        );
        p.galley(pos2(br.left() + 6.0, br.center().y - g.size().y / 2.0), g, theme::WARN);
        right = br.left() - 8.0;
    }
    let room = (right - x0).max(30.0);
    let galley = if card {
        egui::WidgetText::from(RichText::new(title).family(theme::semibold()).size(13.5).color(theme::TEXT))
            .into_galley(ui, Some(egui::TextWrapMode::Truncate), room, egui::TextStyle::Body)
    } else {
        let col = if openable { theme::TEXT_2 } else { theme::TEXT_3 };
        egui::WidgetText::from(
            RichText::new(title.to_uppercase())
                .family(theme::semibold())
                .size(10.5)
                .extra_letter_spacing(0.7)
                .color(col),
        )
        .into_galley(ui, Some(egui::TextWrapMode::Truncate), room, egui::TextStyle::Body)
    };
    let tw = galley.size().x;
    let col = galley.job.sections.first().map_or(theme::TEXT, |s| s.format.color);
    p.galley(pos2(x0, rect.center().y - galley.size().y / 2.0), galley, col);
    if absent {
        let (text, c) = if changed > 0 { ("removed", theme::WARN) } else { ("not present", theme::TEXT_3) };
        p.text(pos2(x0 + tw + 8.0, rect.center().y), Align2::LEFT_CENTER, text, FontId::proportional(12.0), c);
    } else if !card && changed == 0 {
        // A hairline after a subsection's title.
        let x = x0 + tw + 10.0;
        if x < right - 10.0 {
            p.hline(x..=right, rect.center().y, Stroke::new(1.0, theme::mix(theme::CARD, theme::BORDER, 0.8)));
        }
    }
    let resp = if openable { resp.on_hover_cursor(egui::CursorIcon::PointingHand) } else { resp };
    (resp, toggled)
}

/// A subsection of a card: a caption header that opens and closes it, and
/// its body. `present` makes it an optional level with a switch: returns
/// Some(new state) when it was toggled.
#[allow(clippy::too_many_arguments)]
fn subsection(
    ui: &mut egui::Ui,
    cx: &Ctx,
    key: &str,
    title: &str,
    changed: usize,
    default_open: bool,
    present: Option<bool>,
    body: impl FnOnce(&mut egui::Ui) -> bool,
) -> (bool, Option<bool>, Response) {
    let id = egui::Id::unique(("config_sub", cx.id.to_string(), key.to_string()));
    let mut state = egui::collapsing_header::CollapsingState::load_with_default_open(ui.ctx(), id, default_open);
    let wanted = cx.open.iter().any(|o| o == key);
    if wanted {
        state.set_open(true);
    }
    ui.add_space(2.0);
    let open = (cx.searching() || state.is_open()) && present != Some(false);
    let (hdr, toggled) = header(ui, title, open, changed, false, present);
    if wanted && cx.scroll.replace(false) {
        hdr.scroll_to_me(Some(Align::TOP));
    }
    if hdr.clicked() && !cx.searching() {
        state.toggle(ui);
    }
    let mut out = false;
    if present != Some(false) {
        if cx.searching() {
            out = body(ui);
        } else {
            state.show_body_unindented(ui, |ui| out = body(ui));
        }
    } else {
        state.store(ui.ctx());
    }
    let presence = present.filter(|_| toggled).map(|on| !on);
    (out, presence, hdr)
}

/// A label with the part matching the search highlighted.
fn highlighted(label: &str, filter: &str, color: Color32) -> egui::text::LayoutJob {
    highlighted_in(label, filter, color, FontId::proportional(LABEL_SIZE))
}

/// [`highlighted`] in another font.
fn highlighted_in(label: &str, filter: &str, color: Color32, font: FontId) -> egui::text::LayoutJob {
    let mut job = egui::text::LayoutJob::default();
    let plain = egui::TextFormat { font_id: font.clone(), color, ..Default::default() };
    let at = (!filter.is_empty()).then(|| label.to_lowercase().find(filter)).flatten();
    match at {
        // Lowercasing keeps byte offsets for the ASCII labels; check anyway.
        Some(i) if label.is_char_boundary(i) && label.is_char_boundary(i + filter.len()) => {
            job.append(&label[..i], 0.0, plain.clone());
            let hl = egui::TextFormat {
                font_id: font,
                color: theme::TEXT,
                background: theme::mix(theme::CARD, theme::ACCENT, 0.35),
                ..Default::default()
            };
            job.append(&label[i..i + filter.len()], 0.0, hl);
            job.append(&label[i + filter.len()..], 0.0, plain);
        }
        _ => job.append(label, 0.0, plain),
    }
    job
}

/// A short form of a value, for tooltips and menus.
fn short_value(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => "none".into(),
        Value::Number(n) => match n.as_u64() {
            Some(u) => widgets::fmt_sep(u),
            None => n.to_string(),
        },
        other => {
            let s = other.to_string();
            if s.chars().count() > 40 {
                format!("{}…", s.chars().take(40).collect::<String>())
            } else {
                s
            }
        }
    }
}

/// The tooltip of a parameter: its label, what it does, its key and, when
/// changed, the preset's value.
fn param_tip(ui: &mut egui::Ui, label: &str, tip: &str, key: &str, def: Option<&Value>, why: Option<&str>) {
    ui.set_max_width(300.0);
    ui.label(RichText::new(label).family(theme::semibold()).color(theme::TEXT));
    if !tip.is_empty() {
        ui.label(RichText::new(tip).color(theme::TEXT_2));
    }
    if let Some(w) = why {
        ui.label(RichText::new(w).color(theme::WARN));
    }
    ui.add_space(2.0);
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new(key).monospace().size(11.5).color(theme::TEXT_3));
        if let Some(d) = def {
            ui.label(RichText::new(format!("preset {}", short_value(d))).size(11.5).color(theme::TEXT_3));
        }
    });
}

// ------------------------------------------------------------------- rows
/// One parameter as a row: the label (with its changed marker) on the left,
/// its control at the control edge. `why`: the current choices do not use
/// it (shown dimmed). Returns true if it changed.
fn param(ui: &mut egui::Ui, cx: &Ctx, p: &[String], v: &mut Value, why: Option<&'static str>) -> bool {
    let (row, _) = ui.allocate_exact_size(vec2(ui.available_width(), ROW_H), Sense::hover());
    // A row scrolled out of view keeps its place without being laid out
    // (the panel has a hundred rows or more), unless a widget has keyboard
    // focus: then every row is laid out, so Tab moves through all of them.
    if !ui.is_rect_visible(row) && ui.memory(|m| m.focused().is_none()) {
        return false;
    }
    let key = p.join(".");
    let (label, unit, tip) = describe(p, &key);
    let def = cx.defaults.pointer(&pointer(p));
    let differs = def.is_some_and(|d| d != v) && !key.starts_with("sim.");
    let cols = Cols::new(row.left(), row.right(), cx.unit_w);
    if differs {
        ui.painter().circle_filled(pos2(row.left() + 5.0, row.center().y), 3.0, theme::WARN);
    }
    let color = if why.is_some() {
        theme::TEXT_DIM
    } else if differs {
        theme::TEXT
    } else {
        theme::TEXT_2
    };
    let lr = place(ui, cols.label(row), Layout::left_to_right(Align::Center), |ui| {
        ui.add(
            egui::Label::new(highlighted(&label, &cx.filter, color)).truncate().selectable(false).sense(Sense::CLICK),
        )
    });
    let mut changed = control(ui, cx, &cols, row, p, v, unit, &lr, why.is_some());
    let lr = lr.on_hover_ui(|ui| param_tip(ui, &label, tip, &key, def.filter(|_| differs), why));
    if let Some(d) = def.filter(|_| differs) {
        lr.context_menu(|ui| {
            if ui.button(format!("Revert to the preset ({})", short_value(d))).clicked() {
                *v = d.clone();
                changed = true;
                ui.close();
            }
        });
    }
    changed
}

/// The control of a parameter row.
#[allow(clippy::too_many_arguments)]
fn control(
    ui: &mut egui::Ui,
    cx: &Ctx,
    cols: &Cols,
    row: Rect,
    p: &[String],
    v: &mut Value,
    unit: &str,
    label: &Response,
    dim: bool,
) -> bool {
    let mut changed = false;
    let salt = (cx.id.to_string(), p.join("."));
    // A value the current choices do not use reads dimmed, like its label.
    fn put<R>(ui: &mut egui::Ui, rect: Rect, layout: Layout, dim: bool, add: impl FnOnce(&mut egui::Ui) -> R) -> R {
        place(ui, rect, layout, |ui| {
            if dim {
                ui.visuals_mut().override_text_color = Some(theme::TEXT_3);
            }
            add(ui)
        })
    }
    match v {
        Value::Bool(b) => {
            // Switches end where the numbers do.
            let r = Rect::from_min_size(pos2(cols.ctrl + cols.field - 30.0, row.center().y - 8.5), vec2(30.0, 17.0));
            let resp = put(ui, r, Layout::left_to_right(Align::Center), dim, |ui| widgets::switch(ui, b));
            changed = resp.labelled_by(label.id).changed();
        }
        Value::Number(n) => {
            let n = n.clone();
            let resp = put(ui, cols.field(row), right_aligned(), dim, |ui| {
                if let Some(u) = n.as_u64() {
                    let mut x = u;
                    let r = ui.add(
                        egui::DragValue::new(&mut x)
                            .min_size(vec2(cols.field, FIELD_H))
                            .speed(drag_speed(u as f64))
                            .custom_formatter(|n, _| widgets::fmt_sep(n.max(0.0) as u64))
                            .custom_parser(parse_number),
                    );
                    if r.changed() {
                        *v = json!(x);
                    }
                    r
                } else if let Some(i) = n.as_i64() {
                    let mut x = i;
                    let r = ui.add(
                        egui::DragValue::new(&mut x).min_size(vec2(cols.field, FIELD_H)).custom_parser(parse_number),
                    );
                    if r.changed() {
                        *v = json!(x);
                    }
                    r
                } else {
                    let mut x = n.as_f64().unwrap_or(0.0);
                    let r = ui.add(
                        egui::DragValue::new(&mut x)
                            .min_size(vec2(cols.field, FIELD_H))
                            .speed(0.01)
                            .max_decimals(3)
                            .custom_parser(parse_number),
                    );
                    if r.changed() {
                        *v = json!(x);
                    }
                    r
                }
            });
            changed = resp.labelled_by(label.id).changed();
            if !unit.is_empty() {
                ui.painter().text(
                    pos2(cols.ctrl + cols.field + UNIT_GAP, row.center().y),
                    Align2::LEFT_CENTER,
                    unit,
                    FontId::proportional(UNIT_SIZE),
                    theme::TEXT_3,
                );
            }
        }
        Value::String(s) => {
            let w = cols.right - cols.ctrl;
            changed = put(ui, cols.wide(row), Layout::left_to_right(Align::Center), dim, |ui| {
                if let Some(vars) = enum_variants(p) {
                    let mut sel = s.clone();
                    let r = egui::ComboBox::from_id_salt(salt)
                        .width(w)
                        .selected_text(RichText::new(sel.as_str()).size(LABEL_SIZE))
                        .show_ui(ui, |ui| {
                            for var in vars {
                                ui.selectable_value(&mut sel, var.to_string(), *var);
                            }
                        });
                    r.response.labelled_by(label.id);
                    let c = sel != *s;
                    if c {
                        *s = sel;
                    }
                    c
                } else {
                    ui.add(egui::TextEdit::singleline(s).desired_width(w)).labelled_by(label.id).changed()
                }
            });
        }
        Value::Null => {
            ui.painter().text(
                pos2(cols.ctrl + cols.field, row.center().y),
                Align2::RIGHT_CENTER,
                "none",
                FontId::proportional(LABEL_SIZE),
                theme::TEXT_3,
            );
        }
        _ => {}
    }
    changed
}

/// A number typed into a field: thousands separators, underscores and
/// spaces are ignored.
fn parse_number(s: &str) -> Option<f64> {
    let t: String = s.chars().filter(|c| !matches!(c, ',' | '_' | ' ')).collect();
    t.parse().ok()
}

/// An object, list or optional level inside a card, as a subsection.
fn node(ui: &mut egui::Ui, cx: &Ctx, path: &[String], v: &mut Value, why: Option<&'static str>) -> bool {
    let key = path.last().cloned().unwrap_or_default();
    let dotted = path.join(".");
    let def = cx.defaults.pointer(&pointer(path));
    let n = if dotted.starts_with("sim.") { 0 } else { changed_count(v, def) };
    let nullable = matches!(key.as_str(), "l2" | "l3") && path.len() >= 2 && path[path.len() - 2] == "mem";
    match v {
        Value::Object(map)
            if key == "prefetcher" || map.contains_key("kind") && path.iter().any(|p| p == "prefetcher") =>
        {
            prefetcher(ui, cx, path, v)
        }
        Value::Object(map) if path.len() == 2 && path[0] == "energy" && key == "overrides" => {
            let (c, _, _) = subsection(ui, cx, &dotted, &group_title(&key), n, !map.is_empty(), None, |ui| {
                number_map(ui, cx, path, map)
            });
            c
        }
        Value::Null if nullable => {
            let (_, presence, _) = subsection(ui, cx, &dotted, &group_title(&key), n, false, Some(false), |_| false);
            if presence == Some(true) {
                *v = level_default(cx.defaults, path);
                return true;
            }
            false
        }
        Value::Object(_) => {
            let present = nullable.then_some(true);
            let (c, presence, _) = subsection(ui, cx, &dotted, &group_title(&key), n, false, present, |ui| {
                if let Some(w) = why {
                    unused_note(ui, w);
                }
                let Value::Object(map) = v else { return false };
                let keys = ordered_keys(path, map);
                group_body(ui, cx, path, map, &keys, why)
            });
            if presence == Some(false) {
                *v = Value::Null;
                return true;
            }
            c
        }
        Value::Array(arr) if key == "set" || (!arr.is_empty() && arr.iter().all(Value::is_string)) => {
            let (c, _, _) = subsection(ui, cx, &dotted, &group_title(&key), n, !arr.is_empty(), None, |ui| {
                string_list(ui, cx, path, arr)
            });
            c
        }
        Value::Array(arr) if key == "fus" => {
            let (c, _, _) =
                subsection(ui, cx, &dotted, &group_title(&key), n, false, None, |ui| fu_table(ui, cx, path, arr));
            c
        }
        // The GPU's custom units have a card of their own.
        Value::Array(_) if key == "custom_units" => false,
        Value::Array(arr) => {
            let (c, _, _) = subsection(ui, cx, &dotted, &group_title(&key), n, false, None, |ui| {
                let mut changed = false;
                for (i, c) in arr.iter_mut().enumerate() {
                    let mut p = path.to_vec();
                    p.push(i.to_string());
                    changed |= if c.is_object() || c.is_array() {
                        node(ui, cx, &p, c, why)
                    } else {
                        param(ui, cx, &p, c, why)
                    };
                }
                changed
            });
            c
        }
        _ => param(ui, cx, path, v, why),
    }
}

/// The values of a cache level added back (`mem.l2`, `mem.l3`): the preset's
/// level if it has one, else that level of the ooo-medium preset.
fn level_default(defaults: &Value, path: &[String]) -> Value {
    if let Some(d) = defaults.pointer(&pointer(path)).filter(|d| !d.is_null()) {
        return d.clone();
    }
    simpipe_core::config::preset("ooo-medium")
        .and_then(|c| serde_json::to_value(c).ok())
        .and_then(|v| v.pointer(&pointer(path)).cloned())
        .filter(|d| !d.is_null())
        .unwrap_or_else(|| json!({}))
}

/// A cache's prefetcher: a "Prefetcher" row choosing the kind, then the
/// kind's own parameters as rows.
fn prefetcher(ui: &mut egui::Ui, cx: &Ctx, path: &[String], v: &mut Value) -> bool {
    let mut changed = false;
    let kind = v.get("kind").and_then(|k| k.as_str()).unwrap_or("none").to_string();
    let key = path.join(".");
    let def = cx.defaults.pointer(&format!("{}/kind", pointer(path)));
    let differs = def.is_some_and(|d| d.as_str() != Some(kind.as_str()));
    let (row, _) = ui.allocate_exact_size(vec2(ui.available_width(), ROW_H), Sense::hover());
    let cols = Cols::new(row.left(), row.right(), cx.unit_w);
    if differs {
        ui.painter().circle_filled(pos2(row.left() + 5.0, row.center().y), 3.0, theme::WARN);
    }
    let color = if differs { theme::TEXT } else { theme::TEXT_2 };
    let lr = place(ui, cols.label(row), Layout::left_to_right(Align::Center), |ui| {
        ui.add(
            egui::Label::new(highlighted("Prefetcher", &cx.filter, color))
                .truncate()
                .selectable(false)
                .sense(Sense::hover()),
        )
    });
    lr.on_hover_ui(|ui| {
        param_tip(
            ui,
            "Prefetcher",
            "Hardware prefetcher of this cache: none, next_line, stride, stream or best_offset.",
            &format!("{key}.kind"),
            def.filter(|_| differs),
            None,
        )
    });
    let mut sel = kind.clone();
    let w = cols.right - cols.ctrl;
    place(ui, cols.wide(row), Layout::left_to_right(Align::Center), |ui| {
        egui::ComboBox::from_id_salt((cx.id, key.as_str(), "pf"))
            .width(w)
            .selected_text(RichText::new(sel.as_str()).size(LABEL_SIZE))
            .show_ui(ui, |ui| {
                for k in simpipe_core::mem::prefetch::names() {
                    ui.selectable_value(&mut sel, k.to_string(), k);
                }
            });
    });
    if sel != kind {
        *v = prefetcher_of(&sel);
        changed = true;
    }
    if let Value::Object(m) = v {
        let keys: Vec<String> = m.keys().filter(|k| k.as_str() != "kind").cloned().collect();
        for k in keys {
            let mut p = path.to_vec();
            p.push(k.clone());
            if let Some(n) = m.get_mut(&k) {
                changed |= param(ui, cx, &p, n, None);
            }
        }
    }
    changed
}

/// Editor for a list of strings (such as `gpu.set`): edit, remove and add
/// entries. Returns true if the list changed.
fn string_list(ui: &mut egui::Ui, cx: &Ctx, path: &[String], arr: &mut Vec<Value>) -> bool {
    let mut changed = false;
    let mut remove = None;
    let left = GUTTER;
    for (i, item) in arr.iter_mut().enumerate() {
        ui.horizontal(|ui| {
            ui.add_space(left);
            let mut text = item.as_str().unwrap_or_default().to_string();
            let w = ui.available_width() - 34.0;
            if ui.add(egui::TextEdit::singleline(&mut text).desired_width(w)).changed() {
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
    let salt = egui::Id::unique((cx.id.to_string(), path.join("."), "add"));
    let mut text = pending_text(ui, salt);
    ui.horizontal(|ui| {
        ui.add_space(left);
        let w = ui.available_width() - 60.0;
        let r = ui.add(egui::TextEdit::singleline(&mut text).hint_text("key=value").desired_width(w));
        let enter = r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
        if (widgets::button(ui, Some(Icon::Plus), "Add", widgets::Kind::Ghost).clicked() || enter)
            && !text.trim().is_empty()
        {
            arr.push(Value::String(text.trim().to_string()));
            text.clear();
            changed = true;
        }
    });
    ui.data_mut(|d| d.insert_temp(salt, text));
    ui.add_space(2.0);
    changed
}

/// Editor for a map from names to numbers (such as `energy.overrides`):
/// edit and remove values, add a name with a value. Returns true if the map
/// changed.
fn number_map(ui: &mut egui::Ui, cx: &Ctx, path: &[String], map: &mut Map<String, Value>) -> bool {
    let mut changed = false;
    let mut remove = None;
    for (k, v) in map.iter_mut() {
        let (row, _) = ui.allocate_exact_size(vec2(ui.available_width(), ROW_H), Sense::hover());
        let cols = Cols::new(row.left(), row.right(), cx.unit_w);
        ui.painter().text(
            pos2(cols.left + GUTTER, row.center().y),
            Align2::LEFT_CENTER,
            k,
            FontId::monospace(12.0),
            theme::TEXT_2,
        );
        let mut x = v.as_f64().unwrap_or(0.0);
        let speed = drag_speed(x.abs());
        let r = place(ui, cols.field(row), right_aligned(), |ui| {
            ui.add(
                egui::DragValue::new(&mut x)
                    .min_size(vec2(cols.field, FIELD_H))
                    .speed(speed)
                    .max_decimals(6)
                    .custom_parser(parse_number),
            )
        });
        if r.changed() {
            *v = json!(x);
            changed = true;
        }
        let xr = Rect::from_min_size(pos2(cols.ctrl + cols.field + 4.0, row.center().y - 13.0), vec2(26.0, 26.0));
        if place(ui, xr, Layout::left_to_right(Align::Center), |ui| {
            widgets::icon_button(ui, Icon::Close, "Remove this entry")
        })
        .clicked()
        {
            remove = Some(k.clone());
        }
    }
    if let Some(k) = remove {
        map.remove(&k);
        changed = true;
    }
    let salt = egui::Id::unique((cx.id.to_string(), path.join("."), "add"));
    let mut text = pending_text(ui, salt);
    ui.horizontal(|ui| {
        ui.add_space(GUTTER);
        let w = ui.available_width() - 60.0;
        let r = ui.add(egui::TextEdit::singleline(&mut text).hint_text("name = value").desired_width(w));
        let enter = r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
        if widgets::button(ui, Some(Icon::Plus), "Add", widgets::Kind::Ghost).clicked() || enter {
            if let Some((name, value)) = parse_named_number(&text) {
                map.insert(name, json!(value));
                text.clear();
                changed = true;
            }
        }
    });
    ui.data_mut(|d| d.insert_temp(salt, text));
    ui.add_space(2.0);
    changed
}

fn drag_speed(v: f64) -> f64 {
    (v.abs() / 50.0).clamp(0.05, 1000.0)
}

/// Editable table of functional-unit pools: each pool's count, then its
/// operations with their latency and whether they are pipelined.
fn fu_table(ui: &mut egui::Ui, cx: &Ctx, path: &[String], arr: &mut [Value]) -> bool {
    let mut changed = false;
    let shown = fu_shown(&cx.filter, path, arr);
    // Column captions over the switches and the latencies.
    let (row, _) = ui.allocate_exact_size(vec2(ui.available_width(), 18.0), Sense::hover());
    let cols = Cols::new(row.left(), row.right(), cx.unit_w);
    let cap = FontId::new(9.5, theme::semibold());
    let pipe_x = cols.ctrl - 10.0 - 30.0;
    let p = ui.painter();
    let pipelined = p.layout_job(highlighted_in("PIPELINED", &cx.filter, theme::TEXT_3, cap.clone()));
    let latency = p.layout_job(highlighted_in("LATENCY", &cx.filter, theme::TEXT_3, cap));
    let y = row.center().y - pipelined.size().y / 2.0;
    p.galley(pos2(pipe_x + 15.0 - pipelined.size().x / 2.0, y), pipelined, theme::TEXT_3);
    p.galley(pos2(cols.ctrl + cols.field - latency.size().x, y), latency, theme::TEXT_3);
    for (pi, ops_shown) in shown {
        let Some(m) = arr[pi].as_object_mut() else { continue };
        let name = m.get("name").and_then(|n| n.as_str()).unwrap_or("pool").replace('_', " ");
        // The pool: its name and how many units it has.
        let (row, _) = ui.allocate_exact_size(vec2(ui.available_width(), ROW_H), Sense::hover());
        let cols = Cols::new(row.left(), row.right(), cx.unit_w);
        let g = ui.painter().layout_job(highlighted_in(
            &name,
            &cx.filter,
            theme::TEXT,
            FontId::new(LABEL_SIZE, theme::semibold()),
        ));
        ui.painter().galley(pos2(cols.left + GUTTER, row.center().y - g.size().y / 2.0), g, theme::TEXT);
        if let Some(Value::Number(n)) = m.get("count") {
            let mut c = n.as_u64().unwrap_or(1);
            let r = place(ui, cols.field(row), right_aligned(), |ui| {
                ui.add(egui::DragValue::new(&mut c).min_size(vec2(cols.field, FIELD_H)).range(1..=64))
            });
            r.on_hover_text(format!("Units in the {name} pool"));
            ui.painter().text(
                pos2(cols.ctrl + cols.field + UNIT_GAP, row.center().y),
                Align2::LEFT_CENTER,
                "units",
                FontId::proportional(UNIT_SIZE),
                theme::TEXT_3,
            );
            if c != n.as_u64().unwrap_or(1) {
                m.insert("count".into(), json!(c));
                changed = true;
            }
        }
        if let Some(Value::Array(ops)) = m.get_mut("ops") {
            for oi in ops_shown {
                let Some(o) = ops.get_mut(oi).and_then(Value::as_object_mut) else { continue };
                let class = o.get("class").and_then(|c| c.as_str()).unwrap_or("?").replace('_', " ");
                let (row, _) = ui.allocate_exact_size(vec2(ui.available_width(), ROW_H - 2.0), Sense::hover());
                let cols = Cols::new(row.left(), row.right(), cx.unit_w);
                let lr =
                    Rect::from_min_max(pos2(cols.left + GUTTER + 12.0, row.top()), pos2(pipe_x - 8.0, row.bottom()));
                place(ui, lr, Layout::left_to_right(Align::Center), |ui| {
                    ui.add(
                        egui::Label::new(highlighted_in(&class, &cx.filter, theme::TEXT_2, FontId::proportional(12.5)))
                            .truncate()
                            .selectable(false),
                    );
                });
                let mut pipe = o.get("pipelined").and_then(|p| p.as_bool()).unwrap_or(true);
                let sw = Rect::from_min_size(pos2(pipe_x, row.center().y - 8.5), vec2(30.0, 17.0));
                let r = place(ui, sw, Layout::left_to_right(Align::Center), |ui| widgets::switch(ui, &mut pipe));
                if r.on_hover_text(format!("{class}: pipelined (a new operation every cycle)")).changed() {
                    o.insert("pipelined".into(), json!(pipe));
                    changed = true;
                }
                let mut lat = o.get("latency").and_then(|l| l.as_u64()).unwrap_or(1);
                let r = place(ui, cols.field(row), right_aligned(), |ui| {
                    ui.push_id((path.join("."), pi, oi), |ui| {
                        ui.add(egui::DragValue::new(&mut lat).min_size(vec2(cols.field, FIELD_H)).range(1..=200))
                    })
                    .inner
                });
                if r.on_hover_text(format!("{class}: latency in cycles")).changed() {
                    o.insert("latency".into(), json!(lat));
                    changed = true;
                }
                ui.painter().text(
                    pos2(cols.ctrl + cols.field + UNIT_GAP, row.center().y),
                    Align2::LEFT_CENTER,
                    "cyc",
                    FontId::proportional(UNIT_SIZE),
                    theme::TEXT_3,
                );
            }
        }
        ui.add_space(4.0);
    }
    changed
}

/// The keys of a functional-unit pool and its operations.
const FU_KEYS: [&str; 7] = ["name", "count", "ops", "class", "latency", "pipelined", "interval"];

/// The pools of a functional-unit table to draw, each with the operations
/// to draw. Without a search, or when the search finds the table itself
/// (its key or title) or one of its keys (every row has them: the column
/// captions are highlighted), everything; else the pools whose name
/// matches (whole) and, under their pool's row, the operations whose class
/// matches.
fn fu_shown(filter: &str, path: &[String], arr: &[Value]) -> Vec<(usize, Vec<usize>)> {
    let all_ops = |pool: &Value| (0..pool.get("ops").and_then(Value::as_array).map_or(0, Vec::len)).collect();
    let hit = |t: &str| {
        let t = t.to_lowercase();
        t.contains(filter) || t.replace('_', " ").contains(filter)
    };
    let whole = filter.is_empty()
        || path.iter().any(|p| hit(p))
        || hit(&group_title(path.last().map_or("fus", String::as_str)))
        || FU_KEYS.iter().any(|c| c.contains(filter));
    let mut out = Vec::new();
    for (pi, pool) in arr.iter().enumerate() {
        let name = pool.get("name").and_then(Value::as_str).unwrap_or("pool");
        if whole || hit(name) {
            out.push((pi, all_ops(pool)));
            continue;
        }
        let ops: Vec<usize> = pool
            .get("ops")
            .and_then(Value::as_array)
            .map(|ops| {
                (0..ops.len()).filter(|&i| ops[i].get("class").and_then(Value::as_str).is_some_and(hit)).collect()
            })
            .unwrap_or_default();
        // The pool's row stays as the operations' context.
        if !ops.is_empty() {
            out.push((pi, ops));
        }
    }
    out
}

/// The machine's custom hardware units, read only (they are defined in its
/// architecture file), as a card.
fn custom_units_card(ui: &mut egui::Ui, cx: &Ctx, units: &[Value]) {
    card(ui, cx, "custom", "Custom units", 0, true, |ui| {
        for u in units {
            let s = |k: &str| u.get(k).and_then(|v| v.as_str()).unwrap_or("").to_string();
            let n = |k: &str| u.get(k).and_then(|v| v.as_u64());
            let imp = s("impl");
            let python = imp.starts_with("python:");
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.add_space(GUTTER);
                ui.label(RichText::new(s("name")).family(theme::semibold()).color(theme::TEXT));
                let (c, badge) = if python { (theme::CUSTOM_PY, "PY") } else { (theme::CUSTOM_RS, "RS") };
                crate::machine_picker::chip(ui, badge, c);
                if let Some(slot) = n("slot") {
                    ui.label(RichText::new(format!("slot {slot}")).size(12.0).color(theme::TEXT_3));
                }
            });
            ui.horizontal(|ui| {
                ui.add_space(GUTTER);
                ui.label(RichText::new(&imp).monospace().size(11.5).color(theme::TEXT_2));
            });
            // CPU units have a count, GPU units a number per CU.
            let count = n("count").or_else(|| n("units")).unwrap_or(1).max(1);
            let timing = match n("interval") {
                Some(i) if i > 1 => format!(", one every {i} cyc"),
                _ if u.get("pipelined").and_then(|v| v.as_bool()).unwrap_or(true) => ", pipelined".into(),
                _ => String::new(),
            };
            let mem = u.get("mem").and_then(|v| v.as_str()).map(|m| format!(", memory {m}")).unwrap_or_default();
            ui.horizontal(|ui| {
                ui.add_space(GUTTER);
                ui.label(
                    RichText::new(format!("{count} ×, latency {} cyc{timing}{mem}", n("latency").unwrap_or(0)))
                        .size(12.0)
                        .color(theme::TEXT_3),
                );
            });
        }
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.add_space(GUTTER);
            ui.label(RichText::new("Defined in the architecture file; edit it there.").size(12.0).color(theme::TEXT_3));
        });
        false
    });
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
                // A removed cache level is a switch in the header naming the level.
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

    /// For each predictor kind, the predictor parameters the panel shows
    /// by default: the kind's own tables and the shared ones.
    #[test]
    fn predictor_parameters_follow_the_kind() {
        let common = [
            "kind",
            "btb_entries",
            "btb_assoc",
            "btb_l0_entries",
            "btb_bubble",
            "ras_entries",
            "update_at",
            "indirect_kind",
            "indirect_bits",
        ];
        // Families of keys: (keys, kinds that use them).
        let families: [(&[&str], &[&str]); 5] = [
            (&["table_bits"], &["bimodal", "gshare", "tournament", "tage", "tage_sc_l"]),
            (&["history_bits"], &["gshare", "tournament"]),
            (
                &["tage_tables", "tage_table_bits", "tage_tag_bits", "tage_tag_spread", "tage_max_history"],
                &["tage", "tage_sc_l"],
            ),
            (&["loop_bits", "sc_tables", "sc_table_bits"], &["tage_sc_l"]),
            (&["perceptron_tables", "perceptron_table_bits", "perceptron_history"], &["perceptron"]),
        ];
        let p = |s: &[&str]| s.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        for kind in enum_variants(&p(&["bpred", "kind"])).unwrap() {
            assert!(DirKindUse::of(kind).is_some(), "the panel does not know which tables {kind} uses");
            let mut v = serde_json::to_value(preset("ooo-medium").unwrap()).unwrap();
            set_path(&mut v, "bpred.kind", json!(kind));
            set_path(&mut v, "bpred.indirect_kind", json!("table"));
            let shown = visible_keys(&v, "bpred");
            for k in common {
                assert!(shown.iter().any(|s| s == k), "{kind}: {k} is always shown");
            }
            for (keys, users) in families {
                for k in keys {
                    let want = users.contains(kind);
                    assert_eq!(shown.iter().any(|s| s == k), want, "{kind}: {k} shown = {want}");
                }
            }
            let ittage: Vec<&String> = shown.iter().filter(|k| k.starts_with("ittage")).collect();
            assert!(ittage.is_empty(), "{kind}: {ittage:?} shown with the table indirect predictor");
            // The indirect predictor's parameters follow its kind.
            set_path(&mut v, "bpred.indirect_kind", json!("ittage"));
            let shown = visible_keys(&v, "bpred");
            assert!(!shown.contains(&"indirect_bits".to_string()), "{kind}: indirect_bits with ITTAGE");
            for k in ["ittage_tables", "ittage_table_bits", "ittage_tag_bits", "ittage_max_history"] {
                assert!(shown.iter().any(|s| s == k), "{kind}: {k} with ITTAGE");
            }
        }
        // The declaration order: the predictor kind first.
        let v = serde_json::to_value(preset("ooo-medium").unwrap()).unwrap();
        assert_eq!(visible_keys(&v, "bpred").first().map(String::as_str), Some("kind"));
    }

    /// The other choices: SMT, thread policies, multithreaded runs, the
    /// interconnect, coherence, DRAM and prefetchers.
    #[test]
    fn other_parameters_follow_their_choices() {
        let shown = |sets: &[(&str, Value)], section: &str| {
            let mut v = serde_json::to_value(preset("ooo-medium").unwrap()).unwrap();
            for (k, x) in sets {
                assert!(set_path(&mut v, k, x.clone()), "{k}");
            }
            visible_keys(&v, section)
        };
        let has = |keys: &[String], k: &str| keys.iter().any(|s| s == k);
        assert!(!has(&shown(&[("ooo.threads", json!(1))], "ooo"), "smt"));
        assert!(has(&shown(&[("ooo.threads", json!(2))], "ooo"), "smt"));
        let io = shown(&[("inorder.threads", json!(1))], "inorder");
        assert!(!has(&io, "thread_policy") && !has(&io, "switch_quantum"));
        let io = shown(&[("inorder.threads", json!(4)), ("inorder.thread_policy", json!("rr"))], "inorder");
        assert!(has(&io, "thread_policy") && !has(&io, "switch_quantum") && !has(&io, "switch_penalty"));
        let io = shown(&[("inorder.threads", json!(4)), ("inorder.thread_policy", json!("coarse"))], "inorder");
        assert!(has(&io, "switch_quantum") && has(&io, "switch_penalty"));
        let sim = shown(&[("sim.multithreaded", json!(false))], "sim");
        assert!(!has(&sim, "thread_quantum") && !has(&sim, "os") && has(&sim, "multithreaded"));
        assert!(has(&shown(&[("sim.multithreaded", json!(true))], "sim"), "os"));
        let noc = shown(&[("mem.noc.topology", json!("none"))], "mem.noc");
        assert!(!has(&noc, "hop_latency") && !has(&noc, "mesh_columns") && has(&noc, "l3_slices"));
        let noc = shown(&[("mem.noc.topology", json!("ring"))], "mem.noc");
        assert!(has(&noc, "hop_latency") && !has(&noc, "mesh_columns"));
        assert!(has(&shown(&[("mem.noc.topology", json!("mesh"))], "mem.noc"), "mesh_columns"));
        assert!(!has(&shown(&[], "mem.coherence"), "dir_latency"), "with an L3");
        assert!(has(&shown(&[("mem.l3", Value::Null)], "mem.coherence"), "dir_latency"), "without an L3");
        assert_eq!(shown(&[("mem.coherence.protocol", json!("none"))], "mem.coherence"), vec!["protocol"]);
        let dram = shown(&[("mem.dram.page_policy", json!("open")), ("mem.dram.scheduler", json!("fcfs"))], "mem.dram");
        assert!(!has(&dram, "page_timeout") && !has(&dram, "frfcfs_cap") && !has(&dram, "t_rrd_l"));
        let dram = shown(&[("mem.dram.bank_groups", json!(4))], "mem.dram");
        assert!(has(&dram, "page_timeout") && has(&dram, "frfcfs_cap") && has(&dram, "t_rrd_l"));
        let l3 = shown(&[], "mem.l3");
        assert!(!has(&l3, "prefetch_throttle"), "the L3 of ooo-medium has no prefetcher");
        assert!(has(&shown(&[], "mem.l2"), "prefetch_throttle"));
        // GPU: the scheduler, the execution model and the matrix units.
        let mut g = serde_json::to_value(simpipe_core::gpu::preset("edu-small").unwrap()).unwrap();
        let root = |g: &Value| {
            let Value::Object(m) = g else { unreachable!() };
            ordered_keys(&[], m).into_iter().filter(|k| unused(&[], k, m, false).is_none()).collect::<Vec<_>>()
        };
        set_path(&mut g, "scheduler", json!("gto"));
        set_path(&mut g, "exec_model", json!("simt"));
        let r = root(&g);
        assert!(!has(&r, "two_level_active") && !has(&r, "its") && !has(&r, "mimd"));
        set_path(&mut g, "scheduler", json!("two_level"));
        set_path(&mut g, "exec_model", json!("mimd"));
        let r = root(&g);
        assert!(has(&r, "two_level_active") && !has(&r, "its") && has(&r, "mimd"));
        set_path(&mut g, "matrix.units", json!(0));
        assert_eq!(visible_keys(&g, "matrix"), vec!["units"]);
    }

    /// Keys sort in the order the configuration declares them.
    #[test]
    fn keys_follow_the_declaration_order() {
        let mut out = std::collections::HashMap::new();
        record_key_order(r#"{"b":1,"a":{"z":[{"q":1}],"y":"x,\"}"},"c":null}"#, &mut out);
        let mut keys: Vec<(&String, &usize)> = out.iter().collect();
        keys.sort_by_key(|(_, n)| **n);
        let keys: Vec<&str> = keys.iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(keys, ["b", "a", "a.z", "a.y", "c"]);
        let v = serde_json::to_value(preset("ooo-medium").unwrap()).unwrap();
        let Value::Object(ooo) = &v["ooo"] else { panic!() };
        let order = ordered_keys(&["ooo".to_string()], ooo);
        assert_eq!(&order[..3], ["fetch_width", "fetch_block_bytes", "max_taken_per_cycle"]);
    }

    /// The controls line up for every pane width, with room for the units.
    #[test]
    fn columns_fit_every_pane_width() {
        for w in [200.0, 250.0, 280.0, 330.0, 420.0, 600.0] {
            let c = Cols::new(10.0, 10.0 + w, 48.0);
            assert!(c.ctrl - c.left >= GUTTER + 60.0 || w < 230.0, "{w}: room for labels");
            assert!(c.field >= 48.0, "{w}");
            assert!(c.ctrl + c.field + UNIT_GAP + 48.0 <= c.right + 0.01 || c.field == 48.0, "{w}: the unit fits");
            // The same edge for every row of the pane.
            assert_eq!(c, Cols::new(10.0, 10.0 + w, 48.0));
        }
    }

    /// The changed counts of the sections add up to the panel's count.
    #[test]
    fn changed_counts_match_the_panel() {
        let def = serde_json::to_value(preset("ooo-medium").unwrap()).unwrap();
        let mut v = def.clone();
        set_path(&mut v, "ooo.rob_size", json!(77));
        set_path(&mut v, "mem.l3", Value::Null);
        set_path(&mut v, "ooo.fus.0.count", json!(3));
        set_path(&mut v, "bpred.kind", json!("bimodal"));
        assert_eq!(changed_count(&v["ooo"], def.get("ooo")), 2);
        assert_eq!(changed_count(&v["mem"], def.get("mem")), 1);
        assert_eq!(changed_count(&v["bpred"], def.get("bpred")), 1);
        let (mut now, mut was) = (Map::new(), Map::new());
        flatten(&v, "", &mut now);
        flatten(&def, "", &mut was);
        let panel = now.iter().filter(|(k, x)| !k.starts_with("sim.") && was.get(*k) != Some(x)).count();
        assert_eq!(panel, 4);
        assert_eq!(changed_params(&v, &def), panel);
        // Against every preset, run controls and a missing section included.
        set_path(&mut v, "sim.max_insts", json!(5));
        set_path(&mut v, "extra", json!({"a": 1, "b": {"c": 2}}));
        for (name, _) in simpipe_core::config::PRESETS {
            let other = serde_json::to_value(preset(name).unwrap()).unwrap();
            let (mut now, mut was) = (Map::new(), Map::new());
            flatten(&v, "", &mut now);
            flatten(&other, "", &mut was);
            let flat = now.iter().filter(|(k, x)| !k.starts_with("sim.") && was.get(*k) != Some(x)).count();
            assert_eq!(changed_params(&v, &other), flat, "{name}");
        }
    }

    /// Drawing the panel for every preset, with and without "Show all" and a
    /// search, changes nothing.
    #[test]
    fn drawing_changes_nothing() {
        let ctx = egui::Context::default();
        crate::theme::apply(&ctx);
        ctx.run_ui(egui::RawInput::default(), |_| {}).textures_delta.clear();
        let mut trees: Vec<Value> = simpipe_core::config::PRESETS
            .iter()
            .map(|(n, _)| serde_json::to_value(preset(n).unwrap()).unwrap())
            .collect();
        trees.extend(
            simpipe_core::gpu::PRESETS
                .iter()
                .map(|n| serde_json::to_value(simpipe_core::gpu::preset(n).unwrap()).unwrap()),
        );
        for tree in trees {
            for (show_all, filter) in
                [(false, ""), (true, ""), (false, "tage"), (false, "l3"), (true, "latency"), (false, "branch")]
            {
                let mut ed = ConfigEditor::new(tree.clone());
                ed.show_all = show_all;
                ed.filter = filter.into();
                ed.open = vec!["mem".into(), "mem.l3".into(), "bpred".into()];
                let mut v = tree.clone();
                for _ in 0..2 {
                    let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
                        egui::ScrollArea::vertical().show(ui, |ui| assert!(!ed.ui(ui, &mut v, "t")));
                    });
                    out.textures_delta.clear();
                }
                assert_eq!(v, tree, "{} {show_all} {filter:?}", tree["name"]);
            }
        }
    }

    /// A search for an operation or a pool shows those rows of the
    /// functional-unit table, not the whole table; a search for one of its
    /// keys shows every row (each has the key).
    #[test]
    fn the_functional_unit_table_follows_the_search() {
        let tree = serde_json::to_value(preset("ooo-medium").unwrap()).unwrap();
        let fus = tree["ooo"]["fus"].as_array().unwrap();
        let path = ["ooo".to_string(), "fus".to_string()];
        let alu = fus.iter().position(|p| p["name"] == "alu").unwrap();
        let ops = fus[alu]["ops"].as_array().unwrap();
        let branch = ops.iter().position(|o| o["class"] == "branch").unwrap();
        assert_eq!(fu_shown("branch", &path, fus), vec![(alu, vec![branch])]);
        assert_eq!(fu_shown("alu", &path, fus)[0], (alu, (0..ops.len()).collect::<Vec<_>>()));
        let every = |f: &str| fu_shown(f, &path, fus).len() == fus.len();
        assert!(every("") && every("latency") && every("pipelined") && every("functional"));
        assert!(fu_shown("tage", &path, fus).is_empty());
        // The search finds the table by an operation's class.
        assert!(subtree_hit("branch", &path, &tree["ooo"]["fus"]));
        assert!(!subtree_hit("branch", &["ooo".into(), "rob".into()], &tree["ooo"]["rob"]));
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

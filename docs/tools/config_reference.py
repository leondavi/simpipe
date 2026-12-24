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
    "cores": ("int", "Independent cores. Each core runs its own copy of the program with private L1 and L2 caches; L3 and DRAM are shared.", "1 to 16"),
    "freq_ghz": ("float", "Core clock. Used only to convert cycles to seconds in reports; DRAM timings are already in core cycles.", "1.0 to 5.0"),
    # ooo
    "ooo.fetch_width": ("int", "Instructions fetched per cycle.", "2 to 16"),
    "ooo.fetch_block_bytes": ("int", "Bytes per fetch block. Fetch stops at a block boundary, so this also caps fetch bandwidth.", "16 to 64"),
    "ooo.max_taken_per_cycle": ("int", "Taken branches the fetch unit can follow in one cycle.", "1 to 2"),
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
    "ooo.mispredict_penalty": ("int", "Extra cycles to redirect fetch after a branch resolves as mispredicted.", "0 to 10"),
    "ooo.decode_redirect_penalty": ("int", "Bubble when a direct branch misses in the BTB and is redirected at decode.", "0 to 4"),
    "ooo.mem_dep": ("enum", "Memory-dependence policy. `store_sets`: loads speculate and a store-set predictor learns violating pairs. `conservative`: loads wait for every older store address. `oracle`: loads wait only for truly aliasing stores.", "`store_sets`, `conservative`, `oracle`"),
    "ooo.store_forward_latency": ("int", "Store-to-load forwarding latency after address generation.", "1 to 6"),
    "ooo.macro_fusion": ("bool", "x86: a single-micro-op flag-setting ALU instruction (cmp, test, add, sub, and, inc, dec) followed by a conditional branch on the flags uses one rename slot and one commit slot, as on Intel and AMD cores. No effect on RISC-V.", "`true`, `false`"),
    "ooo.fus": ("list", "Functional-unit pools; see the table below.", "see below"),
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
    "bpred.kind": ("enum", "Direction predictor.", "`static_not_taken`, `static_btfn`, `bimodal`, `gshare`, `tournament`, `tage`, `perfect`"),
    "bpred.table_bits": ("int", "log2 of pattern-history-table entries (bimodal, gshare, tournament, TAGE base table).", "10 to 16"),
    "bpred.history_bits": ("int", "Global history length in bits (gshare, tournament).", "8 to 20"),
    "bpred.btb_entries": ("int", "Branch-target-buffer entries.", "512 to 16384"),
    "bpred.btb_assoc": ("int", "BTB associativity.", "1 to 8"),
    "bpred.btb_l0_entries": ("int", "Entries of a small fully associative level-0 BTB caching the most recent taken branches; its hits redirect fetch with no bubble. 0 = no level 0.", "0 to 128"),
    "bpred.btb_bubble": ("int", "Fetch bubble cycles after a correctly predicted taken branch whose target comes from the main BTB (a level-0 miss). 0 = every BTB hit is bubble-free.", "0 to 3"),
    "bpred.ras_entries": ("int", "Return-address-stack entries.", "8 to 64"),
    "bpred.indirect_bits": ("int", "log2 of indirect-target predictor entries (path history).", "8 to 12"),
    "bpred.tage_tables": ("int", "TAGE: number of tagged tables.", "4 to 12"),
    "bpred.tage_table_bits": ("int", "TAGE: log2 entries per tagged table.", "9 to 12"),
    "bpred.tage_tag_bits": ("int", "TAGE: tag width in bits.", "8 to 12"),
    "bpred.tage_max_history": ("int", "TAGE: longest global history length (geometric series up to this).", "100 to 1000"),
    "bpred.update_at": ("enum", "When the direction and indirect-target tables learn a branch's outcome: `commit` (when the branch commits, using the history its prediction saw; in-order cores train when the branch resolves) or `fetch` (at once, an idealisation). The return stack, BTB and histories are always updated at prediction.", "`fetch`, `commit`"),
    # mem
    "mem.perfect": ("bool", "Every access hits with L1 latency. Isolates the core from the memory system.", "`true`, `false`"),
    "mem.l1i": ("cache", "Level-1 instruction cache.", "see cache table"),
    "mem.l1d": ("cache", "Level-1 data cache.", "see cache table"),
    "mem.l2": ("cache or null", "Private level-2 cache. Set to `null` to remove the level.", "see cache table"),
    "mem.l3": ("cache or null", "Shared last-level cache. Set to `null` to remove the level.", "see cache table"),
    "mem.phys_alloc": ("enum", "Placement of the cores' addresses in physical memory: `identity`, or `random_4k` (each 4 KiB page on a pseudo-random, deterministic frame, as an OS allocator scatters pages; physically indexed L2/L3 sets and DRAM banks then see page-random placement, and prefetchers do not cross pages).", "`identity`, `random_4k`"),
    # sim
    "sim.max_insts": ("int", "Stop after this many committed instructions per thread (0 = run to completion).", "0 or more"),
    "sim.max_cycles": ("int", "Stop after this many cycles (0 = no limit).", "0 or more"),
    "sim.warmup_insts": ("int", "Instructions executed functionally first, warming caches and predictors.", "0 to 10^8"),
    "sim.fast_forward_insts": ("int", "Instructions skipped purely functionally, without warming.", "0 or more"),
    "sim.roi_only": ("bool", "Time only the region between `simpipe_roi(1)` and `simpipe_roi(0)`. The rest of the program still runs, untimed, so its output and exit code are complete.", "`true`, `false`"),
    "sim.pipeview_capacity": ("int", "Keep pipeline timestamps for the last N micro-ops (0 = off). Needed for Kanata logs and `Simulator.pipeview()`.", "0 to 100000"),
    "sim.strict_syscalls": ("bool", "Stop with an error at the first unimplemented Linux system call instead of returning ENOSYS (calls are always counted in the statistics).", "`true`, `false`"),
    "sim.strict_memory": ("bool", "Stop with an error at a load or store to a page the program never mapped (outside its ELF segments, stack, heap and mmaps), such as a null or wild pointer. Off: such loads read zero and stores create the page.", "`true`, `false`"),
    "sim.max_guest_mem_mb": ("int", "Stop with an error when the memory a program has written exceeds this many MiB, per hardware thread, instead of exhausting the host (0 = no limit).", "512 to 65536"),
    "sim.sample_interval": ("int", "Time-series sample interval in cycles (0 = off).", "0, 1000 to 100000"),
    "sim.profile": ("bool", "Per-PC cycle attribution profile (hot spots).", "`true`, `false`"),
    "sim.echo_stdout": ("bool", "Echo program output while simulating.", "`true`, `false`"),
    "sim.deadlock_cycles": ("int", "Abort if nothing commits for this many cycles (deadlock guard).", "10^5 to 10^7"),
    "sim.sampling.unit_insts": ("int", "SMARTS: instructions measured in detail per sampling unit.", "1000 to 100000"),
    "sim.sampling.detail_warmup_insts": ("int", "SMARTS: detailed but unmeasured warm-up before each unit; below 2000 the IPC estimate is biased low.", "2000 to 10000"),
    "sim.sampling.interval_insts": ("int", "SMARTS: distance between unit starts; the gap is functionally warmed.", "10^5 to 10^7"),
}

CACHE: dict[str, tuple[str, str, str]] = {
    "name": ("string", "Name used in reports (`l1i`, `l1d`, `l2`, `l3`).", "any"),
    "size_kb": ("int", "Capacity in KiB.", "8 to 65536"),
    "assoc": ("int", "Ways per set.", "1 to 32"),
    "line_bytes": ("int", "Line size in bytes.", "32 to 128"),
    "hit_latency": ("int", "Tag and data access latency in cycles.", "1 to 60"),
    "mshrs": ("int", "Miss-status holding registers: outstanding misses. Limits memory-level parallelism.", "1 to 128"),
    "ports": ("int", "Accesses accepted per cycle.", "1 to 4"),
    "replacement": ("enum", "Replacement policy.", "`lru`, `plru`, `srrip`, `random`"),
    "write_miss": ("enum", "Write-miss policy: `fetch` (write-allocate), `validate` (allocate without fetching), `no_allocate`.", "`fetch`, `validate`, `no_allocate`"),
    "prefetcher": ("object", "Prefetcher: `{kind = \"none\"}`, `{kind = \"next_line\", degree = N}` or `{kind = \"stride\", degree = N, table = M}` (PC-indexed).", "degree 1 to 8"),
    "prefetch_throttle": ("bool", "Throttle the next-line prefetcher by its accuracy: every 256 prefetches, below 25% useful it issues on every 4th, then every 16th trigger; above 50% it steps back up.", "`true`, `false`"),
}

DRAM: dict[str, tuple[str, str, str]] = {
    "t_cas": ("int", "Column access latency (row hit), in core cycles.", "30 to 60"),
    "t_rcd": ("int", "Row activate to column command, in core cycles.", "30 to 60"),
    "t_rp": ("int", "Precharge latency, in core cycles.", "30 to 60"),
    "t_ras": ("int", "Minimum time a row stays open after activation.", "60 to 120"),
    "t_rrd": ("int", "Minimum spacing of activates to different banks of a channel.", "4 to 20"),
    "t_faw": ("int", "Window in which at most four activates may be issued per channel.", "30 to 120"),
    "t_ccd": ("int", "Minimum spacing of column commands to the same bank.", "4 to 12"),
    "t_wtr": ("int", "Write-to-read turnaround: a read column waits this long after the end of write data on its channel.", "5 to 30"),
    "t_rtw": ("int", "Read-to-write turnaround: a write column waits this long after a read column on its channel.", "5 to 30"),
    "t_refi": ("int", "Refresh interval: every channel is refreshed (all banks) this often; 0 disables refresh. DDR4: 7.8 us.", "0, 2000 to 30000"),
    "t_rfc": ("int", "Refresh cycle time: the banks of a channel are unavailable this long per refresh. DDR4 8 Gb: 350 ns.", "100 to 1500"),
    "banks": ("int", "Banks per channel.", "8 to 32"),
    "row_bytes": ("int", "Row (page) size in bytes.", "1024 to 8192"),
    "bytes_per_cycle": ("float", "Data bandwidth of each channel, in bytes per core cycle.", "4 to 32"),
    "channels": ("int", "Independent channels.", "1 to 8"),
    "interleave_bytes": ("int", "Address interleaving granularity across channels.", "64 to 4096"),
    "mapping": ("enum", "Address mapping: `linear` (channel from the bits above `interleave_bytes`, row groups rotate through banks), `bank_hash` (bank offset by a hash of the row), `wide` (also the channel offset by a hash of all upper bits, so power-of-two strides use every channel).", "`linear`, `bank_hash`, `wide`"),
    "overhead": ("int", "Fixed controller and interconnect overhead in cycles.", "10 to 100"),
    "write_queue": ("int", "Write-queue high watermark per channel. Writes are served in write mode, entered at this watermark or when no read waits, and left below half of it once reads wait.", "16 to 64"),
    "scheduler": ("enum", "Bank scheduling: `fr_fcfs` (row hits first, capped by `frfcfs_cap`) or `fcfs` (arrival order).", "`fr_fcfs`, `fcfs`"),
    "frfcfs_cap": ("int", "FR-FCFS-Cap: after this many accesses to an open row, requests stop overtaking an older request to another row of the bank (0 = no cap).", "0, 4 to 32"),
    "page_policy": ("enum", "Row-buffer policy: `open` (close on a conflict), `closed` (precharge after the last queued access), `timeout` (precharge after `page_timeout` idle cycles).", "`open`, `closed`, `timeout`"),
    "page_timeout": ("int", "Idle cycles before a row is closed under the `timeout` policy.", "50 to 2000"),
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
    "shared_mem_per_sm": ("int", "Local memory per CU in bytes (occupancy limit); OpenCL `__local` and `.shared` data live here.", "16384 to 229376"),
    "schedulers_per_sm": ("int", "SG schedulers (CU partitions). SG slot w belongs to scheduler w mod N.", "1 to 4"),
    "issue_width": ("int", "Instructions each scheduler can issue per cycle, from different SGs.", "1 to 2"),
    "scheduler": ("enum", "SG scheduling policy: `lrr` loose round-robin, `gto` greedy-then-oldest, `two_level`.", "`lrr`, `gto`, `two_level`"),
    "two_level_active": ("int", "Active-set size of the two-level scheduler.", "4 to 16"),
    "alu": ("pipe", "ALU pipeline: `units` per CU, `lanes` per unit (initiation interval = SG size / lanes), `latency`.", "lanes 8 to 32"),
    "sfu": ("pipe", "Special-function pipeline (rcp, sqrt, sin, div, ...).", "lanes 4 to 16"),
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
    "its": ("table", "ITS settings: `yield_backedges` = backward branches a waiting group may take before waiting lanes are released (forward progress).", "`yield_backedges` 4 to 256"),
    "mimd": ("table", "MIMD settings: `cores_per_sm` (scalar cores per CU; 0 = ALU units x lanes), `threads_per_core` (0 = SIMT thread capacity / cores), `thread_policy` (`rr` or `gto`), `coalesce_window` (cycles; 0 = no merging of requests from different threads).", "see the GPU README"),
    "l1": ("cache", "Per-CU L1 data cache (write-through, no-write-allocate).", "see cache fields"),
    "l2": ("cache", "L2 shared by all CUs (write-back, write-validate).", "see cache fields"),
    "dram": ("dram", "Device DRAM, same fields as the CPU DRAM model.", "see DRAM fields"),
    "timeline_interval": ("int", "Per-CU timeline sample interval in cycles (0 = off).", "0, 50 to 1000"),
    "max_cycles": ("int", "Abort the launch after this many cycles (0 = no limit).", "0 or more"),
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
    rows = [[f"<code>mem.dram.{f}</code>", typ, _fmt(tree["mem"]["dram"][f]), _md_code(m), _md_code(r)] for f, (typ, m, r) in DRAM.items()]
    out.append(_section("mem.dram: DRAM", "ref-dram",
                        "A banked open-page model. The defaults approximate single-channel DDR4-3200 behind a 3 GHz core."))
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
        if isinstance(v, dict) and "units" in v:
            d = f"<code>{v['units']}</code> units, <code>{v['lanes']}</code> lanes, latency <code>{v['latency']}</code>"
        elif isinstance(v, dict) and "size_kb" in v:
            d = f"<code>{v['size_kb']}</code> KiB, {v['assoc']}-way, {v['line_bytes']} B lines, hit <code>{v['hit_latency']}</code>"
        elif isinstance(v, dict) and "t_cas" in v:
            d = f"tCAS <code>{v['t_cas']}</code>, {v['channels']} channels, {v['bytes_per_cycle']:g} B/cycle each"
        elif isinstance(v, dict):
            d = ", ".join(f"{kk} <code>{html.escape(str(vv))}</code>" for kk, vv in v.items())
        else:
            d = _fmt(v)
        rows.append([f"<code>{k}</code>", typ, d, _md_code(meaning), _md_code(rng)])
    out = [_table("GPU parameters (defaults from edu-small)", rows, ["Parameter", "Type", "Default", "Meaning", "Typical range"])]
    keys = [("num_sms", "CUs"), ("warp_size", "SG size"), ("max_warps_per_sm", "Max SGs / CU"), ("max_blocks_per_sm", "Max WGs / CU"),
            ("regs_per_sm", "Registers / CU"), ("shared_mem_per_sm", "Local memory / CU (bytes)"), ("schedulers_per_sm", "Schedulers / CU"),
            ("scheduler", "Scheduler"), ("l1.size_kb", "L1 (KiB)"), ("l2.size_kb", "L2 (KiB)"), ("dram.channels", "DRAM channels")]
    head = ["Parameter"] + [f"<code>{p}</code>" for p in GPU_PRESETS]
    th = "".join(f'<th scope="col">{h}</th>' for h in head)
    body = "".join("<tr>" + f'<th scope="row">{lab}</th>' + "".join(f"<td>{html.escape(str(_get(trees[p], k)))}</td>" for p in GPU_PRESETS) + "</tr>" for k, lab in keys)
    out.append(f'<div class="table-scroll" tabindex="0" role="region" aria-label="GPU presets compared">'
               f'<table class="dtable dtable--matrix"><caption>GPU presets compared (from <code>simpipe config &lt;preset&gt; --gpu</code>)</caption>'
               f"<thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>")
    return "\n".join(out)

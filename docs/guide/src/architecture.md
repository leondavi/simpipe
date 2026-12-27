---
title: Architecture for developers
description: How simpipe is built - the crates, the simulation loop, ISA frontends and micro-ops, the in-order and out-of-order core models, the memory system, the GPU, statistics - and step-by-step recipes for adding an instruction, a configuration parameter, a statistic or a GUI view.
lede: A map of the source code for anyone who wants to change simpipe. It follows a simulation from the program file to the statistics, names the file behind each step, and ends with recipes for the changes people make most often.
---

If you only want to try a new branch predictor, replacement policy or prefetcher, you may not need this page at all: [Extending simpipe](extending.html) shows how to add one in a single file. Read on when you want to know how the pieces fit together.

## The big picture

simpipe is a Rust workspace of four crates plus a Python package. Everything that simulates lives in one library, `simpipe-core`. The other crates are thin front ends over it, so a model you change there shows up in the CLI, Python and the GUI at once.

| Crate | Path | What it is |
|---|---|---|
| `simpipe-core` | `src_rs/simpipe-core` | The engine: ISA frontends, CPU core models, memory system, GPU, statistics, configuration |
| `simpipe-cli` | `src_rs/simpipe-cli` | The `simpipe` command (clap): `src/main.rs`, with one subcommand per verb, and `src/legacy.rs` for `simpipe legacy` |
| `simpipe-py` | `src_rs/simpipe-py` + `src_py/simpipe` | PyO3 bindings compiled as `simpipe._core` (`lib.rs`; `stepped.rs` holds a stepped GPU launch, `legacy.rs` the `legacy_*` functions), wrapped by the pure-Python package `simpipe` |
| `simpipe-ui` | `src_rs/simpipe-ui` | The desktop app (egui). The simulation runs on a worker thread |

Four design rules shape the code. Keep them in mind when you change it: most of the code's structure follows from them.

1. **Functional first.** An ISA frontend executes the program exactly, one instruction at a time, and describes each instruction to the timing model as micro-ops on the correct path. The timing model decides *when* things happen, never *what* happens, so architectural results are exact on every configuration.
2. **Deterministic.** The same binary and configuration give the same cycles on any host and with any number of host threads. Nothing reads the host clock, host files after start-up, or host randomness, and parallel code merges its results in a fixed order.
3. **Latency-returning memory.** A memory access made at cycle `t` returns the cycle at which its data is ready. Contention is modelled with per-cycle reservation calendars (tables of which cycles a port, bank or bus is already booked for) instead of an event queue, which keeps the core models simple and fast.
4. **One configuration tree.** Every parameter is a field of a serde structure. The CLI's `-s key=value`, TOML and JSON files, the Python API and the GUI's configuration editor all edit that same tree by dotted path, so a new field is available everywhere at once.

## A tour of simpipe-core

| Module | Role |
|---|---|
| `types.rs` | Shared types: `MicroOp`, `OpClass`, `ArchReg`, `Cycle`, `SimError` |
| `config.rs` | `SimConfig` (CPU), presets, dotted-path `set`/`get`, TOML/JSON I/O, `validate` |
| `sim.rs` | `Simulation`, the facade every front end uses, and the main loop; `sim/cores_view.rs` builds its live view of the cores (`Simulation::cores_snapshot`) |
| `isa/` | Functional frontends behind the `Frontend` trait (`mod.rs`). `riscv/`: decoder, assembler, disassembler, IEEE 754 FPU (`fpu.rs`), the vector extension (`vector.rs` state, loads and stores; `valu.rs` arithmetic; `vuops.rs` its micro-ops; `vtable.rs` and `vasm.rs` its syntax) and `riscv_hwprobe` (`hwprobe.rs`). `x86/`: decoder, SSE (`sse.rs`), x87 (`x87.rs`) with exact 80-bit arithmetic (`f80.rs`). In both, `spec.rs` saves and restores state around a wrong path and `ckpt.rs` writes checkpoints |
| `syscall.rs` | The deterministic Linux user-mode environment shared by the frontends; `guestfs.rs` its in-memory file system, `guest_time.rs` the simulated clock programs read |
| `threads.rs` | Multithreaded processes: `clone` threads, futexes, timed waits and sleeps, affinity, operating-system costs and the scheduler that maps threads onto hardware contexts |
| `thread_stats.rs` | Per-thread and per-context statistics, the scheduler settings (`sim.thread_placement`, `sim.os`) and the live `ThreadSnapshot` of a multithreaded process (`Simulation::thread_snapshot`) |
| `multicore.rs` | Multicore views of a result: the region of interest of a multithreaded run (`RoiStats`) and the multicore section of the text report |
| `checkpoint/`, `bbv.rs`, `simpoint.rs` | Architectural checkpoints, basic-block vectors and the SimPoint flow |
| `loader/` | ELF loading; `trace/` replays legacy gem5 CSV traces |
| `legacy.rs` | The original simpipe (v1) parameters: their table, the mapping onto the `simpipe-mt` in-order core and the parallel v1 regression, shared by `simpipe legacy` and `simpipe.legacy` |
| `cpu/` | `ThreadCtx` and functional-unit tables (`mod.rs`), the in-order pipeline (`inorder.rs`), the out-of-order core (`ooo.rs`) |
| `bpred/` | Direction predictors (one file each), BTB, return-address stack, indirect predictors (path table and ITTAGE); `api.rs` defines the plug-in traits |
| `mem/` | Functional memory (`guest.rs`) and the timing hierarchy: `cache.rs` (`MemSystem` and caches), `replacement/` and `prefetch/` (pluggable policies), `dram.rs` (DRAM controller), `dram_presets.rs`, `dram_ref.rs` (a reference controller for tests), `coherence.rs` (the coherence protocol and the uncore), `directory.rs` (the entry store of a bounded directory), `noc.rs` (the interconnect between cores, L3 slices and memory controllers), `xbar.rs` (the GPU crossbar), `calendar.rs` (reservation calendars) |
| `gpu/` | The GPU: ISA, assembler, compute-unit timing model, synchronization, 16-bit floats and the matrix unit, L2 slices and crossbar, streams and launch plans, OpenCL and SPIR-V front end, statistics, kernel profile and live snapshots (see [The GPU](#the-gpu)) |
| `hetero.rs` | Heterogeneous mode: a CPU program drives a simulated GPU on the same clock and DRAM |
| `ext/` | Custom units behind generic traits, with no Python in the engine: `CustomUnitImpl` (CPU units reached by `cx` instructions), `GpuUnitImpl` (GPU units reached by `xop`), `UnitProvider` (supplies the implementations of `python:` units; the Python bindings implement it) and the built-in units (`builtin_cpu.rs`, `builtin_gpu.rs`). A run without custom units never touches them |
| `archlib.rs` | The architecture library (embedded from `simpipe-core/architectures/*.toml`), the user architectures folders, and `-c NAME` resolution |
| `figure/` | Architecture figures: a block model built from a configuration, a deterministic layout and router, and the SVG writer behind `simpipe arch figure`, `Arch.figure()` and the app's *Export figure* |
| `pymode.rs` | Python mode: its folders, interpreter discovery, the managed environment, the trust rule, and the client of the delegation protocol that runs architectures with Python components in a Python process |
| `energy.rs` | The energy and power model, computed from activity counters after a run |
| `stats.rs` | `SimStats` and the text report; `meta.rs` the provenance block of every result |
| `cores.rs` | `CoresSnapshot`, the live view of every core and thread behind the GUI's Cores tab, `Simulator.cores()` and `simpipe run --cores-report`. The code that reads each model sits next to it: `cpu/ooo/inspect.rs`, `cpu/inorder/inspect.rs` and `threads/inspect.rs` |
| `pipeview.rs` | Per-instruction stage timelines and Kanata export |
| `par.rs` | Host-parallel helpers whose results do not depend on the thread count |
| `examples.rs` | Finds the bundled examples so programs can be run by name |
| `hostpath.rs` | Host file paths across Windows, macOS and Linux: canonical paths without Windows' `\\?\` prefix, Windows' reserved names and forbidden characters (used by `--out-dir`), extensions in any case |

Build the API documentation of the crate with `python3 docs/tools/build_api.py` (see the [API reference](api.html)).

## The simulation loop

`Simulation::new_io` in `sim.rs` builds a machine from a `SimConfig`:

1. `cfg.validate()` checks every parameter and reports all problems at once.
2. A `MemSystem` is created with the DRAM, then the caches are added bottom-up as nodes: the shared L3 (if any), then per core an L2 (if any) and the L1I and L1D, each pointing at the next level.
3. For every hardware thread, the program is loaded into its own `GuestMemory` and a frontend is created (`RiscvFrontend` or `X86Frontend`, with the program's arguments, environment, standard input and guest files). Each frontend is wrapped in a `ThreadCtx`. With `sim.multithreaded` there is one process instead, whose threads share one `GuestMemory` and Linux environment (`threads.rs`).
4. One core model per core is created: `OooCore` or `InOrderCore`, each with `ooo.threads` or `inorder.threads` hardware threads, wrapped in the private `Core` enum.

`Simulation::step(max_cycles)` is the main loop. Each iteration handles one cycle `now`:

- In heterogeneous mode the attached GPU first runs its cycles up to `now`, on the same clock and DRAM.
- `mem.advance(now)` tells the memory system that no future request will be made before `now`, so its calendars can forget the past.
- In a multithreaded run, the timed waits, sleeps and operating-system work that end at `now` are expired, and the cores whose contexts get a thread back are woken.
- Each core whose wake-up cycle has come is ticked: `core.tick(now, &mut mem)` advances its pipeline by one cycle and returns whether it did anything. An idle core reports `next_event(now)`, the next cycle at which it can make progress, and isn't ticked until then. The cycles it skips are accounted for later with `skip_idle`, exactly as idle ticks would have been. `set_idle_skip(false)` turns skipping off, and the tests check that both give identical statistics.
- Errors raised by a frontend (an illegal instruction, an unsupported system call in strict mode) stop the run with a message naming the instruction.
- Samples are taken every `sim.sample_interval` cycles, at most `sim.max_samples` of them: when the series is full, adjacent samples merge in pairs and the interval doubles.
- The run stops at `sim.max_cycles`, at `sim.max_insts`, or when no instruction commits for `sim.deadlock_cycles` (threads asleep or in a timed wait don't count as a deadlock). The bookkeeping behind these checks is incremental, so a cycle costs host time only for the cores it ticks, which keeps many-core runs fast.
- `now` jumps to the earliest wake-up cycle of any core, so phases where every core waits for memory cost almost nothing to simulate.

`Simulation::run` steps until every program has exited, and `stats()` collects a `SimStats`. `run_sampled` implements SMARTS-style statistical sampling on top of the same loop.

## Frontends and micro-ops

A frontend implements the `Frontend` trait (`isa/mod.rs`). Its central method is `step`, which executes one macro-instruction and appends its micro-ops to a vector:

```rust title="isa/mod.rs"
pub trait Frontend: Send {
    fn step(&mut self, out: &mut Vec<MicroOp>) -> SimResult<bool>;
    fn pc(&self) -> Addr;
    fn memory(&mut self) -> &mut GuestMemory;
    // ... exit code, registers, disassembly, output
}
```

A `MicroOp` (`types.rs`) is a fixed-size record with no heap allocation:

| Field | Meaning |
|---|---|
| `pc`, `seq`, `inst_bytes` | The macro-instruction it belongs to |
| `uop_idx`, `last_uop` | Position within the macro-instruction (x86 instructions may produce several) |
| `class` | An `OpClass` (`int_alu`, `fp_fma`, `load`, `branch`, ...) that selects a functional-unit pool |
| `srcs`, `dsts` | Architectural registers in a flat space below `MAX_ARCH_REGS`; each frontend chooses its own mapping |
| `mem` | Address and size of a load, store or atomic |
| `branch` | Kind (conditional, call, return, indirect, ...), outcome and target |
| `serialize` | Must execute alone at the head of the window (CSR access, system call, fence) |

Because the stream is the correct path, the timing models never undo architectural state. A branch misprediction is charged as fetch blocked until the branch resolves, plus a redirect penalty.

The one exception is optional wrong-path execution (`ooo.wrong_path`). The out-of-order core then asks the frontend to enter a wrong path (the `spec_*` methods of `Frontend`). The frontend saves its state (`spec.rs`) and executes with its stores in an overlay, and `spec_exit` puts everything back when the branch resolves.

`tests/microop_contract.rs` runs every frontend over the bundled programs and checks the invariants the models rely on, so a new instruction that emits a malformed micro-op fails there.

System calls go to `LinuxEnv` in `syscall.rs`, which emulates Linux in user mode with the asm-generic numbering (x86-64 maps its numbers onto it).

Time comes from the simulated clock (`guest_time.rs`). In timed runs, programs read the timing model's simulated cycles, and the time those cycles make at `freq_ghz`. Untimed runs (`simpipe exec`) count one instruction as one nanosecond, and the untimed phases of a timed run (warm-up, fast-forward) count one cycle per instruction. Randomness comes from a fixed seed, and the only files a program can open are snapshots taken before the run (`--file`, `--mount`).

## Core models

`ThreadCtx` (`cpu/mod.rs`) is the bridge between a frontend and a core. It pulls micro-ops from the frontend on demand (`peek`, `pop`) and lets the core push squashed micro-ops back (`replay`) so they are fetched again exactly, which is how the out-of-order core re-executes loads after a memory-order violation.

**In-order** (`cpu/inorder.rs`, presets `inorder-scalar`, `inorder-dual`, `simpipe-mt`): the original simpipe pipeline. Several hardware threads share a fetch port under a thread policy (round robin, event, coarse-grained or ICOUNT). Fetch reads the L1I through a fetch line buffer: a fetch group in the 64-byte line fetched last doesn't access the cache again, as in the out-of-order core. Issue is in order, optionally superscalar, with a per-register scoreboard, an optional bypass network and functional-unit structural hazards. The scoreboard tracks read-after-write and write-after-write hazards: a writer waits until its result can't land before an older pending write of the same register. Branches resolve at a configurable stage.

**Out-of-order** (`cpu/ooo.rs`, presets `ooo-small` to `ooo-large` and `ideal`): fetch with a two-level BTB and the branch predictors, a fixed-latency decode pipe, rename and dispatch into the reorder buffer (ROB), a unified issue queue and load/store queues with physical-register limits, oldest-first issue to functional-unit pools, memory disambiguation (conservative, store sets or oracle) with store-to-load forwarding, and in-order commit with a store buffer. The module comment lists its simplifications. The ROB is a power-of-two ring and wake-up is event-driven, so the cost per cycle doesn't grow with the window size.

With `ooo.threads` > 1 (simultaneous multithreading), each hardware thread has its own `Hart` (stream, rename map, fetch buffer, ROB ring, load/store queues, store buffer). Micro-op ids carry the thread in their top bits, so the shared wake-up heap, ready bitmap and address indexes serve every thread. The hot functions are generic over a `const S: bool` that is false for a single thread, so the one-thread core compiles without the thread bookkeeping. `Simulation::hw_threads` reports every hardware thread's PC, state and occupancy for live views.

Both models share the branch unit (`bpred/`), the functional-unit tables (`FuTable`, built from the `fus` pools of the configuration) and the pipeline recorder (`pipeview.rs`), which feeds the GUI's pipeline view and the Kanata export.

## The memory system

There are two separate memories:

- `GuestMemory` (`mem/guest.rs`) holds the program's data. It is functional only: sparse pages allocated on first write, a small software TLB, the address-space layout and the optional protections (`sim.strict_memory`, `sim.max_guest_mem_mb`).
- `MemSystem` (`mem/cache.rs`) is the timing model. It holds no data, only tags and timing state. `access(node, addr, kind, pc, now)` returns the cycle the data is ready.

The caches are nodes in a vector, each pointing at the next level, with DRAM at the bottom. A cache models its sets and replacement policy, its MSHRs (miss status holding registers, which track outstanding misses), port bandwidth, write-back of dirty victims and prefetchers.

The MSHRs follow three rules. A miss allocates at the first cycle at which fewer than `mshrs` entries are live, counting the entries booked ahead of it. A later miss to the same line merges. A miss simulated after misses booked ahead of its cycle waits for a stretch with a free MSHR as long as its latency. So at most `mshrs` entries are ever live (`mshr_peak_live`; `mshr_overruns` stays 0); see [MSHR merges](results.html#mshr-merges).

Requests can arrive out of time order: a miss that waited for an MSHR is booked later than a younger hit. That's why ports, banks and buses are booked in reservation calendars (`mem/calendar.rs`).

In a multithreaded run on several cores, a MESI or MOESI directory (`mem/coherence.rs`) keeps the cores' private caches coherent. It decides only timing, since `GuestMemory` holds the single copy of every value. `mem/noc.rs` models the crossbar, ring or mesh between the cores and the address-interleaved L3 slices. Two options extend this for many-core studies: with `mem.coherence.directory_entries` the directory is bounded (`mem/directory.rs` keeps its entries in sets, and a full set evicts an entry and back-invalidates the copies it tracked), and with `mem.noc.mc_placement` the memory controllers sit on the network, so a miss to DRAM pays the hops to the controller of its channel.

The DRAM controller (`mem/dram.rs`) books *row epochs* per bank (activate, the column commands served while the row is open, precharge) and places each request against them. This yields FR-FCFS (first-ready, first-come-first-served) scheduling with a starvation cap, open, closed and timeout page policies, refresh, write draining and the main timing constraints (tRCD, tRP, tRAS, tCCD, tRRD, tFAW, tWTR, tRTW, tRTP, tWR, CWL) without a cycle-by-cycle queue. A conventional cycle-by-cycle controller in `mem/dram_ref.rs`, compiled only for tests, checks that the two agree.

The GPU builds its own `MemSystem` from the same parts.

## The GPU

The GPU (`gpu/`) is an open, vendor-neutral design. It's organised in **Compute Units (CUs)**. A CU runs **Work-Groups (WGs)** of threads, split into **Sub-Groups (SGs)** that issue one instruction for all their lanes, and it gives each WG a banked **local memory**.

The code and the configuration keep their historical identifiers for compatibility: the CU model is the type `Sm` in `gpu/sm.rs` (`num_sms` in the configuration), an SG is a `Warp` (`warp_size`, `max_warps_per_sm`), a WG is a `Block` (`max_blocks_per_sm`), and local memory is `shared_mem_per_sm` with `shared_banks`.

| File | Role |
|---|---|
| `gpu/isa.rs` | The SIMT instruction set: 32-bit registers, predicates, special registers, memory scopes and orderings |
| `gpu/asm.rs` | Assembler, control-flow analysis (automatic reconvergence points), printer |
| `gpu/opencl.rs`, `gpu/spirv.rs` | OpenCL C is compiled to SPIR-V by an external open-source clang, then translated to the SIMT ISA |
| `gpu/config.rs` | `GpuConfig` and the `edu-*` and `research-*` presets |
| `gpu/mod.rs` | The `Gpu` facade: allocation, buffers, `launch` (and `launch_cooperative`) and step-by-step `begin_launch` |
| `gpu/sm.rs` | The cycle-level CU model |
| `gpu/sm/models.rs`, `its.rs`, `mimd.rs` | The execution models: `simt` (reconvergence stack), `its` (one PC per lane) and `mimd` (one scalar context per thread) |
| `gpu/sm/ext.rs` | Bit manipulation, 16-bit float, dot-product and matrix instructions, and the operands of named WG barriers |
| `gpu/sm/sync.rs` | Work-group and grid synchronization: barrier checks, WG collectives (`wgreduce`, `wgscan`, `wgbcast`), the grid barrier of cooperative launches (`grid.sync`), the memory-scope effects of fences and deadlock reports |
| `gpu/sm/barrier.rs` | The timing of WG barriers: arrivals, completion, fence drain and the release (`barrier.release_latency`), barrier statistics and `LaunchRun::barrier_waits` |
| `gpu/sm/memory.rs` | The write-back of the L2 at the end of a launch and the relaxed memory model |
| `gpu/sm/prof.rs`, `gpu/profile.rs` | The per-instruction profile of a CU, and the kernel profile built from it (operation counts by precision, bytes per memory level, roofline) |
| `gpu/f16.rs`, `gpu/matrix.rs` | Correctly rounded `f16` and `bf16` arithmetic, and the matrix unit (`tmac`) |
| `gpu/noc.rs` | The memory side: one L1 per CU, the crossbar (`mem/xbar.rs`) and the L2 slices in front of the DRAM channels |
| `gpu/stream.rs`, `gpu/plan.rs` | Streams (copies over the host link, launches and events on one clock) and TOML launch plans (`simpipe gpu --plan`) |
| `gpu/stats.rs` | `LaunchStats`, stall breakdown, barrier statistics, timeline |
| `gpu/snapshot.rs`, `gpu/sm/snapshot.rs` | `LaunchRun::cores_snapshot`: what every CU holds between two steps (WGs and barriers, SGs with PC, lanes, state and recent PCs, pipelines, L1), read without changing the launch |

SGs issue in order, so an instruction executes functionally when it issues. Its timing is tracked with a per-SG register scoreboard and per-scheduler ALU, SFU (special function unit) and load/store pipelines. Local memory accesses pay for bank conflicts. Global accesses are coalesced into sectors and go through the CU's L1, the L2 (one cache, or address-interleaved slices behind a crossbar) and DRAM. As on the CPU, cycles in which no CU can make progress are skipped in one step.

Large GPUs simulate their CUs on several host threads (`host_threads`). Each CU computes its cycle independently. The functional effect and the timing of its global memory instructions are deferred and applied after the cycle, CU by CU in index order, which is exactly the order of a sequential simulation. `tests/determinism.rs` checks that the thread count never changes a result.

## Statistics and results

A CPU run produces a `SimStats` (`stats.rs`): totals, one `CoreStats` per core (IPC, top-down slots, dispatch stalls, branch prediction, operation mix, functional-unit and structure activity), one `NamedCacheStats` per cache, `DramStats`, interval samples and an optional per-PC profile. A multithreaded run adds `threading` (`ThreadingStats` in `thread_stats.rs`: every thread and hardware context) and `roi` (`RoiStats` in `multicore.rs`). A GPU launch produces a `LaunchStats` (`gpu/stats.rs`). Both are plain serde structures:

- `--json` and Python's `Stats` are their JSON form; `SimStats::flat()` flattens them into `key -> number` pairs for sweeps and data frames;
- `SimStats::report()` and `LaunchStats::summary()` render the text reports;
- every result carries `meta` (`meta.rs`): the simulator version and source revision, the complete configuration and SHA-256 digests of the configuration and the programs, with nothing host-specific.

New fields carry `#[serde(default)]` so result files written by older versions still load.

## The three front ends

**Command line** (`simpipe-cli/src/main.rs`): a clap `Cmd` enum with one variant per subcommand (`run`, `exec`, `sweep`, `checkpoint`, `simpoint`, `trace`, `legacy` (in `legacy.rs`, with its own subcommands), `asm`, `disasm`, `gpu`, `opencl`, `presets`, `config`, `arch` (in `arch.rs`), `python` (in `python.rs`; `delegate.rs` hands runs of architectures with Python components to Python mode), `completions`, `manpage`). Shared options such as `-p`, `-c` and `-s key=value` build a `SimConfig`; the rest calls `Simulation` or `Gpu`.

**Python** (`simpipe-py/src/lib.rs` and `src_py/simpipe/`): the extension module `simpipe._core` exposes the classes `Simulation`, `Kernel`, `Gpu` and `GpuLaunch` (a stepped launch, which `stepped.rs` keeps alive next to the device and kernel it borrows) and a few functions (the `legacy_*` ones, in `legacy.rs`, back `simpipe.legacy`). Configurations cross the boundary as JSON text, so the Python `Config` class edits the same tree as the CLI. Long calls release the interpreter lock (`py.detach`), which lets sweeps run on several threads.

The Python modules add the convenient API: `sim.py` (`run`, `Simulator`), `config.py`, `stats.py`, `sweep.py`, `multicore.py` (thread and core tables, `sweep_cores`), `simpoint.py`, `gpu.py` (`Device`), `legacy.py` (the v1 parameters, on the engine's `legacy` module) and `cli.py`, plus `arch/` (the architecture builder, pure Python over the same configuration tree) and `hw/` (Python hardware components: the base classes, the per-component runtime with its stability checks, the provider handed to `_core`, and `_delegate.py`, the child side of Python mode's delegation).

`simpipe-py/src/hw.rs` adapts Python components to the engine's `ext` traits: it gathers ports into buffers the Python side owns, calls the component with the interpreter lock held, and writes outputs back. `_core.pyi` types the extension; keep it in step with `lib.rs`.

**Desktop app** (`simpipe-ui/src/`): the UI never touches a `Simulation`. `worker.rs` runs it on a background thread, receives `Cmd` messages and sends back `Event`s with `Snapshot`s (statistics, pipeline records, registers, output, the cores view). The rest of the crate draws:

| File | What it draws or does |
|---|---|
| `app.rs` | Application state, layout and command routing |
| `views.rs` | The CPU tabs: dashboard, pipeline, code, registers, memory, sweep |
| `console.rs` | The Console tab: the bounded output buffer, search, follow mode and the virtualized view |
| `events.rs` | The Events tab: the event log, its filters, the tab's badge |
| `cores_tab.rs`, `gpu_cores.rs`, `cores_widgets.rs` | The Cores tab in CPU and GPU mode, and the visuals they share |
| `gpu_view.rs`, `gpu_profile.rs` | The GPU tabs (kernel editor, launch setup, dashboard, buffers) and the profile cards (roofline, per-instruction table) |
| `pipeline.rs` | The pipeline diagram |
| `arch/` | The Architecture tab: the chip view and its heat map |
| `compare.rs`, `compare_view.rs` | A/B comparison of two CPU runs |
| `sweep.rs` | Parameter sweeps on background threads |
| `config_editor.rs` | Draws any configuration tree generically, with the labels and units of every key |
| `wizard.rs`, `catalog.rs`, `demos.rs` | The import wizard, the catalog of runnable examples and the built-in demos |
| `export.rs`, `svg.rs` | JSON, PNG and SVG exports |
| `session.rs`, `theme.rs`, `widgets.rs` | Saved sessions and settings, the theme, and reusable widgets |
| `shots.rs` | The screenshot and video modes used for the documentation |

## Rules for every change

- Results stay deterministic: no host time, host randomness or iteration over hash maps in anything that affects simulated time or results; parallel work merges in a fixed order.
- Functional execution stays exact: a timing change must never change a program's output, exit code or instruction count.
- Defaults keep existing results unchanged, unless the change is a correctness fix (say so, and update the tests and documentation).
- New behaviour has tests, with closed-form or first-principles expectations where possible (see `tests/timing_validation.rs`).
- Configuration errors are reported with the dotted path of the parameter, never silently clamped.

[CONTRIBUTING.md](https://github.com/leondavi/simpipe/blob/master/CONTRIBUTING.md) lists the commands that check all of this before a pull request.

## How to add things

The recipes below cover the changes that touch several layers. A new branch predictor, cache replacement policy or prefetcher is simpler still: it's one file plus one registration line, as [Extending simpipe](extending.html) shows.

### An instruction

For RISC-V (`src_rs/simpipe-core/src/isa/riscv/`):

1. `decode.rs`: add a variant to `Op` and decode it (compressed forms are expanded to their 32-bit equivalents here).
2. `mod.rs`: give it an `OpClass` in `op_class`, and execute it in `exec` (integer) or `exec_fp` (floating point, through `fpu.rs` for correctly rounded results and exception flags). Fill in the micro-op's sources, destinations and memory or branch information.
3. `asm.rs` and `disasm.rs`: assemble and print it, so tests can be written in assembly.
4. Test it: a unit test in `mod.rs` with exact architectural results, the micro-op contract (`tests/microop_contract.rs`) and, if it has new timing, a check in `tests/timing_validation.rs`.

x86-64 follows the same pattern in `isa/x86/` (`decode.rs`, `mod.rs`, with SSE in `sse.rs` and the x87 in `x87.rs`). A GPU instruction is added to `gpu/isa.rs`, `gpu/asm.rs` and `Sm::exec` in `gpu/sm.rs`, plus `gpu/spirv.rs` if OpenCL kernels can produce it.

### A configuration parameter

1. Add a field to the right structure: `SimConfig` and its parts in `config.rs`, `CacheConfig` in `mem/cache.rs`, `DramConfig` in `mem/dram.rs` or `GpuConfig` in `gpu/config.rs`. These structures use `#[serde(default)]`, so configuration files that do not mention the new field keep working; make the default the old behaviour.
2. Set it in the presets that need a non-default value (`preset` in `config.rs` or `gpu/config.rs`).
3. Validate it in `validate()` with a message that names the dotted path, and add a case to `tests/config_fuzz.rs` if values can be degenerate.
4. Use it in the model, with a test.
5. The CLI (`-s key=value`), TOML and JSON files, Python (`Config.set`, `ooo__key=` overrides) and the GUI's configuration editor pick it up automatically. Give it a label, unit and explanation in `meta()` in `simpipe-ui/src/config_editor.rs`, and list the values of a new enum in `enum_variants()` there.
6. Document it: add its type, meaning and typical range to `docs/tools/config_reference.py`, then refresh the preset dumps and rebuild the guides:

```shell
cargo build --release -p simpipe-cli
python3 docs/tools/build_docs.py --refresh-config
```

The build fails while any parameter has no description, and CI fails if the committed dumps are out of date.

### A statistic

1. Add the field to the statistics structure (`CoreStats`, `CacheStats`, `DramStats`, `SimStats`, `ThreadingStats` or `LaunchStats`) with `#[serde(default)]`, so result files written by older versions still load.
2. Count it in the model; derived values (rates, averages) are computed in the structure's `finalize` or where the totals are summed, so they stay right when cores or launches are merged.
3. Show it where it helps: the text report (`SimStats::report`, `LaunchStats::summary`), an accessor of Python's `Stats` (`src_py/simpipe/stats.py`), a GUI view.
4. Test it with an expectation you can derive by hand, and describe it in [Understanding results](results.html).

### A GUI view

1. Add a variant to `Tab` in `simpipe-ui/src/app.rs`, its `label`, and place it in `Tab::CPU` or `Tab::GPU`.
2. Route it in the tab `match` of `App` (next to `Tab::Events => self.events_tab(ui)`) and implement the view as an `App` method in `views.rs` (CPU) or `gpu_view.rs` (GPU).
3. If it needs data the UI does not have yet, add it to `Snapshot` in `worker.rs` and fill it in on the worker thread: the UI thread never calls the engine.
4. Check it with the screenshot mode, which captures every tab: `SIMPIPE_UI_SHOTS=/tmp/shots cargo run --release -p simpipe-ui` (see the [GUI tour](gui.html)), and document it there.

## Where the tests are

| Tests | What they check |
|---|---|
| `src_rs/simpipe-core/tests/timing_validation.rs`, `vector_timing.rs` | Core, cache, DRAM and vector timing against closed-form results |
| `tests/determinism.rs` | Host thread counts and idle-cycle skipping never change results |
| `tests/microop_contract.rs` | The frontend-to-model contract on every bundled program |
| `tests/elf_programs.rs`, `benchmarks.rs`, `riscv_vector_programs.rs`, `isa/x86/tests.rs` | Compiled C programs (libc, floating point, vectors, file access) give their expected output and exit codes |
| `tests/multicore.rs`, `threads.rs`, `parallel_suite.rs` | Multithreaded programs: scheduling, coherence and the interconnect; timed waits, affinity, OS costs, OpenMP and per-thread statistics; the `par-*` suite on both ISAs |
| `tests/cores_snapshot.rs` | The live view of cores and threads |
| `tests/checkpoints.rs`, `wrong_path.rs`, `energy.rs`, `hetero.rs` | Checkpoints, wrong-path execution, the energy model and heterogeneous mode |
| `gpu/tests.rs`, `gpu/timing_tests.rs`, `gpu/compute_tests.rs`, `gpu/exec_model_tests.rs`, `gpu/fuzz_tests.rs` | GPU functional results, timing, the compute extensions and the execution models, plus randomized kernels against a scalar interpreter |
| `gpu/barrier_tests.rs`, `gpu/sync_tests.rs` | Barrier timing against closed-form expectations; barrier checks, deadlock reports, memory scopes, WG collectives and the grid barrier |
| `gpu/stream_tests.rs`, `gpu/system_tests.rs`, `gpu/snapshot_tests.rs`, `tests/gpu_stepping.rs` | Streams, L2 slices and the crossbar, the CU snapshot, and stepped launches that match whole ones |
| `gpu/opencl_tests.rs`, `tests/gpu_suite.rs`, `tests/exec_models.rs` | The OpenCL front end and its benchmark suite (both need a SPIR-V clang, see `SIMPIPE_CLANG`), and every example kernel under every execution model |
| `src_rs/simpipe-cli/tests/cli.rs`, `outputs.rs` | The command line end to end |
| `tests/python/test_api.py`, `test_multicore.py`, `test_tooling.py` | The Python package |

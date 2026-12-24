---
title: Architecture for developers
description: How simpipe is built - the crates, the simulation loop, ISA frontends and micro-ops, the in-order and out-of-order core models, the memory system, the GPU, statistics - and step-by-step recipes for adding an instruction, a configuration parameter, a statistic or a GUI view.
lede: A map of the source code for anyone who wants to change simpipe. It follows a simulation from the program file to the statistics, names the file that does each step, and ends with recipes for the most common changes.
---

## The big picture

simpipe is a Rust workspace of four crates plus a Python package. Everything that simulates lives in one library, `simpipe-core`; the other crates are thin front ends over it.

| Crate | Path | What it is |
|---|---|---|
| `simpipe-core` | `src_rs/simpipe-core` | The engine: ISA frontends, CPU core models, memory system, GPU, statistics, configuration |
| `simpipe-cli` | `src_rs/simpipe-cli` | The `simpipe` command (clap). One file, `src/main.rs`, with one subcommand per verb |
| `simpipe-py` | `src_rs/simpipe-py` + `src_py/simpipe` | PyO3 bindings compiled as `simpipe._core`, wrapped by the pure-Python package `simpipe` |
| `simpipe-ui` | `src_rs/simpipe-ui` | The desktop app (egui). The simulation runs on a worker thread |

Four design rules shape the code. Keep them in mind when you change it.

1. **Functional first.** An ISA frontend executes the program exactly, one instruction at a time, and describes each instruction to the timing model as micro-ops on the correct path. The timing model decides *when* things happen, never *what* happens, so architectural results are exact on every configuration.
2. **Deterministic.** The same binary and configuration give the same cycles on any host and with any number of host threads. Nothing reads the clock, host files after start-up, or host randomness; parallel code merges its results in a fixed order.
3. **Latency-returning memory.** A memory access made at cycle `t` returns the cycle at which its data is ready. Contention is modelled with per-cycle reservation calendars instead of an event queue, which keeps the core models simple and fast.
4. **One configuration tree.** Every parameter is a field of a serde structure. The CLI's `-s key=value`, TOML and JSON files, the Python API and the GUI's configuration editor all edit that same tree by dotted path, so a new field is available everywhere at once.

## A tour of simpipe-core

| Module | Role |
|---|---|
| `types.rs` | Shared types: `MicroOp`, `OpClass`, `ArchReg`, `Cycle`, `SimError` |
| `config.rs` | `SimConfig` (CPU), presets, dotted-path `set`/`get`, TOML/JSON I/O, `validate` |
| `sim.rs` | `Simulation`, the facade every front end uses, and the main loop |
| `isa/` | Functional frontends: `riscv/` (decoder, assembler, disassembler, IEEE 754 FPU) and `x86/` (decoder, SSE, x87 with 80-bit arithmetic) |
| `syscall.rs` | The deterministic Linux user-mode environment shared by the frontends; `guestfs.rs` its in-memory file system, `guest_time.rs` the simulated time programs read |
| `threads.rs` | Multithreaded processes: `clone` threads, futexes and the scheduler that maps threads onto hardware contexts |
| `checkpoint/`, `bbv.rs`, `simpoint.rs` | Architectural checkpoints, basic-block vectors and the SimPoint flow |
| `loader/` | ELF loading; `trace/` replays legacy gem5 CSV traces |
| `cpu/` | `ThreadCtx` and functional-unit tables (`mod.rs`), the in-order pipeline (`inorder.rs`), the out-of-order core (`ooo.rs`) |
| `bpred/` | Direction predictors (one file each), BTB, return-address stack, indirect predictors (path table and ITTAGE) |
| `mem/` | `guest.rs` (functional guest memory), `cache.rs` (`MemSystem` and caches), `replacement/` and `prefetch/` (pluggable policies), `dram.rs` (DRAM controller) and `dram_presets.rs`, `coherence.rs` (directory), `noc.rs` (interconnect and L3 slices), `xbar.rs` (the GPU crossbar), `calendar.rs` (reservation calendars) |
| `gpu/` | The GPU: ISA, assembler, compute-unit timing model, 16-bit floats and the matrix unit, L2 slices and crossbar (`noc.rs`), streams and launch plans, OpenCL and SPIR-V front end, statistics and kernel profile |
| `hetero.rs` | Heterogeneous mode: a CPU program drives a simulated GPU on the same clock and DRAM |
| `energy.rs` | The energy and power model, computed from activity counters after a run |
| `stats.rs` | `SimStats` and the text report; `meta.rs` the provenance block of every result |
| `pipeview.rs` | Per-instruction stage timelines and Kanata export |
| `par.rs` | Host-parallel helpers whose results do not depend on the thread count |
| `examples.rs` | Finds the bundled examples so programs can be run by name |

Build the API documentation of the crate with `python3 docs/tools/build_api.py` (see the [API reference](api.html)).

## The simulation loop

`Simulation::new_io` in `sim.rs` builds a machine from a `SimConfig`:

1. `cfg.validate()` checks every parameter and reports all problems at once.
2. A `MemSystem` is created with the DRAM, then the caches are added bottom-up as nodes: the shared L3 (if any), then per core an L2 (if any) and the L1I and L1D, each pointing at the next level.
3. For every hardware thread, the program is loaded into its own `GuestMemory` and a frontend is created (`RiscvFrontend` or `X86Frontend`, with the program's arguments, environment, standard input and guest files). Each frontend is wrapped in a `ThreadCtx`. With `sim.multithreaded` there is one process instead, whose threads share one `GuestMemory` and Linux environment (`threads.rs`).
4. One core model per core is created: `OooCore` (one thread) or `InOrderCore` (several threads), wrapped in the private `Core` enum.

`Simulation::step(max_cycles)` is the main loop. Each iteration handles one cycle `now`:

- `mem.advance(now)` tells the memory system that no future request will be made before `now`, so its calendars can forget the past.
- Each core whose wake-up cycle has come is ticked: `core.tick(now, &mut mem)` advances its pipeline by one cycle and returns whether it did anything. An idle core reports `next_event(now)`, the next cycle at which it can make progress, and is not ticked until then; the cycles it skips are accounted later with `skip_idle`, exactly as idle ticks would have been. `set_idle_skip(false)` turns skipping off, and the tests check that both give identical statistics.
- Errors raised by a frontend (an illegal instruction, an unsupported system call in strict mode) stop the run with a message naming the instruction.
- Samples are taken every `sim.sample_interval` cycles; the run stops at `sim.max_cycles`, `sim.max_insts`, or when no instruction commits for `sim.deadlock_cycles`.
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

Because the stream is the correct path, the timing models never undo architectural state. A branch misprediction is charged as fetch blocked until the branch resolves plus a redirect penalty. `tests/microop_contract.rs` runs every frontend over the bundled programs and checks the invariants the models rely on, so a new instruction that emits a malformed micro-op fails there.

System calls go to `LinuxEnv` in `syscall.rs`, which emulates Linux in user mode with the asm-generic numbering (x86-64 maps its numbers onto it). Time comes from the retired instruction count, randomness from a fixed seed, and the only files a program can open are snapshots taken before the run (`--file`, `--mount`).

## Core models

`ThreadCtx` (`cpu/mod.rs`) is the bridge between a frontend and a core. It pulls micro-ops from the frontend on demand (`peek`, `pop`) and lets the core push squashed micro-ops back (`replay`) so they are fetched again exactly, which is how the out-of-order core re-executes loads after a memory-order violation.

**In-order** (`cpu/inorder.rs`, presets `inorder-scalar`, `inorder-dual`, `simpipe-mt`): the original simpipe pipeline. Several hardware threads share a fetch port under a thread policy (round robin, event, coarse-grained or ICOUNT); issue is in order, optionally superscalar, with a per-register scoreboard, an optional bypass network and functional-unit structural hazards; branches resolve at a configurable stage.

**Out-of-order** (`cpu/ooo.rs`, presets `ooo-small` to `ooo-large` and `ideal`): fetch with a two-level BTB and the branch predictors, a fixed-latency decode pipe, rename and dispatch into the reorder buffer (ROB), a unified issue queue and load/store queues with physical-register limits, oldest-first issue to functional-unit pools, memory disambiguation (conservative, store sets or oracle) with store-to-load forwarding, and in-order commit with a store buffer. The module comment lists its simplifications. The ROB is a power-of-two ring and wake-up is event-driven, so the cost per cycle does not grow with the window size.

Both models share the branch unit (`bpred/`), the functional-unit tables (`FuTable`, built from the `fus` pools of the configuration) and the pipeline recorder (`pipeview.rs`), which feeds the GUI's pipeline view and the Kanata export.

## The memory system

There are two separate memories:

- `GuestMemory` (`mem/guest.rs`) holds the program's data. It is functional only: sparse pages allocated on first write, a small software TLB, the address-space layout and the optional protections (`sim.strict_memory`, `sim.max_guest_mem_mb`).
- `MemSystem` (`mem/cache.rs`) is the timing model. It holds no data, only tags and timing state. `access(node, addr, kind, pc, now)` returns the cycle the data is ready.

The caches are nodes in a vector, each pointing at the next level, with DRAM at the bottom. A cache models its sets and replacement policy, MSHRs (a miss waits for a free MSHR, a later miss to the same line merges), port bandwidth, write-back of dirty victims and prefetchers. Because requests can arrive out of time order (a miss that waited for an MSHR is booked later than a younger hit), ports, banks and buses are booked in reservation calendars (`mem/calendar.rs`). In a multithreaded run on several cores, a MESI or MOESI directory (`mem/coherence.rs`) keeps the cores' private caches coherent; it decides only timing, since `GuestMemory` holds the single copy of every value. `mem/noc.rs` models the crossbar, ring or mesh between the cores and the address-interleaved L3 slices.

The DRAM controller (`mem/dram.rs`) books *row epochs* per bank (activate, the column commands served while the row is open, precharge) and places each request against them, which yields FR-FCFS scheduling with a starvation cap, open, closed and timeout page policies, refresh, write draining and the main timing constraints (tRCD, tRP, tRAS, tCCD, tRRD, tFAW, tWTR, tRTW) without a cycle-by-cycle queue. A conventional cycle-by-cycle controller in `mem/dram_ref.rs`, compiled only for tests, checks that the two agree.

The GPU builds its own `MemSystem` from the same parts.

## The GPU

The GPU (`gpu/`) is an open, vendor-neutral design. It is organised in **Compute Units (CUs)**; a CU runs **Work-Groups (WGs)** of threads, split into **Sub-Groups (SGs)** that issue one instruction for all their lanes, and gives each WG a banked **local memory**. The code and the configuration keep their historical names: a CU is `Sm` in `gpu/sm.rs` and `num_sms` in the configuration, an SG is a warp (`warp_size`, `max_warps_per_sm`), a WG is a block (`max_blocks_per_sm`), and local memory is `shared_mem_per_sm` with `shared_banks`.

| File | Role |
|---|---|
| `gpu/isa.rs` | The SIMT instruction set: 32-bit registers, predicates, special registers |
| `gpu/asm.rs` | Assembler, control-flow analysis (automatic reconvergence points), printer |
| `gpu/opencl.rs`, `gpu/spirv.rs` | OpenCL C is compiled to SPIR-V by an external open-source clang, then translated to the SIMT ISA |
| `gpu/config.rs` | `GpuConfig` and the `edu-*` and `research-*` presets |
| `gpu/sm.rs` | The cycle-level CU model |
| `gpu/sm/models.rs`, `its.rs`, `mimd.rs` | The execution models: `simt` (reconvergence stack), `its` (one PC per lane) and `mimd` (one scalar context per thread) |
| `gpu/stats.rs` | `LaunchStats`, stall breakdown, timeline |
| `gpu/mod.rs` | The `Gpu` facade: allocation, buffers, `launch` and step-by-step `begin_launch` |

SGs issue in order, so an instruction executes functionally when it issues; its timing is tracked with a per-SG register scoreboard and per-scheduler ALU, SFU and load/store pipelines. Local memory accesses pay for bank conflicts. Global accesses are coalesced into sectors and go through the CU's L1, the L2 (one cache, or address-interleaved slices behind a crossbar) and DRAM. As on the CPU, cycles in which no CU can make progress are skipped in one step.

Large GPUs simulate their CUs on several host threads (`host_threads`). Each CU computes its cycle independently; the functional effect and the timing of its global memory instructions are deferred and applied after the cycle, CU by CU in index order, which is exactly the order of a sequential simulation. `tests/determinism.rs` checks that the thread count never changes a result.

## Statistics and results

A CPU run produces a `SimStats` (`stats.rs`): totals, one `CoreStats` per core (IPC, top-down slots, dispatch stalls, branch prediction, operation mix, functional-unit and structure activity), one `NamedCacheStats` per cache, `DramStats`, interval samples and an optional per-PC profile. A GPU launch produces a `LaunchStats` (`gpu/stats.rs`). Both are plain serde structures:

- `--json` and Python's `Stats` are their JSON form; `SimStats::flat()` flattens them into `key -> number` pairs for sweeps and data frames;
- `SimStats::report()` and `LaunchStats::summary()` render the text reports;
- every result carries `meta` (`meta.rs`): the simulator version and source revision, the complete configuration and SHA-256 digests of the configuration and the programs, with nothing host-specific.

New fields carry `#[serde(default)]` so result files written by older versions still load.

## The three front ends

**Command line** (`simpipe-cli/src/main.rs`): a clap `Cmd` enum with one variant per subcommand (`run`, `exec`, `sweep`, `checkpoint`, `simpoint`, `trace`, `asm`, `disasm`, `gpu`, `opencl`, `presets`, `config`, `completions`, `manpage`). Shared options such as `-p`, `-c` and `-s key=value` build a `SimConfig`; the rest calls `Simulation` or `Gpu`.

**Python** (`simpipe-py/src/lib.rs` and `src_py/simpipe/`): the extension module `simpipe._core` exposes the classes `Simulation`, `Kernel`, `Gpu` and `GpuLaunch` and a few functions. Configurations cross the boundary as JSON text, so the Python `Config` class edits the same tree as the CLI. Long calls release the interpreter lock (`py.detach`), which lets sweeps run on several threads. The Python modules add the convenient API (`run`, `sweep`, `Config`, `Stats`, `gpu.Device`).

**Desktop app** (`simpipe-ui/src/`): `app.rs` holds the state, layout and command routing; the views are in `views.rs` (CPU), `gpu_view.rs`, `pipeline.rs`, `sweep.rs` and `arch/` (the architecture heat map). The UI never touches a `Simulation`: `worker.rs` runs it on a background thread, receives `Cmd` messages and sends back `Event`s with `Snapshot`s (statistics, pipeline records, registers, output). `config_editor.rs` draws any configuration tree generically. `shots.rs` implements the screenshot and video modes used for the documentation.

## Rules for every change

- Results stay deterministic: no host time, host randomness or iteration over hash maps in anything that affects simulated time or results; parallel work merges in a fixed order.
- Functional execution stays exact: a timing change must never change a program's output, exit code or instruction count.
- Defaults keep existing results unchanged, unless the change is a correctness fix (say so, and update the tests and documentation).
- New behaviour has tests, with closed-form or first-principles expectations where possible (see `tests/timing_validation.rs`).
- Configuration errors are reported with the dotted path of the parameter, never silently clamped.

[CONTRIBUTING.md](https://github.com/leondavi/simpipe/blob/master/CONTRIBUTING.md) lists the commands that check all of this before a pull request.

## How to add things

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

1. Add the field to the statistics structure (`CoreStats`, `CacheStats`, `DramStats`, `SimStats` or `LaunchStats`) with `#[serde(default)]`.
2. Count it in the model; derived values (rates, averages) are computed in the structure's `finalize` or where the totals are summed, so they stay right when cores or launches are merged.
3. Show it where it helps: the text report (`SimStats::report`, `LaunchStats::summary`), an accessor of Python's `Stats` (`src_py/simpipe/stats.py`), a GUI view.
4. Test it with an expectation you can derive by hand, and describe it in [Understanding results](results.html).

### A GUI view

1. Add a variant to `Tab` in `simpipe-ui/src/app.rs`, its `label`, and place it in `Tab::CPU` or `Tab::GPU`.
2. Route it in the tab `match` of `App` (next to `Tab::Console => self.console_tab(ui)`) and implement the view as an `App` method in `views.rs` (CPU) or `gpu_view.rs` (GPU).
3. If it needs data the UI does not have yet, add it to `Snapshot` in `worker.rs` and fill it in on the worker thread: the UI thread never calls the engine.
4. Check it with the screenshot mode, which captures every tab: `SIMPIPE_UI_SHOTS=/tmp/shots cargo run --release -p simpipe-ui` (see the [GUI tour](gui.html)), and document it there.

## Where the tests are

| Tests | What they check |
|---|---|
| `src_rs/simpipe-core/tests/timing_validation.rs` | Core, cache and DRAM timing against closed-form results |
| `tests/determinism.rs` | Host thread counts and idle-cycle skipping never change results |
| `tests/microop_contract.rs` | The frontend-to-model contract on every bundled program |
| `tests/elf_programs.rs`, `isa/x86/tests.rs` | Compiled C programs (libc, floating point, file access) give their expected output and exit codes |
| `gpu/tests.rs`, `gpu/timing_tests.rs`, `gpu/opencl_tests.rs` | GPU functional results, timing and the OpenCL front end (the latter need a SPIR-V clang, see `SIMPIPE_CLANG`) |
| `src_rs/simpipe-cli/tests/cli.rs` | The command line end to end |
| `tests/python/test_api.py` | The Python package |

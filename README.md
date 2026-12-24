<div align="center">

<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/img/logo-dark.svg">
    <img alt="simpipe" src="docs/assets/img/logo-light.svg" width="330">
  </picture>
</h1>

**Cycle-level simulation for CPU and GPU research.**

A fast, flexible and accurate micro-architecture simulator with a Rust engine,
a Python API and a native GUI. It runs unmodified RISC-V and x86-64 binaries and
includes an open SIMT GPU for research and teaching.

[![CI](https://github.com/leondavi/simpipe/actions/workflows/ci.yml/badge.svg)](https://github.com/leondavi/simpipe/actions/workflows/ci.yml)
[![License: GPL v3](https://img.shields.io/badge/license-GPL--3.0--or--later-blue.svg)](LICENSE)
![Rust](https://img.shields.io/badge/engine-Rust-orange.svg)
![Python](https://img.shields.io/badge/python-3.9%2B-3776AB.svg)
![ISAs](https://img.shields.io/badge/ISAs-RISC--V%20%7C%20x86--64%20%7C%20SIMT-success.svg)

[Website and demo video](https://leondavi.github.io/simpipe) ·
[Install](#install) ·
[Quick start](#quick-start) ·
[Documentation](#documentation) ·
[Cite simpipe](#citing-simpipe)

<img src="docs/assets/screenshots/02-cpu-pipeline.png" alt="simpipe GUI: pipeline view of an out-of-order core running a benchmark" width="900">

</div>

---

## Why simpipe

Architecture simulators are usually either fast but abstract, or accurate but
slow and hard to set up. simpipe aims to be all three: fast, accurate and easy
to use. It also lets you see exactly what the machine is doing.

- **Execution-driven, no setup.** Run unmodified static Linux binaries (RISC-V
  RV64GCV or x86-64), hand-written assembly, or the bundled CoreMark,
  Dhrystone and Embench-IoT programs. gem5, full-system images and trace
  generation are not needed.
- **Accurate by construction.** Functional execution is exact, so program
  output and instruction counts are bit-identical under every configuration
  (programs that read the clock see the simulated time of each configuration).
  The timing models are validated against throughput derived by hand from
  each configuration, and were checked by independent accuracy reviews.
- **Fast.** On one Apple M4 core the Rust engine does about 120–150 MIPS
  functional on RISC-V (50–60 on x86-64) and 6–12 MIPS for a detailed 4-wide
  out-of-order core. SMARTS sampling estimates long runs to within about 1%
  in a fraction of the time.
- **Built for insight.**
  - Top-down slot accounting and per-instruction cycle profiles.
  - A Konata-compatible pipeline view.
  - Cache, DRAM and branch-predictor statistics, plus time series.
- **Three interfaces.** A CLI for batch work, a Python package for notebooks
  and design-space exploration, and a desktop GUI for teaching and debugging.
- **CPU and GPU.** An open SIMT GPU in the style of contemporary GPUs, with
  its own ISA, automatic reconvergence, Sub-Group (SG) schedulers, coalescing,
  bank conflicts and occupancy limits, documented for students.

### Who it is for

| | |
|---|---|
| **Researchers** | Explore branch predictors, memory dependence prediction, cache and prefetcher policies, DRAM timing, core width and window sizes, or GPU schedulers. Parallel sweeps from Python, JSON statistics, reproducible results. |
| **Instructors** | Show hazards, forwarding, ILP, speculation, memory-level parallelism and SIMT divergence on real code, live in the GUI. The presets range from a classic 5-stage-style pipeline to a modern 8-wide core. |
| **Students** | Write a few lines of RISC-V assembly, run them on different machines, and watch every instruction move through the pipeline. |

## Install

One command, on macOS (Apple silicon or Intel) and on Linux (x86-64 or
ARM64):

```bash
curl -fsSL https://leondavi.github.io/simpipe/install.sh | sh
```

On Windows (x86-64), in PowerShell:

```powershell
irm https://leondavi.github.io/simpipe/install.ps1 | iex
```

That's it. Now run a benchmark and open the app:

```bash
simpipe run coremark      # CoreMark on a 4-wide out-of-order core
simpipe-ui                # the desktop app (on macOS: open -a simpipe)
```

The scripts download the latest release and install it:

- macOS: `simpipe.app` in Applications plus the `simpipe` command;
- Debian, Ubuntu and their derivatives: the `.deb` package, through apt;
- other Linux distributions (Fedora, Arch, openSUSE, ...): the portable
  tarball, into `~/.local` (or `/usr/local` when run as root or with sudo);
- Windows: `simpipe.exe`, `simpipe-ui.exe` and the examples in
  `%LOCALAPPDATA%\simpipe`, added to your PATH and the Start menu, with no
  administrator rights needed.

They may ask for your password once (not on Windows). Read
[install.sh](docs/install.sh) or [install.ps1](docs/install.ps1) first if you
like. The packages include the manual page (`man simpipe`) and completions
for bash, zsh and fish (`simpipe completions <shell>` prints them, also for
PowerShell).

<details>
<summary><b>Download an installer yourself</b></summary>

From the [latest release](https://github.com/leondavi/simpipe/releases/latest):

| System | File | What you get |
|---|---|---|
| macOS 11+ (Apple silicon and Intel) | `simpipe-<version>-macos-universal.dmg` | `simpipe.app`: drag it into Applications |
| | `simpipe-<version>-macos-universal.pkg` | the app, plus the `simpipe` command in `/usr/local/bin` |
| Debian 12+, Ubuntu 22.04+ | `simpipe_<version>-1_amd64.deb` / `_arm64.deb` | `simpipe` and `simpipe-ui`, a menu entry, and the examples in `/usr/share/simpipe/examples` |
| Other Linux (glibc 2.35+) | `simpipe-<version>-linux-x86_64.tar.gz` / `-linux-aarch64.tar.gz` | the same files in a `bin/` and `share/` layout: `tar -xzf simpipe-*.tar.gz -C ~/.local --strip-components=1` |
| Windows 10+ (x86-64) | `simpipe-<version>-windows-x86_64.zip` | `simpipe.exe`, `simpipe-ui.exe` and the examples: unzip anywhere and run |

On Debian or Ubuntu: `sudo apt install ./simpipe_<version>-1_amd64.deb`. On
macOS, a downloaded app or installer is not notarized, so macOS blocks it the
first time: open it once, then click **Open Anyway** in System Settings ›
Privacy & Security (on macOS 14 and older, Control-click it and choose
**Open**). On Windows, SmartScreen may warn about the unsigned programs from
a downloaded zip: click **More info**, then **Run anyway**. The one-line
installers above avoid these steps.
</details>

**Python:** `pip install simpipe -f https://github.com/leondavi/simpipe/releases/expanded_assets/v0.1.4`
(Python 3.9+, Linux x86-64/ARM64, macOS and Windows x86-64).

To change simpipe, or on other systems: [build from source](#build-from-source).

## Quick start

After installing, `simpipe` knows the bundled benchmarks by name
(`coremark`, `dhrystone`, 17 Embench-IoT programs; `x86/coremark` for the
x86-64 builds) and the bundled GPU kernels (`vector_add.simt`):

```bash
# The same program on a simple in-order core and on a wide out-of-order core
simpipe run coremark -p inorder-scalar
simpipe run coremark -p ooo-large

# The x86-64 build, and any parameter overridden from the command line
simpipe run x86/coremark -p ooo-medium -s ooo.rob_size=256

# A GPU kernel on the open SIMT GPU
simpipe gpu vector_add.simt --grid 4 --block 256 \
    --buffer f32:1024:iota --buffer f32:1024:ones --buffer f32:1024:zero --scalar 1024

simpipe presets          # every machine preset
simpipe run my_prog.elf  # your own statically linked RISC-V or x86-64 program
```

Python:

```python
import simpipe as sp

for preset in ["inorder-scalar", "inorder-dual", "ooo-small", "ooo-medium", "ooo-large"]:
    st = sp.run("examples/bin/riscv/embench-crc32", preset)   # a path to any program
    print(f"{preset:15} IPC {st.ipc:5.2f}   branch MPKI {st.core.branch_mpki:5.2f}")
```

## Highlights

| Area | What you get |
|---|---|
| **Out-of-order core** | Fetch blocks and taken-branch limits, BTB/RAS/indirect prediction, decode redirects, rename with physical-register pressure, ROB, unified scheduler with event-driven wakeup, functional-unit pools, LSQ with store-set memory-dependence prediction, store-to-load forwarding, violation squash and exact replay, store buffer, optional wrong-path execution (`ooo.wrong_path`) with exact state restore |
| **In-order core** | The original simpipe design, extended: fine-grained multithreading (RR, EVENT, COARSE, ICOUNT), per-register scoreboard, optional bypassing, superscalar issue, configurable depth and branch resolution |
| **Branch prediction** | TAGE, TAGE-SC-L, hashed perceptron, tournament, gshare, bimodal, static and perfect; set-associative BTB, return-address stack, path-table or ITTAGE indirect predictor; predictors plug in through a trait and a one-line registry |
| **Memory** | Multi-level caches (LRU, tree-PLRU, SRRIP, DRRIP, SHiP, random), MSHRs with hit-under-miss, next-line, stride, stream and best-offset prefetchers with late-prefetch accounting, write-allocate, write-validate or no-allocate policies, private L1/L2 and shared L3 |
| **Multi-core** | Multithreaded (pthreads) programs as one process on many cores (`--multithreaded`): `clone` threads, futexes and deterministic scheduling; MESI/MOESI directory coherence with cache-to-cache transfers, invalidations and true/false-sharing detection; crossbar, ring or mesh interconnect with address-interleaved L3 slices |
| **DRAM** | FR-FCFS-Cap controller with tCAS, tRCD, tRP, tRAS, tRRD, tFAW, tCCD, tWTR/tRTW and refresh, bank groups (tCCD_L, tRRD_L, tWTR_L); timings at the DRAM clock, so they follow the core clock; DDR4-3200, DDR5-4800/6400, LPDDR5-6400 and HBM2E presets; open, closed or timeout page policy; linear, bank-hash or wide address mapping; per-channel bus bandwidth and write queue; validated against a cycle-by-cycle reference controller |
| **ISAs** | RISC-V RV64GC + the V vector extension 1.0 (VLEN 128 to 1024, beat-based vector unit timing) + Zba, Zbb, Zbs, Zbc, Zicond, Zfh, Zvfh, Zicbom, Zicboz, Zicbop, Zihintpause, Zcb (built-in assembler for the 32-bit encodings, disassembler for all, compressed included); x86-64 integer + SSE/SSE2 + x87 with micro-op cracking, a stack engine and macro-fusion; the open SIMT GPU ISA; legacy gem5 traces |
| **GPU** | Compute Units (CUs) with LRR, GTO or two-level Sub-Group (SG) schedulers, scoreboards, ALU/SFU/LDST pipelines, sectored caches, coalescing, local-memory bank conflicts, L2 atomics, barriers, occupancy-driven Work-Group (WG) dispatch; packed FP16/BF16 arithmetic and a matrix unit; optional L2 slices behind a crossbar; streams with timed host-device copies and concurrent kernels; a GPU driven by a simulated CPU program in the same run; OpenCL terms throughout (work-group = WG, sub-group = SG, work-item = thread, `__local` = local memory) |
| **Analysis** | Top-down breakdown (level 2: memory by cache level, front-end latency and bandwidth), dispatch-stall reasons, ROB/IQ occupancy, per-PC profiles (cycles, stall causes, cache misses, mispredictions, load latency), time series, Kanata logs for [Konata](https://github.com/shioyadan/Konata), JSON statistics, first-order energy and power estimates (`energy.*`), a GPU kernel profile with a roofline summary |
| **Methodology** | Deterministic Linux user-mode emulation with an in-memory guest file system (`--file`, `--mount` inputs, `--out-dir` for what the program writes), warm-up, fast-forward, region-of-interest markers, SMARTS statistical sampling with confidence intervals, checkpoints and SimPoint (basic-block vectors, weighted simulation points), multi-core multi-programmed runs |

## Example programs

These programs work straight away, with no compiler needed.

| Location | Contents |
|---|---|
| [`examples/bin/riscv`](examples/bin/riscv), [`examples/bin/x86`](examples/bin/x86) | Prebuilt CoreMark, Dhrystone 2.1 and 17 Embench-IoT benchmarks for both ISAs. Every program checks its own result; see [`examples/third_party`](examples/third_party/README.md) for sources and licenses. |
| [`examples/multicore`](examples/multicore) | Six pthreads programs, prebuilt as `mt-*` for both ISAs: parallel sum, mutex counter, barrier stencil, producer/consumer, false sharing and ping-pong |
| [`examples/riscv`](examples/riscv) | Assembly teaching demos: `dep_chain.s` (ILP), `branchy.s` (prediction), `pointer_chase.s` (memory latency), `mlp.s` (memory-level parallelism), `store_forward.s` (memory disambiguation), `vadd.s` (a RISC-V vector loop), `hello.s`; plus C programs and a build script |
| [`examples/x86`](examples/x86) | Freestanding and libc x86-64 C programs |
| [`examples/gpu`](examples/gpu) | Ten commented SIMT kernels (vector add, SAXPY, reductions, naive, tiled and matrix-unit matmul, atomics, divergence, SG shuffles, message passing), OpenCL kernels, stream launch plans and the ISA reference |
| [`examples/configs`](examples/configs) | Configuration files: a big core, a teaching pipeline, a 4-thread barrel processor |
| [`examples/python`](examples/python) | Quick start, parallel ROB-size sweep, GPU scheduler comparison, GPU execution models (SIMT / ITS / MIMD), legacy regression |

## Using simpipe

### Command line

```text
simpipe run <program|bundled name> [-p preset] [-c config.toml] [-s key=value]... [--json stats.json]
                      [--kanata pipeline.log] [--profile N] [--warmup N] [--max-insts N]
                      [--sample UNIT:INTERVAL] [-- program args...]
simpipe sweep <program>... [--param ooo.rob_size=64,128,256] [--param bpred.kind=gshare,tage] [-j N]
                                             no --param: one run per program (a batch)
simpipe exec <program>                       functional only, reports MIPS
simpipe gpu kernel.simt --grid 64 --block 256 --buffer f32:16384:iota --scalar 2.0 [-t N]
                      [-m simt|its|mimd|all]
simpipe checkpoint <program> --at N|roi -o f.ckpt   simpipe run f.ckpt continues it under any preset
simpipe simpoint <dir> [-p preset]           simulate SimPoint checkpoints, weighted CPI
simpipe trace <csv|dir>                      legacy simpipe v1 / gem5 traces
simpipe asm prog.s | simpipe disasm prog.elf --addr main
simpipe presets | simpipe config ooo-medium --toml
```

### Python

```python
import simpipe as sp

cfg = sp.Config.preset("ooo-medium")
cfg["ooo.rob_size"] = 256                     # dotted paths, validated by the engine
cfg["mem.l1d.prefetcher"] = {"kind": "stride", "degree": 4, "table": 64}

sim = sp.Simulator("examples/bin/riscv/coremark", cfg, sim__pipeview_capacity=2000)
stats = sim.run()
print(stats.ipc, stats.topdown(), stats.cache("l2").miss_rate)
sim.kanata("coremark.kanata")                 # open in Konata

# Parallel design-space exploration (the engine releases the GIL)
rows = sp.sweep("examples/riscv/mlp.s", "ooo-medium",
                {"ooo.rob_size": [32, 64, 128, 256], "mem.l1d.mshrs": [4, 16]})
print(sp.table(rows, ["ooo.rob_size", "mem.l1d.mshrs", "ipc"]))

# Long programs: SMARTS sampling with a 95% confidence interval
s = sp.Simulator("examples/bin/riscv/coremark", "ooo-large").run_sampled(unit=10_000, interval=200_000)
print(s.ipc_estimate, "+/-", 100 * s.rel_error_95, "%")

# The GPU
from simpipe import gpu
dev = gpu.Device("edu-small", scheduler="gto")
x, y = dev.array([1.0] * 4096, "f32"), dev.zeros(4096, "f32")
st = dev.launch(gpu.Kernel.from_file("examples/gpu/saxpy.simt"), grid=16, block=256, args=[4096, 2.0, x, y])
print(st.cycles, st.ipc)
```

### Desktop GUI

`simpipe-ui` (or **simpipe** in Applications or the application menu) opens
the app. The welcome screen lists
the bundled programs and demos; one click loads a program and runs it at a
speed you can follow.

<p align="center">
  <img src="docs/assets/screenshots/00-home.png" alt="Welcome screen with demos and bundled benchmarks" width="49%">
  <img src="docs/assets/screenshots/01-cpu-dashboard.png" alt="Dashboard with KPIs, top-down breakdown and time series" width="49%">
</p>

The app has:

- a Konata-style pipeline view with stage colours and highlighted long-latency
  loads, squashes and mispredictions;
- live dashboards: IPC, top-down breakdown, cache and branch behaviour;
- disassembly with hot spots, registers, the memory hierarchy and the console;
- a configuration editor with explanations for each parameter, and
  interactive parameter sweeps;
- a GPU mode with a kernel editor, launch setup and a GPU dashboard.

`SIMPIPE_UI_SHOTS=<dir>` renders screenshots of every view, for papers and
slides.

### Configuration

A configuration is one tree (`model`, `cores`, `freq_ghz`, `ooo`, `inorder`,
`bpred`, `mem`, `sim`, `vector`, `energy`, `gpu`). You can start from a preset
and override any field on the command line, in TOML/JSON files, from Python or
in the GUI.

| CPU preset | Description |
|---|---|
| `inorder-scalar` | Scalar in-order pipeline, bimodal predictor |
| `inorder-dual` | Dual-issue in-order core, gshare (embedded application class) |
| `simpipe-mt` | The original simpipe: 4-thread barrel processor, EVENT policy |
| `ooo-small` | 2-wide out-of-order, 64-entry ROB |
| `ooo-medium` | 4-wide out-of-order, 192-entry ROB, TAGE (mobile performance class) |
| `ooo-large` | 8-wide fetch, 6-wide rename, 512-entry ROB (modern big core) |
| `ideal` | Very wide core with perfect caches and prediction, for limit studies |

The GPU presets are `edu-tiny`, `edu-small`, `research-medium` and
`research-large`. To see every parameter:

```bash
simpipe config ooo-medium --toml                       # every parameter
simpipe run prog -p ooo-medium -s ooo.rob_size=256 -s mem.l3=null -s bpred.kind=gshare
```

## How it works

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/figures/how-it-works-dark.svg">
    <img alt="How simpipe works: programs (RISC-V or x86-64 ELF, assembly, gem5 traces) enter functional frontends that execute them exactly and stream correct-path micro-ops to in-order multithreaded or out-of-order timing models with branch prediction, backed by an L1, L2, L3 and DRAM memory hierarchy. A separate GPU path runs SIMT assembly or OpenCL kernels on compute units (SIMT, ITS or MIMD) with their own memory. Both produce deterministic statistics, pipeline views and results for the CLI, Python API and GUI." src="docs/assets/figures/how-it-works-light.svg" width="100%">
  </picture>
</p>

simpipe is **functional-first**. An ISA frontend executes the program exactly
and streams correct-path micro-ops; the timing models decide when everything
happens. Architectural results are therefore never affected by the
micro-architecture. By default mispredictions are charged by blocking fetch
until the branch resolves, plus the redirect penalty; `ooo.wrong_path = true`
fetches and executes the wrong path and then restores the exact state.
Memory-order violations squash and replay the affected micro-ops exactly.

The engine is fast because:

- decoded instructions are cached together with micro-op templates;
- the ROB is a ring buffer with event-driven wakeup and an age-ordered ready
  bitmap;
- the load/store queues are indexed by address;
- TAGE histories are folded incrementally;
- idle cycles are skipped per core, with statistics replicated exactly;
- resource calendars (cache ports, DRAM banks and buses) and MSHRs answer
  queries in logarithmic time, however long the backlog;
- steady state allocates nothing.

## Performance and parallelism

Results never depend on how many host threads are used: every statistic is
bit-identical for any thread count, and the test suite checks it.

| What | How | Parallelism |
|---|---|---|
| Design-space sweeps and batches | `simpipe sweep a.elf b.elf --param k=v1,v2 -j N` | one simulation per thread; `-j` defaults to all cores |
| Python sweeps | `sp.sweep(..., jobs=N)` | thread pool; `run`, `step`, `run_sampled` and GPU `launch` release the GIL |
| One GPU launch | `simpipe gpu ... -t N`, `-s host_threads=N`, `GpuConfig.host_threads` | CUs simulated in parallel every cycle; `0` (default) uses 2-4 threads on GPUs with 16+ CUs, `1` is sequential |
| One CPU simulation | | single host thread (see below) |

How the GPU stays exact: during a cycle a CU only touches its own state.
Global loads, stores and atomics are recorded, and after the cycle they are
applied CU by CU in issue order (functional effect, then L1/L2/DRAM timing),
which is the order a sequential simulation uses. Each host thread keeps the
same CUs for cache locality and takes over unfinished CUs from slower
threads.

What does not run in parallel, and why:

- **A multi-core CPU simulation** stays on one host thread. Its cores share
  the L3 and DRAM, and the result of every shared access depends on the
  accesses made before it in simulated order. Exact parallel cores would need
  a conservative scheme: each core runs ahead freely between accesses to the
  shared levels and waits at each such access until every other core has
  passed that cycle, with global stop conditions (`--max-insts`, sampling,
  deadlock detection) bounding how far a core may run ahead. Idle cores do
  skip their idle cycles independently, which already makes multi-core runs
  about twice as fast as before.
- **SMARTS sampling windows** depend on each other: every window starts from
  the cache and predictor state left by the previous window and the
  functional warming that follows it. Run independent sampled simulations in
  parallel with `sweep` instead.

Measured speedups (Apple M4, 4 performance + 6 efficiency cores, on a shared
machine; wall time, best of 5). "Before" is the engine before the speed work,
measured at the time; "now" is the current engine, re-measured with the same
commands. The current engine also models more (the FR-FCFS DRAM controller
with refresh, the calibrated cores), so the gains are net of that extra work:

| Workload | Before | Now | Speedup |
|---|---:|---:|---:|
| CoreMark RV64, `ooo-medium` | 0.59 s | 0.37 s | 1.6x |
| CoreMark RV64, `inorder-dual` | 0.76 s | 0.26 s | 2.9x |
| CoreMark x86-64, `ooo-medium` | 0.63 s | 0.41 s | 1.5x |
| `mlp.s` (memory-level parallelism), `ooo-medium` | 0.62 s | 0.041 s | 15x |
| `pointer_chase.s`, `ooo-medium` | 0.56 s | 0.039 s | 14x |
| CoreMark RV64, 4 cores `ooo-medium` | 2.75 s | 1.56 s | 1.8x |
| CoreMark RV64, 4 cores `inorder-dual` | 3.60 s | 1.17 s | 3.1x |
| CoreMark RV64, 3.5M-instruction warm-up | 0.23 s | 0.12 s | 1.9x |
| GPU reduction, 512K elements, `research-large` | 4.76 s | 0.16 s | 30x |
| GPU `vector_add`, 1M elements, `edu-small` | 3.41 s | 0.34 s | 10x |
| GPU `matmul_tiled` 256x256, `research-large` | 1.04 s | 0.50 s | 2.1x |

Host threads for one GPU launch (same machine): `matmul_tiled` on
`research-medium` (16 CUs) 1.43 s with 1 thread, 0.86 s with 2; on
`research-large` (80 CUs) 1.18 s with 1 thread, 0.47 s with 4. Beyond about
4 threads the sequential part (memory system, WG dispatch) dominates, and
the extra threads land on efficiency cores: 8 threads take 0.74 s.
A sweep of 16 runs (CoreMark, Dhrystone, `embench-wikisort` and
`embench-crc32` for RISC-V, each at 4 ROB sizes) takes 4.5 s with `-j 1`,
2.4 s with `-j 2`, 1.5 s with `-j 4` and 1.1 s with `-j 8`.

`scripts/bench.sh [path/to/simpipe]` prints host time and simulation rate
(KIPS, MIPS or SG instructions per second) for a fixed set of CPU and GPU
workloads, to track speed across versions.

## Accuracy and validation

1. **Functional correctness.**
   - CoreMark, Dhrystone and 17 Embench-IoT programs pass their own
     self-checks on both ISAs. For CoreMark this means its CRCs match the
     reference values; its `Errors detected` line only reflects CoreMark's
     10-second minimum-runtime rule for official scores (see
     [`examples/third_party`](examples/third_party/README.md)).
   - Compiled C programs using musl libc produce byte-identical output to
     native runs.
   - Every timing configuration commits exactly the functional instruction
     count.
2. **Timing against first principles.**
   `src_rs/simpipe-core/tests/timing_validation.rs` checks the models against
   throughput derived by hand from each configuration. For example:

| Test | Expected | Result |
|---|---|---|
| Dependent ALU chain | 1 op/cycle | within 5% |
| Independent ops on small / medium / large OoO | fetch-block, width and ALU bound computed from the config | within 2% |
| Dependent `mul` / non-pipelined `div` chains | 1/3, 1/18 op/cycle | within 6–8% |
| Load-to-use chain | AGU + L1 latency | latency exact |
| In-order width, no-bypass chains, MT latency hiding | analytic | pass |
| Random vs perfect branch prediction | ~50% mispredicts; perfect ≥1.3× faster | pass |
| Store-to-load forwarding, store-set learning | forward every iteration; violations ≤4 | pass |
| DRAM latency, MLP, row-buffer locality | >80-cycle misses; 16 MSHRs ≫ 1; sequential ≫ conflicting | pass |
| SMARTS sampling | full-detail IPC | 0.2% error on the kernel suite |

The GPU suite checks:

- SIMD efficiency in closed form under divergence;
- bank conflicts of 0, 2 and 62 for strides 1, 2 and 32;
- coalescing: 4 sectors for a coalesced SG vs 32 for a strided one;
- DRAM traffic equal to the analytic minimum;
- atomic serialization;
- bit-exact kernel results.

To run everything:

```bash
cargo test --workspace --release && maturin develop && pytest
```

## Teaching with simpipe

Some ready-made lab ideas:

| Lab | Program | Try |
|---|---|---|
| Data hazards and forwarding | `examples/riscv/dep_chain.s` | `-c examples/configs/teaching_inorder.toml`, then `-s inorder.forwarding=true` |
| Instruction-level parallelism | `examples/riscv/dep_chain.s` | `inorder-scalar` vs `ooo-large`; open the Pipeline view |
| Branch prediction | `examples/riscv/branchy.s` | `-s bpred.kind=bimodal`, `tage`, `perfect` |
| Memory latency and prefetching | `examples/riscv/pointer_chase.s` | toggle `mem.l1d.prefetcher` |
| Memory-level parallelism | `examples/riscv/mlp.s` | sweep `ooo.rob_size` and `mem.l1d.mshrs` |
| Memory disambiguation | `examples/riscv/store_forward.s` | `ooo.mem_dep` = `store_sets` / `conservative` / `oracle` |
| Multithreading | any program | `simpipe-mt` with RR vs EVENT vs ICOUNT |
| SIMT divergence | `examples/gpu/divergence_demo.simt` | view the listing's reconvergence points; compare SIMD efficiency |
| GPU memory | `matmul_naive.simt` vs `matmul_tiled.simt` | global transactions and DRAM traffic |

## Documentation

- [Website and demo video](https://leondavi.github.io/simpipe)
- [GPU ISA and timing model](examples/gpu/README.md)
- [Bundled benchmarks](examples/third_party/README.md)
- [Python API](src_py/simpipe/__init__.py): module docstrings describe every
  function
- Rust API: `cargo doc -p simpipe-core --open`

### Building your own programs

Any static RV64GC or x86-64 Linux toolchain works. [zig](https://ziglang.org)
is the easiest option:

```bash
pip install ziglang
python -m ziglang cc -target riscv64-linux-musl -static -O2 -o prog prog.c
python -m ziglang cc -target x86_64-linux-musl  -static -O2 -o prog prog.c
```

To time only the region you care about, mark it with the ROI syscall (see
`examples/third_party/simpipe_roi.h`) and add `-s sim.roi_only=true`.

## How simpipe compares

simpipe complements established simulators rather than replacing them:

- **gem5** offers full-system simulation and broad ISA coverage, at much
  higher complexity and lower speed.
- **ChampSim** and **Sniper** are trace-driven or interval-based and suited to
  large studies.
- **GPGPU-Sim** and **Accel-Sim** model existing commercial GPUs in detail
  and run CUDA programs.

simpipe sits between them. It is execution-driven and cycle-level, but small,
fast and easy to modify. Its GPU is open and documented instead of
vendor-specific, which suits teaching and early-stage research. If you need
full-system effects (operating system, devices, virtual memory), use gem5.

## Build from source

For Windows, other Linux distributions, the newest changes, or to change
simpipe itself. You need Rust 1.87 or newer (1.96 for the desktop app;
install it with [rustup](https://rustup.rs)) and, for Python, Python 3.9 or
newer.

```bash
git clone https://github.com/leondavi/simpipe && cd simpipe
cargo build --release                                  # the CLI: target/release/simpipe
./target/release/simpipe run examples/bin/riscv/coremark -p ooo-medium
cargo run --release -p simpipe-ui                      # the desktop app
pip install maturin && maturin develop                 # the Python package
```

On Linux, the desktop app also needs `libxkbcommon-dev` (Debian and Ubuntu)
to build. `packaging/` builds the installers.

## Repository layout

```text
src_rs/
  simpipe-core/     Rust engine: ISA frontends, CPU/GPU timing models, memory, predictors
  simpipe-cli/      `simpipe` command-line tool
  simpipe-py/       PyO3 bindings (simpipe._core)
  simpipe-ui/       egui desktop application
src_py/
  simpipe/          Python package
  legacy/           the original simpipe v1 Python model, kept for reference
examples/           programs, benchmarks, GPU kernels, configs, Python scripts
docs/               project website (GitHub Pages)
data/               legacy gem5 trace samples
tests/python/       Python API tests
```

## Migrating from simpipe v1

The original Python model is kept in `src_py/legacy` and still runs. Its
parameters map onto the new in-order pipeline:

```python
from simpipe import legacy
stats = legacy.run("data/histtab_tid_0_ctr_0.csv", NUM_THREADS=4, ISSUE_POLICY="EVENT", NUM_STAGES=4)
rows = legacy.regression("data/histtab_tid_0_ctr_0.csv")      # the original RGR permutations
```

| v1 `Definitions.py` | simpipe 0.1 |
|---|---|
| `NUM_THREADS`, `NUM_STAGES`, `ISSUE_POLICY` | `inorder.threads`, `inorder.execute_stages`, `inorder.thread_policy` |
| `PREFETCH_DELAY`, `FETCH_SIZE`, `IQ_SIZE` | `inorder.fetch_delay`, `inorder.fetch_width`, `inorder.fetch_queue` |
| `FORWARD_EN`, `BP_EN`, `BTB_TABLE_SIZE` | `inorder.forwarding`, `inorder.branch_prediction`, `bpred.*` |

## Limitations

These are listed so results are interpreted correctly:

- **Wrong path:** by default wrong-path instructions are not executed: their
  cost is charged, but they do not touch the caches. `ooo.wrong_path = true`
  fetches and executes them on the out-of-order core (predictor tables are
  only read on the wrong path, and it stops at system calls).
- **Out-of-order core simplifications.** Each one makes the core somewhat
  optimistic. The figures are IPC changes on the bundled CoreMark,
  Dhrystone and Embench binaries (geometric mean, RISC-V) when the
  simplification is removed or approximated.
  - Consumers of a load wake exactly when its data arrives. There is no
    load-hit speculation and no replay after a miss. Adding 2 cycles to every
    L1D miss, a proxy for replay, costs under 0.2%.
  - A store issues only when both its address and its data are ready. There
    is no split into store-address and store-data micro-ops. An upper bound
    on the split (stores issue on the address alone) gains 1.7% on
    `ooo-medium` and 14% on `ooo-large`.
  - Branch prediction and fetch are coupled: there is no fetch target queue
    running ahead of fetch (the fetch buffer hides frontend bubbles) and no
    override bubble when the main direction predictor disagrees with a
    faster one. The BTB has two timing levels: a small level 0 redirects
    with no bubble and every other BTB hit costs `bpred.btb_bubble` cycles,
    so a core's slower third level is folded into the second.
  - Functional units are pools without issue ports; the integer and FP
    dividers are separate pools. Moving branches to a single branch unit
    (an arrangement of mobile performance-class cores) costs 1.1%.
  - A load may issue in the same cycle as the older store that it waits for.
- **Multi-core:** threads of a multithreaded program (`--multithreaded`)
  share memory, with a MESI or MOESI directory and an optional crossbar, ring
  or mesh interconnect, but functional execution is sequentially consistent
  in fetch order: coherence decides only timing, and there is no weaker memory
  model. The directory is unbounded, and context switches and system calls
  cost no operating-system time. Without `--multithreaded` each core runs its
  own copy of the program and nothing is shared.
- **x86-64:** no MMX, AVX or SSE3+ opcodes. The x87 FPU is modelled exactly
  except its transcendental instructions (`fsin`, `fcos`, `fsincos`, `fptan`,
  `fpatan`, `f2xm1`, `fyl2x`, `fyl2xp1`) and BCD loads/stores, so `long double`
  functions built on them (musl's `expl`, `logl`, `powl`, `atan2l`...) stop
  with an `Unsupported` error. Unmasked x87/SSE exceptions stop the simulation
  (signal delivery is not modelled). The decoder front end (uop cache, legacy
  decode limits) is simplified to fetch/decode width parameters; macro-fusion
  of a flag-setting instruction with a conditional branch is modelled at
  rename and commit.
- **Linux emulation:** each hardware thread runs its own copy of the
  program, or one multithreaded process runs its `clone` threads on every
  hardware context; creating processes (`fork`, `vfork`) is not supported.
  Signals are not delivered to handlers, and the file system lives in memory
  (`--file`/`--mount` in, `--out-dir` out; no links, no shared writable file
  mappings). Programs read simulated time: core cycles of the timing model,
  converted to nanoseconds at `freq_ghz`, plus the time slept; untimed phases
  count one cycle per instruction, and `simpipe exec` one nanosecond.
- **GPU:** instruction fetch is ideal, there is no constant cache, and it uses
  a classic SIMT stack by default (independent thread scheduling and MIMD are
  optional models). The L2 is one cache by default; `l2_slices` splits it into
  address-interleaved slices behind a crossbar (`xbar`) with per-port
  bandwidth and latency.

## Citing simpipe

simpipe is created, developed and maintained by **David Leon**. If simpipe helps your
research or teaching, please cite it. GitHub's "Cite this repository" button
uses [`CITATION.cff`](CITATION.cff) and produces APA and BibTeX.

> Leon, D., & Eni, Y. (2026). *simpipe: A Fast, Flexible and Accurate CPU/GPU
> Micro-architecture Simulator* (Version 0.1.4) [Computer software].
> https://github.com/leondavi/simpipe

```bibtex
@software{leon_simpipe_2026,
  author    = {Leon, David and Eni, Yossi},
  title     = {simpipe: A Fast, Flexible and Accurate {CPU/GPU} Micro-architecture Simulator},
  year      = {2026},
  version   = {0.1.4},
  url       = {https://github.com/leondavi/simpipe},
  license   = {GPL-3.0-or-later}
}
```

## Contributing

Issues and pull requests are welcome: new predictors, prefetchers, ISA
extensions, GPU features, validation tests and teaching material. Please run
`cargo fmt`, `cargo clippy --workspace -- -D warnings` and the test suites
before submitting.

## License and acknowledgements

simpipe is released under the GNU General Public License v3.0 or later
([LICENSE](LICENSE)).

- **Author, main developer and maintainer:** [David Leon](https://github.com/leondavi)
- **Co-author and credits:** [Yossi Eni](https://www.linkedin.com/in/yossi-eni-b2aa96133/)
  co-developed the original simpipe (v1) pipeline model, which this version
  grew out of.

The bundled benchmarks are third-party open-source software under their own
licenses:

- CoreMark by EEMBC (Apache-2.0 with EEMBC terms)
- Dhrystone 2.1 via riscv-tests (BSD-3-Clause)
- Embench-IoT (GPL-3.0-or-later)

See [`examples/third_party`](examples/third_party/README.md) for details.

---

<p align="center"><sub>Created, developed and maintained by <a href="https://github.com/leondavi">David Leon</a>.</sub></p>

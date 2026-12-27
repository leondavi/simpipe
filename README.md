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
[What's new](#whats-new-in-019) ·
[Documentation](#documentation) ·
[Cite simpipe](#citing-simpipe)

<img src="docs/assets/screenshots/02-cpu-pipeline.png" alt="simpipe GUI: pipeline view of an out-of-order core running a benchmark" width="900">

</div>

---

simpipe tells you how fast a program would run on a given machine, and why.
You give it a statically linked Linux binary, a few lines of RISC-V assembly
or a GPU kernel, and you pick a core or describe your own. simpipe then
simulates every clock cycle: instructions moving through the pipeline, loads
travelling through the caches to DRAM, branch predictors guessing ahead,
threads sharing cache lines, sub-groups waiting at a barrier. At the end, it
shows you where the time went.

**Try it in a minute.** Install it with the one-line command below, then run
`simpipe run coremark`. You'll get a full report for CoreMark on a 4-wide
out-of-order core, and `simpipe-ui` opens the desktop app where you can watch
programs run cycle by cycle.

## Install

Paste one line into a terminal. It downloads the latest release for your
system and installs the `simpipe` command, the desktop app and the bundled
programs. You don't need a compiler, Rust or Python.

**macOS and Linux**

```bash
curl -fsSL https://github.com/leondavi/simpipe/releases/latest/download/install.sh | sh
```

**Windows** (PowerShell)

```powershell
irm https://github.com/leondavi/simpipe/releases/latest/download/install.ps1 | iex
```

Prefer a regular setup program on Windows? Download
`simpipe-<version>-windows-x86_64-setup.exe` from the
[latest release](https://github.com/leondavi/simpipe/releases/latest) and
double-click it (see [Download an installer yourself](#download-an-installer-yourself)).

Now try it:

```bash
simpipe run coremark      # CoreMark on a 4-wide out-of-order core, with a full report
simpipe-ui                # the desktop app (on macOS you can also use: open -a simpipe)
```

Here is what the installer sets up:

| System | What you get |
|---|---|
| macOS 11+ (Apple silicon or Intel) | `simpipe.app` in Applications and the `simpipe` command |
| Debian 12+, Ubuntu 22.04+ and derivatives | the `.deb` package, installed through apt |
| Other Linux with glibc 2.35+ (Fedora, Arch, openSUSE, ...) | the portable tarball in `~/.local`, or `/usr/local` when run as root; `SIMPIPE_PREFIX=DIR` picks another folder |
| Windows 10+ (x86-64) | `simpipe.exe`, `simpipe-ui.exe` and the examples in `%LOCALAPPDATA%\simpipe`, on your PATH and in the Start menu, with no administrator rights; `$env:SIMPIPE_USE_SETUP=1` first makes it use the setup program instead |

On macOS and Linux it may ask for your password once. You're welcome to read
[install.sh](scripts/install.sh) or [install.ps1](scripts/install.ps1) first.
Every package also brings the manual page (`man simpipe`) and shell
completions for bash, zsh and fish. `simpipe completions <shell>` prints
them, for PowerShell too: add
`simpipe completions powershell | Out-String | Invoke-Expression` to your
`$PROFILE`. The [Windows notes](https://leondavi.github.io/simpipe/guide/faq.html#windows)
cover PATH, SmartScreen, file names and graphics drivers.

**Python mode (optional).** Architectures whose hardware components are
written in Python need a private Python environment for the command line and
the app. simpipe sets it up only when you ask: add `--with-python` to the
installer, turn on the *Python components* switch in the app's Settings, or run
`simpipe python enable` later. Everything else works without it.

```bash
curl -fsSL https://github.com/leondavi/simpipe/releases/latest/download/install.sh | sh -s -- --with-python
```

```powershell
$env:SIMPIPE_WITH_PYTHON = "1"; irm https://github.com/leondavi/simpipe/releases/latest/download/install.ps1 | iex
```

It needs Python 3.9+ on the machine and about 60 MB (`--torch` /
`SIMPIPE_WITH_TORCH=1` adds PyTorch). If it can't be set up, simpipe is still
installed. `install.sh --uninstall` and the Windows `uninstall.ps1` remove it
with simpipe; see [Python mode](https://leondavi.github.io/simpipe/guide/python-mode.html).

### Python

The Python package wraps the same engine (Python 3.9+, Linux x86-64/ARM64,
macOS and Windows x86-64):

```bash
pip install simpipe -f https://github.com/leondavi/simpipe/releases/expanded_assets/v0.1.9
```

For hardware components written in Python, add NumPy with the `components`
extra (or `torch` for PyTorch as well):

```bash
pip install "simpipe[components]==0.1.9" -f https://github.com/leondavi/simpipe/releases/expanded_assets/v0.1.9
```

### Download an installer yourself

If you'd rather click than pipe a script, every
[release](https://github.com/leondavi/simpipe/releases/latest) has these files:

| System | File | What you get |
|---|---|---|
| macOS 11+ (Apple silicon and Intel) | `simpipe-<version>-macos-universal.dmg` | `simpipe.app`: drag it into Applications |
| | `simpipe-<version>-macos-universal.pkg` | the app, plus the `simpipe` command in `/usr/local/bin` |
| Debian 12+, Ubuntu 22.04+ | `simpipe_<version>-1_amd64.deb` / `_arm64.deb` | `simpipe` and `simpipe-ui`, a menu entry, and the examples in `/usr/share/simpipe/examples` |
| Other Linux (glibc 2.35+) | `simpipe-<version>-linux-x86_64.tar.gz` / `-linux-aarch64.tar.gz` | the same files in a `bin/` and `share/` layout: `tar -xzf simpipe-*.tar.gz -C ~/.local --strip-components=1` |
| Windows 10+ (x86-64) | `simpipe-<version>-windows-x86_64-setup.exe` | the setup program: double-click it. It installs simpipe for you (no administrator rights) in `%LOCALAPPDATA%\Programs\simpipe`, or for all users in `C:\Program Files\simpipe`, puts it on your PATH and in the Start menu, optionally on the desktop, and lists it in Settings › Apps, where you uninstall it |
| | `simpipe-<version>-windows-x86_64.zip` | `simpipe.exe`, `simpipe-ui.exe` and the examples: unzip anywhere and run |

On Debian or Ubuntu, install the package with
`sudo apt install ./simpipe_<version>-1_amd64.deb`. Downloaded files take one
extra step the one-line installers avoid. On macOS the app is not notarized,
so macOS blocks it the first time: open it once, then click **Open Anyway** in
System Settings › Privacy & Security (on macOS 14 and older, Control-click it
and choose **Open**). On Windows, the setup program and the programs are
not signed yet, so the first time you open a downloaded one, Microsoft
Defender SmartScreen says "Windows protected your PC": click **More info**,
then **Run anyway**.

The setup program also installs silently, for scripts and lab machines:
`simpipe-<version>-windows-x86_64-setup.exe /VERYSILENT /SUPPRESSMSGBOXES`.
Add `/MERGETASKS="desktopicon"` for a desktop shortcut,
`/DIR="D:\Tools\simpipe"` for another folder, `/TASKS="desktopicon"` to
leave PATH alone, or `/ALLUSERS` (from an administrator prompt) to install
for every user in `C:\Program Files\simpipe`. A newer setup program
replaces the older version in place and keeps its folder and choices; the
[quick start](https://leondavi.github.io/simpipe/guide/quick-start.html#the-windows-setup-program)
walks through it.

### Build from source

Build it yourself to follow the newest changes, to change simpipe, or on a
system without a package. You need Rust 1.87 or newer (1.96 for the desktop
app), from [rustup](https://rustup.rs), and Python 3.9+ for the Python package.

```bash
git clone https://github.com/leondavi/simpipe && cd simpipe
cargo build --release                                  # the CLI: target/release/simpipe
./target/release/simpipe run coremark
cargo run --release -p simpipe-ui                      # the desktop app
pip install maturin && maturin develop                 # the Python package
```

On Linux, the desktop app also needs `libxkbcommon-dev` (Debian and Ubuntu)
to build. On Windows, rustup's default MSVC toolchain (with the Visual Studio
Build Tools it offers to install) builds everything; see
[CONTRIBUTING.md](CONTRIBUTING.md#building-on-windows).
`docker build -t simpipe .` builds a container with the CLI and the examples,
and `packaging/` builds the installers.

## Quick start

`simpipe` knows the bundled programs by name: `coremark`, `dhrystone`, 17
Embench-IoT benchmarks, six Benchmarks Game programs (`bg-*`), five
MachSuite kernels (`mach-*`), the multithreaded `mt-*` and `par-*` programs
(`x86/NAME` picks an x86-64 build), the assembly demos and the GPU
kernels. `simpipe run nosuch` lists them all.

The best first experiment is to run one program on two very different
machines and compare:

```bash
simpipe run coremark -p inorder-scalar -q     # a simple in-order pipeline
simpipe run coremark -p ooo-large -q          # a wide out-of-order core

# The x86-64 build, with one parameter changed from the command line
simpipe run x86/coremark -p ooo-medium -s ooo.rob_size=256

# A parallel matrix multiply with 4 threads on 4 coherent cores; the report
# gains a section with one line per core and per thread
simpipe run par-matmul -s cores=4 --multithreaded -- 4 64

# A kernel on the open SIMT GPU
simpipe gpu vector_add.simt --grid 4 --block 256 \
    --buffer f32:1024:iota --buffer f32:1024:ones --buffer f32:1024:zero --scalar 1024

simpipe presets          # every machine preset
simpipe run my_prog.elf  # your own statically linked RISC-V or x86-64 program
```

The same thing from Python:

```python
import simpipe as sp

for preset in ["inorder-scalar", "inorder-dual", "ooo-small", "ooo-medium", "ooo-large"]:
    st = sp.run("embench-crc32", preset)     # a bundled name, or a path to any program
    print(f"{preset:15} IPC {st.ipc:5.2f}   branch MPKI {st.core.branch_mpki:5.2f}")
```

The [quick start guide](https://leondavi.github.io/simpipe/guide/quick-start.html)
walks through the report line by line.

## Custom architectures in Python

Describe your own CPU or GPU as a few typed Python objects, check it, draw
it, run programs and sweeps on it, and share it by name with the command line
and the desktop app:

```python
import simpipe as sp
from simpipe.arch import CpuArch, OooCore, Memory, Cache, Dram, Noc

edge = CpuArch(
    name="edge-quad", cores=4, freq_ghz="2GHz",
    core=OooCore.preset("ooo-small").evolve(rob_size=96),
    mem=Memory(l2=Cache(name="l2", size_kb="512KiB", assoc=8, hit_latency=12),
               l3=Cache(name="l3", size_kb="2MiB", assoc=16, hit_latency=30),
               dram=Dram.preset("lpddr5-6400", channels=2),
               noc=Noc(topology="ring", hop_latency=2)),
)
edge.figure()                                # the architecture figure, inline in Jupyter
st = edge.run("coremark", max_insts=2_000_000)
rows = edge.sweep("mem-chase", {"mem.l2.size_kb": [256, 512, 1024]})
edge.install()                               # now `simpipe run -c edge-quad` and the app's machine picker
```

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/figures/arch-edge-quad-dark.svg">
    <img alt="Architecture figure generated by simpipe for the edge-quad design: four out-of-order cores with their functional-unit pools, L1 caches and private 512 KiB L2s on a ring with a shared 2 MiB L3, and two LPDDR5 channels" src="docs/assets/figures/arch-edge-quad-light.svg" width="100%">
  </picture>
</p>

- **Typed, validated building blocks** (`simpipe.arch`): `CpuArch`,
  `OooCore`, `InOrderCore`, `FuPool`, `Cache`, `Dram`, `Noc`, `GpuArch`,
  `Pipe`, `MatrixUnit` and more, whose fields are the engine's configuration
  keys. Errors name the field, and you get `evolve()`, `diff()` and TOML and
  JSON round trips.
- **A library of architectures** next to the presets (`simpipe arch list`),
  and your own in a folder the CLI (`-c NAME`), Python and the app share.
- **Architecture figures** drawn from the configuration, sized by compute and
  capacity: `arch.figure()`, `simpipe arch figure`, or *Export figure* in the
  app.
- **Hardware components written in Python.** Write a multiply-accumulate
  (MAC) array, a matrix engine or any other accelerator as a small class
  using NumPy (and optionally PyTorch). Programs reach it through RISC-V
  custom instructions (`cx`) on the CPU or `xop` on the GPU. You get typed
  ports, timing through the caches, batched calls, and stability checks that
  catch slow, leaky or non-deterministic code. Python components are slower
  than the Rust models, so they are off by default: opt in with
  `python_components=True`, or turn on Python mode for the CLI and the app.
  Rust built-ins (`builtin:mac_array`, `builtin:tile_mma`) run at full speed.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/figures/py-overview-dark.svg">
    <img alt="How Python fits into the simulator: custom-unit slots, reached by cx and xop instructions, hold a built-in Rust unit or a Python component written with NumPy (optionally PyTorch); operands and ports cross to Python as NumPy views, results and timing come back, and the timing model stays in the Rust engine. From Python everything runs in one process; the CLI and the app use a delegate process in Python mode's private environment" src="docs/assets/figures/py-overview-light.svg" width="100%">
  </picture>
</p>

Components are written with NumPy; PyTorch is optional. The Python package
has no dependency of its own: the `simpipe[components]` extra brings NumPy,
and `simpipe[torch]` adds PyTorch. Python mode installs them only when you
turn it on, PyTorch only with `--torch`.

Six [notebooks](docs/notebooks) walk through complete studies: custom CPUs,
a multi-core memory-hierarchy study, a custom GPU, a NumPy MAC accelerator, a
GPU matrix unit in Python, and PyTorch components. The guide chapters
[Custom architectures in Python](https://leondavi.github.io/simpipe/guide/custom-architectures.html),
[Python hardware components](https://leondavi.github.io/simpipe/guide/python-components.html)
and [Python mode](https://leondavi.github.io/simpipe/guide/python-mode.html)
have every detail.

## What's new in 0.1.9

This release makes the GPU views follow launch plans, sets up OpenCL
support on demand and corrects the memory system.

- **The Cores tab during launch plans.** The GPU Cores tab shows the CUs,
  WGs and SGs of the launch a plan is running, live, with a strip of the
  plan's launches and the final state of each finished one. The Dashboard,
  the top bar and the Architecture tab follow the plan too, and a launch
  shorter than a step shows its work instead of empty CUs.
- **OpenCL support, set up on demand.** Opening an OpenCL C kernel without
  a compiler offers to install one (the open-source `ziglang`, in a private
  environment) or shows the commands to do it yourself. Settings has an
  OpenCL support switch, the command line has `simpipe opencl enable`,
  `status` and `disable`, and the installers take `--with-opencl`.
- **A more accurate memory system.** Stores that merge into a miss whose
  line was replaced are written back, DRAM write recovery counts from the
  end of the write data, column slots always settle, row hits stay hits
  behind far bookings, and GPU CUs take turns at the crossbar and the L2.
  A DRAM timing checker in the tests checks every command against the
  device rules.
- **A steadier command line.** Output paths are checked before a run
  starts, `simpipe disasm` streams its listing and stops at the end of the
  code, `simpipe-py` reads configurations as `simpipe` does, and options
  that were ignored are refused with a hint.
- **Exact sampling.** Each sampled unit measures exactly its instructions,
  and a unit or interval raised to its minimum is reported.
- **Faster conservative ordering.** With `ooo.mem_dep = "conservative"`,
  RISC-V mach-radix on `ooo-large` takes 15% fewer host instructions.

Some results differ from 0.1.8 on purpose (write-backs of merged stores,
DRAM timing, GPU crossbar order, the in-order line buffer under
`--multithreaded`, sampled estimates): see [CHANGELOG.md](CHANGELOG.md).

## What's new in 0.1.8

This release is about stability, accuracy and speed, with a friendlier
desktop app.

- **Every listed program runs.** Each program the desktop app lists starts
  with one click, launch plans run whole in the app (every copy, launch and
  event on its streams), and a launch that cannot run says what is wrong
  and how to fix it.
- **Vendor-neutral GPU assembly.** `.simt` kernels use simpipe's own names
  (`%lid`, `%wgid`, `%wgsize`, `cmp`, `barrier.wait`, `.local`, `sgshuffle`,
  ...) and the new `%gid`; every older spelling is still accepted and
  assembles to the same program.
- **Console, Events and Settings.** A full-height Console for the
  program's output, an Events tab with every message of the app and the
  simulator, and a Settings window with search, new settings and a guided,
  cancellable setup of Python components.
- **More accurate models.** Store sets converge, the in-order core has a
  fetch line buffer and counts its refill as bad speculation, fused
  branches count in the energy model, MIMD shares scalar units fairly,
  prefetches and DRAM no longer book far ahead, and partial writes keep
  their bytes. GPU barriers and collectives no longer release SGs of
  another WG.
- **Faster.** GPU kernels under ITS and MIMD take 13 to 41% fewer host
  instructions, CPU runs 1 to 21% fewer, `exec --multithreaded` 65% fewer,
  and the release packages are built with profile-guided optimization.
  Python's `Simulator(path)` opens in 0.5 ms (56 ms before), and NumPy
  buffers copy about 75 times faster.
- **Docs.** The GPU guide in nine sub-tabs, a Python section with figures
  on the website, and friendlier prose throughout.

Some results differ from 0.1.7 on purpose (store sets, the in-order fetch
line buffer and top-down, fused-branch energy, MIMD arbitration, prefetch
and DRAM booking, partial-store masks, the app's `rand` buffers, sampled
estimates below two units): see [CHANGELOG.md](CHANGELOG.md).

## What's new in 0.1.7

This release lets you design your own CPUs and GPUs in Python and put
hardware of your own inside them.

- **Architectures in Python.** `simpipe.arch` builds CPUs and GPUs from
  typed classes with units, validation that names the field, `evolve()`,
  `diff()`, TOML and JSON files, `run()` and `sweep()`. Eleven ready-made
  architectures ship with simpipe; `simpipe arch list | show | install |
  figure` manages them and your own, and `-c NAME` runs any of them from
  the command line or the desktop app's machine picker.
- **Custom hardware units.** CPU cores reach up to four units with the
  RISC-V `cx` instruction (or a system call on x86-64), and GPU CUs with the
  SIMT `xop` instruction. Units come built in (MAC array, dot product, tile
  matrix multiply) or are written in Python with NumPy, and optionally
  PyTorch, through `simpipe.hw`, which batches calls and warns about
  unstable components.
- **Python mode, only when you ask.** `simpipe python enable` (or Settings
  in the desktop app) installs a private Python environment for Python
  components; `--allow-python` trusts an architecture file's code. Default
  installs are unchanged.
- **Architecture figures.** An SVG of any configuration, in light and dark,
  from Python, `simpipe arch figure` or the app's Export figure.
- **22 new benchmarks.** Six Benchmarks Game programs and five MachSuite
  kernels for both ISAs, and eleven GPU kernels from Rodinia, SHOC, Parboil
  and the Khronos OpenCL SDK with launch plans; `simpipe gpu --plan -m`
  runs a plan under SIMT, ITS or MIMD.
- **Desktop app.** An import wizard for every program kind, saved programs,
  hover cards with each program's description, program lists that follow
  the mode, a GPU transport like the CPU's, an IPC per CU card and Settings.
- **Notebooks and guide.** Six notebooks and four new guide chapters on
  custom architectures, Python components, Python mode and figures.

Some results differ from 0.1.6 on purpose (an exact MSHR cap, DRAM write
backpressure, TAGE, the fetch buffer, ITS, the host link in GB/s, saxpy's
argument order): see [CHANGELOG.md](CHANGELOG.md).

## What's new in 0.1.6

This release brings simpipe to Windows properly and makes the engine
steadier, with a few deliberate timing fixes.

- **A setup program for Windows.**
  `simpipe-0.1.6-windows-x86_64-setup.exe` installs simpipe for you, with no
  administrator rights, or for all users. It puts simpipe on your PATH and in
  the Start menu, upgrades in place, installs silently for lab machines, and
  uninstalls from Settings › Apps.
- **Windows paths and graphics.** Bundled programs are found after every
  kind of install, `--out-dir` maps file names Windows forbids instead of
  failing, Python text files are UTF-8 on every system, and the desktop app
  falls back to OpenGL when its first renderer cannot start.
- **Faster functional runs.** `simpipe exec`, fast-forward and checkpoint
  creation take about 30% fewer host instructions on RISC-V and 17% fewer on
  x86-64, with identical results.
- **MSHRs that hold their limit.** A miss now waits for a free MSHR however
  many misses are queued ahead of it, and new `mshr_peak_live` and
  `mshr_overruns` statistics show how full each cache got. Large GPU grids
  simulate far faster: 688 s down to under 10 s for one kernel.
- **GPU fixes.** Divergent loops reconverge under ITS as they do under SIMT,
  younger kernels fill the CUs older ones leave free, and in heterogeneous
  mode a faulting kernel fails its own stream, not the whole run. OpenCL
  gains exact 64-bit sums of widened `int` values and many new built-ins.
- **Configurations checked up front.** DRAM timings that cannot fit a
  refresh interval and sizes that would exhaust host memory are now errors,
  long sleeps cost no host time, and multi-core per-PC profiles list each PC
  once.
- **Desktop app.** A 100 cycles/s speed and an orange reset button next to
  the speed picker.

Some results differ from 0.1.5 on purpose: see the compatibility notes in
[CHANGELOG.md](CHANGELOG.md).

## What's new in 0.1.5

This release is about parallelism: many threads on many cores, and many
sub-groups in a work-group.

- **Work-group synchronization on the GPU.** Fences, barriers and atomics
  take a memory scope (`.sg`, `.wg`, `.dev`, `.sys`) and an ordering.
  Work-group collectives (`wgreduce`, `wgscan`, `wgbcast`, and OpenCL's
  `work_group_*` functions) and a grid-wide barrier with cooperative launches
  (`simpipe gpu --cooperative`) are new. Barriers have a timing model with
  per-WG and per-SG statistics, and a deadlock tells you which SGs wait
  where.
- **OpenMP and better POSIX threads.** Statically linked OpenMP programs run
  with GCC's and LLVM's runtimes (build the example kernels locally with
  `examples/multicore/build_openmp.sh`; they are not bundled). Timed waits
  and sleeps take simulated time, `sched_setaffinity` is honoured, an optional operating-system cost model
  charges system calls and context switches, and every thread gets its own
  row of statistics.
- **Simultaneous multithreading** in the out-of-order core: `ooo.threads`
  hardware threads share the issue queue, functional units and caches, with
  each structure shared or partitioned and an ICOUNT or round-robin fetch
  policy.
- **Bigger chips.** A bounded coherence directory with back-invalidations,
  memory controllers placed on the ring, mesh or crossbar, a report that stays
  readable at 64 cores, and up to 24% faster many-core simulation.
- **A Cores tab** in the desktop app shows every core, hardware thread and
  software thread at a glance in CPU mode, and every CU, WG and SG in GPU
  mode, live while the program runs.
- **A parallel benchmark suite** (`par-*`), `run_suite.py` and
  `sp.sweep_cores` measure speedup, efficiency and Amdahl fits from 1 to 16
  cores.
- **simpipe v1 in Rust.** `simpipe legacy` runs experiments written for the
  original Python model natively, without a Python installation. The Python
  model itself now lives in its own repository,
  [legacy_simpipe](https://github.com/leondavi/legacy_simpipe).
- **Installers** live in `scripts/` and ship with every release, so the
  one-line installs above always fetch the latest version.

[CHANGELOG.md](CHANGELOG.md) has the details of every release.

## Why simpipe

Architecture simulators tend to be either fast but abstract, or accurate but
slow and hard to set up. simpipe tries to be fast, accurate and easy to use at
the same time, and to let you see exactly what the machine is doing.

- **No setup.** It runs unmodified static Linux binaries (RISC-V RV64GCV or
  x86-64), hand-written assembly, or the bundled CoreMark, Dhrystone and
  Embench-IoT programs. You don't need gem5, full-system images or traces.
- **Accurate by construction.** Programs execute exactly, so their output and
  instruction counts are bit-identical under every configuration (programs
  that read the clock see the simulated time of their configuration). The
  timing models are checked against throughput derived by hand from each
  configuration, and independent accuracy reviews have gone over them.
- **Fast.** On one Apple M4 core the engine runs about 120–150 MIPS
  functionally on RISC-V (50–60 on x86-64) and 6–12 MIPS for a detailed
  4-wide out-of-order core. SMARTS sampling estimates long runs in a
  fraction of the time: within 0.2% IPC on the 35-million-instruction kernel
  suite.
- **Built for insight.** Top-down slot accounting, per-instruction cycle
  profiles, a Konata-compatible pipeline view, per-core and per-thread
  tables, cache, DRAM, coherence and predictor statistics, and time series.
- **Three interfaces.** A CLI for batch work, a Python package for notebooks
  and design-space exploration, and a desktop GUI for teaching and debugging.
- **CPU and GPU.** An open SIMT GPU in the style of contemporary GPUs, with
  its own ISA, automatic reconvergence, sub-group (SG) schedulers, coalescing,
  bank conflicts, occupancy limits and work-group synchronization, documented
  for students.

### Who it is for

| | |
|---|---|
| **Researchers** | Explore branch predictors, memory dependence prediction, cache and prefetcher policies, DRAM timing, core width and window sizes, SMT, coherence and interconnects, or GPU schedulers. Parallel sweeps from Python, JSON statistics, reproducible results. |
| **Instructors** | Show hazards, forwarding, ILP, speculation, memory-level parallelism, false sharing and SIMT divergence on compiled code, live in the GUI. The presets range from a classic 5-stage-style pipeline to a modern 8-wide core, and twelve labs come ready to use. |
| **Students** | Write a few lines of RISC-V assembly, run them on different machines, and watch every instruction move through the pipeline. |

## Highlights

| Area | What you get |
|---|---|
| **Out-of-order core** | Fetch blocks and taken-branch limits, BTB/RAS/indirect prediction, decode redirects, rename with physical-register pressure, ROB, unified scheduler with event-driven wakeup, functional-unit pools, LSQ with store-set memory-dependence prediction, store-to-load forwarding, violation squash and exact replay, store buffer, optional wrong-path execution (`ooo.wrong_path`) with exact state restore, simultaneous multithreading (`ooo.threads`) with shared or partitioned structures |
| **In-order core** | The original simpipe design, extended: fine-grained multithreading (RR, EVENT, COARSE, ICOUNT), per-register scoreboard, optional bypassing, superscalar issue, configurable depth and branch resolution |
| **Branch prediction** | TAGE, TAGE-SC-L, hashed perceptron, tournament, gshare, bimodal, static and perfect; set-associative BTB, return-address stack, path-table or ITTAGE indirect predictor; predictors plug in through a trait and a one-line registry |
| **Memory** | Multi-level caches (LRU, tree-PLRU, SRRIP, DRRIP, SHiP, random), MSHRs with hit-under-miss, next-line, stride, stream and best-offset prefetchers with late-prefetch accounting, write-allocate, write-validate or no-allocate policies, private L1/L2 and shared L3 |
| **Multi-core** | Multithreaded pthreads and OpenMP programs as one process on many cores (`--multithreaded`), with deterministic scheduling, affinity, timed waits on the simulated clock and an optional OS cost model; MESI/MOESI directory coherence, optionally bounded, with cache-to-cache transfers and true/false-sharing detection; crossbar, ring or mesh interconnect with L3 slices and memory controllers; per-core and per-thread tables, region-of-interest cycles, and speedup, efficiency and Amdahl fits from Python (`sp.sweep_cores`) |
| **DRAM** | FR-FCFS-Cap controller with tCAS, tRCD, tRP, tRAS, tRRD, tFAW, tCCD, tWTR/tRTW and refresh, bank groups (tCCD_L, tRRD_L, tWTR_L); timings at the DRAM clock, so they follow the core clock; DDR4-3200, DDR5-4800/6400, LPDDR5-6400 and HBM2E presets; open, closed or timeout page policy; linear, bank-hash or wide address mapping; per-channel bus bandwidth and write queue; validated against a cycle-by-cycle reference controller |
| **ISAs** | RISC-V RV64GC + the V vector extension 1.0 (VLEN 128 to 1024, beat-based vector unit timing) + Zba, Zbb, Zbs, Zbc, Zicond, Zfh, Zvfh, Zicbom, Zicboz, Zicbop, Zihintpause, Zcb (built-in assembler for the 32-bit encodings, disassembler for all, compressed included); x86-64 integer + SSE/SSE2 + x87 with micro-op cracking, a stack engine and macro-fusion; the open SIMT GPU ISA; legacy gem5 traces |
| **GPU** | Compute Units (CUs) with LRR, GTO or two-level Sub-Group (SG) schedulers, scoreboards, ALU/SFU/LDST pipelines, sectored caches, coalescing, local-memory bank conflicts, L2 atomics, occupancy-driven Work-Group (WG) dispatch; scoped fences and atomics, timed barriers, WG collectives and a grid-wide barrier; packed FP16/BF16 arithmetic and a matrix unit; optional L2 slices behind a crossbar; streams with timed host-device copies and concurrent kernels; a GPU driven by a simulated CPU program in the same run; OpenCL terms throughout (work-group = WG, sub-group = SG, work-item = thread, `__local` = local memory) |
| **Analysis** | Top-down breakdown (level 2: memory by cache level, front-end latency and bandwidth), dispatch-stall reasons, ROB/IQ occupancy, per-PC profiles (cycles, stall causes, cache misses, mispredictions, load latency), time series, Kanata logs for [Konata](https://github.com/shioyadan/Konata), JSON statistics, first-order energy and power estimates (`energy.*`), a GPU kernel profile with a roofline summary and barrier statistics, live snapshots of every core and CU |
| **Custom architectures** | `simpipe.arch` builder classes for CPUs and GPUs with validation, sweeps, TOML/JSON files and figures; a library of ready-made architectures; architectures by name in the CLI (`-c NAME`, `simpipe arch`) and the app; custom units reached by RISC-V custom instructions (`cx`) and SIMT `xop`, built in Rust or written in Python with NumPy or PyTorch (opt-in), with cache-accurate memory traffic, queued batches and stability checks |
| **Methodology** | Deterministic Linux user-mode emulation with an in-memory guest file system (`--file`, `--mount` inputs, `--out-dir` for what the program writes), warm-up, fast-forward, region-of-interest markers, SMARTS statistical sampling with confidence intervals, checkpoints and SimPoint (basic-block vectors, weighted simulation points), multi-core multi-programmed runs |

## Example programs

All of these run straight away; you don't need a compiler.

| Location | Contents |
|---|---|
| [`examples/bin/riscv`](examples/bin/riscv), [`examples/bin/x86`](examples/bin/x86) | Prebuilt CoreMark, Dhrystone 2.1, 17 Embench-IoT benchmarks, six Benchmarks Game programs and five MachSuite kernels for both ISAs, plus loop and memory kernels. Every program checks its own result; see [`examples/third_party`](examples/third_party/README.md) for sources and licenses. |
| [`examples/multicore`](examples/multicore) | Multithreaded programs for both ISAs: six small pthreads demos (`mt-*`: parallel sum, mutex counter, barrier stencil, producer/consumer, false sharing, ping-pong), a POSIX threads coverage test (`mt-pthreads`), OpenMP kernels you build locally with `build_openmp.sh` (GCC's and LLVM's runtimes; not bundled, as their runtimes are not MIT-licensed), and a parallel benchmark suite (`par-*`: matrix multiply, histogram, 2-D stencil, locks, rwlock, work queue, bandwidth, first touch) with `run_suite.py` for 1 to 16 cores |
| [`examples/riscv`](examples/riscv) | Assembly teaching demos: `dep_chain.s` (ILP), `branchy.s` (prediction), `pointer_chase.s` (memory latency), `mlp.s` (memory-level parallelism), `store_forward.s` (memory disambiguation), `vadd.s` (a RISC-V vector loop), `hello.s`; plus C programs and a build script |
| [`examples/x86`](examples/x86) | Freestanding and libc x86-64 C programs |
| [`examples/gpu`](examples/gpu) | Twelve commented SIMT kernels (vector add, SAXPY, reductions, naive, tiled and matrix-unit matmul, atomics, divergence, SG shuffles, message passing, a barrier imbalance demo, a grid-wide reduction), OpenCL kernels, stream launch plans and the ISA reference |
| [`examples/gpu/thirdparty`](examples/gpu/thirdparty/README.md) | Eleven OpenCL C kernels from Rodinia, SHOC, Parboil and the Khronos OpenCL SDK, with their SIMT translations, launch plans (`examples/gpu/plans/tp-*.toml`), result checks and licenses |
| [`examples/hetero`](examples/hetero) | A CPU program that drives the simulated GPU in the same run |
| [`examples/configs`](examples/configs) | Configuration files: a big core, a teaching pipeline, a 4-thread barrel processor |
| [`examples/accel`](examples/accel) | Programs that call custom units with `cx` instructions, and `simpipe_cx.h` for C |
| [`docs/notebooks`](docs/notebooks) | Six notebooks on custom CPU and GPU architectures and hardware components written in Python, stored with their outputs |
| [`examples/python`](examples/python) | Quick start, parallel ROB-size sweep, design-space and multicore-scaling notebooks, GPU scheduler comparison, GPU execution models (SIMT / ITS / MIMD), legacy regression |
| [`examples/legacy`](examples/legacy/README.md) | gem5 traces of the original simpipe (v1) and the `simpipe legacy` commands that reproduce its experiments |

## Using simpipe

### Command line

```text
simpipe run <program|bundled name> [-p preset] [-c config.toml] [-s key=value]... [--json stats.json]
                      [--kanata pipeline.log] [--profile N] [--warmup N] [--max-insts N]
                      [--sample UNIT:INTERVAL] [--multithreaded] [--cores-report] [-- program args...]
simpipe sweep <program>... [--param ooo.rob_size=64,128,256] [--param bpred.kind=gshare,tage] [-j N]
                                             no --param: one run per program (a batch)
simpipe exec <program>                       functional only, reports MIPS
simpipe gpu kernel.simt --grid 64 --block 256 --buffer f32:16384:iota --scalar 2.0 [-t N]
                      [-m simt|its|mimd|all] [--cooperative] [--profile]
simpipe checkpoint <program> --at N|roi -o f.ckpt   simpipe run f.ckpt continues it under any preset
simpipe simpoint <dir> [-p preset]           simulate SimPoint checkpoints, weighted CPI
simpipe trace <csv|dir>                      legacy simpipe v1 / gem5 traces
simpipe legacy run <trace> [-P NAME=VALUE]   original simpipe v1 parameters (see Origins)
simpipe legacy regression <trace> [-P NAME=V1,V2]   the v1 regression, in parallel
simpipe asm prog.s | simpipe disasm prog.elf --addr main
simpipe presets | simpipe config ooo-medium --toml
```

Program output goes to stdout and simpipe's report to stderr; `simpipe run`
exits with the program's exit code. The
[CLI reference](https://leondavi.github.io/simpipe/guide/cli.html) covers
every flag.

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

# Long programs: SMARTS sampling with a 95% confidence interval. CoreMark is
# short (3.6M instructions, 18 units here), so its interval is wide, about 25%.
s = sp.Simulator("examples/bin/riscv/coremark", "ooo-large").run_sampled(unit=10_000, interval=200_000)
print(s.ipc_estimate, "+/-", 100 * s.rel_error_95, "%")

# How a parallel program scales, with an Amdahl fit
r = sp.sweep_cores("par-matmul", cores=[1, 2, 4, 8], args=["{n}", "64"])
print(r, r.amdahl())

# The GPU
from simpipe import gpu
dev = gpu.Device("edu-small", scheduler="gto")
x, y = dev.array([1.0] * 4096, "f32"), dev.zeros(4096, "f32")
st = dev.launch(gpu.Kernel.from_file("examples/gpu/saxpy.simt"), grid=16, block=256, args=[x, y, 4096, 2.0])
print(st.cycles, st.ipc)
```

The [Python guide](https://leondavi.github.io/simpipe/guide/python.html)
covers configurations, stepping, statistics tables and GPU launches.

### Desktop GUI

`simpipe-ui` (or **simpipe** in Applications or the application menu) opens
the app. The welcome screen lists the bundled programs and demos; one click
loads a program and runs it at a speed you can follow.

<p align="center">
  <img src="docs/assets/screenshots/00-home.png" alt="Welcome screen with demos and bundled benchmarks" width="49%">
  <img src="docs/assets/screenshots/01-cpu-dashboard.png" alt="Dashboard with KPIs, top-down breakdown and time series" width="49%">
</p>

Inside you'll find:

- a Konata-style pipeline view with stage colours and highlighted long-latency
  loads, squashes and mispredictions;
- the Cores tab: every core and hardware thread with its PC, state, window
  occupancy and current stall, a detail panel per core, and the software
  threads of a multithreaded program with their placement over time; in GPU
  mode, every CU with its WGs, schedulers and SGs, and the barrier each WG is
  gathering at;
- live dashboards for IPC, the top-down breakdown, caches, branches and GPU
  barriers;
- disassembly with hot spots, registers, the memory hierarchy and the console;
- an Architecture view that draws the chip as a heat map of utilization or
  power;
- a configuration editor that explains every parameter, interactive
  parameter sweeps, and side-by-side comparison of two runs;
- a GPU mode with a kernel editor, launch setup and a GPU dashboard.

<p align="center">
  <img src="docs/assets/screenshots/22-cpu-cores-4core.png" alt="Cores tab: four core cards with IPC rings, thread chips, occupancy bars and stall badges, and the software threads with their placement over time" width="49%">
  <img src="docs/assets/screenshots/25-gpu-cores-live.png" alt="Cores tab in GPU mode: a grid of compute units, the selected CU's work-groups gathering at a barrier, its schedulers and its sub-groups" width="49%">
</p>

`SIMPIPE_UI_SHOTS=<dir>` renders screenshots of every view, for papers and
slides. Without a graphics driver (in a virtual machine or over a remote
desktop, say) the app draws in software, and it falls back to OpenGL if its
default renderer can't start. To choose for yourself, set
`SIMPIPE_UI_SOFTWARE=1` or `SIMPIPE_UI_RENDERER=glow` (see the [GUI guide](https://leondavi.github.io/simpipe/guide/gui.html#graphics-drivers-virtual-machines-and-remote-desktops)).

### Configuration

A configuration is one tree (`model`, `cores`, `freq_ghz`, `ooo`, `inorder`,
`bpred`, `mem`, `sim`, `vector`, `energy`, `gpu`). Start from a preset and
override any field on the command line, in TOML or JSON files, from Python or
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
`research-large`. To see and change every parameter:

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
and streams correct-path micro-ops; the timing models only decide when each
one happens. That is why the micro-architecture never changes a program's
results. By default a misprediction is charged by blocking fetch until the
branch resolves, plus the redirect penalty; with `ooo.wrong_path = true` the
core fetches and executes the wrong path and then restores the exact state.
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

Results never depend on how many host threads you use: every statistic is
bit-identical for any thread count, and the test suite checks it.

| What | How | Parallelism |
|---|---|---|
| Design-space sweeps and batches | `simpipe sweep a.elf b.elf --param k=v1,v2 -j N` | one simulation per thread; `-j` defaults to all cores |
| Python sweeps | `sp.sweep(..., jobs=N)`, `sp.sweep_cores(...)` | thread pool; `run`, `step`, `run_sampled` and GPU `launch` release the GIL |
| One GPU launch | `simpipe gpu ... -t N`, `-s host_threads=N`, `GpuConfig.host_threads` | CUs simulated in parallel every cycle; `0` (default) uses 2-4 threads on GPUs with 16+ CUs while they are at least 1.2x faster in wall time (memory-bound kernels stay on one), `1` is sequential |
| One CPU simulation | | single host thread (see below) |

How the GPU stays exact: during a cycle a CU only touches its own state.
Global loads, stores and atomics are recorded, and after the cycle they are
applied CU by CU in issue order (functional effect, then L1/L2/DRAM timing),
which is the order a sequential simulation uses. Each host thread keeps the
same CUs for cache locality and takes over unfinished CUs from slower
threads.

Two things stay sequential, on purpose:

- **A multi-core CPU simulation** runs on one host thread. Its cores share
  the L3 and DRAM, and the result of every shared access depends on the
  accesses made before it in simulated order. Running the cores in parallel
  exactly would need a conservative scheme. Each core would run ahead freely
  between accesses to the shared levels, then wait at each such access until
  every other core has passed that cycle. Global stop conditions
  (`--max-insts`, sampling, deadlock detection) would bound how far a core
  may run ahead. Idle cores do
  skip their idle cycles independently, and the main loop no longer walks
  every core every cycle, so 64-core runs are 7 to 24% faster than in 0.1.4.
- **SMARTS sampling windows** depend on each other: every window starts from
  the cache and predictor state left by the previous window and the
  functional warming that follows it. Run independent sampled simulations in
  parallel with `sweep` instead.

Measured speedups (Apple M4, 4 performance + 6 efficiency cores, on a shared
machine; wall time, best of 5). "Before" is the engine before the speed work,
measured at the time; "now" is the engine re-measured with the same commands.
The engine also models more than it did then (the FR-FCFS DRAM controller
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
`research-medium` (16 CUs) takes 1.43 s with 1 thread and 0.86 s with 2; on
`research-large` (80 CUs), 1.18 s with 1 thread and 0.47 s with 4. Beyond
about 4 threads the sequential part (memory system, WG dispatch) dominates
and the extra threads land on efficiency cores: 8 threads take 0.74 s.
A sweep of 16 runs (CoreMark, Dhrystone, `embench-wikisort` and
`embench-crc32` for RISC-V, each at 4 ROB sizes) takes 4.5 s with `-j 1`,
2.4 s with `-j 2`, 1.5 s with `-j 4` and 1.1 s with `-j 8`.

`scripts/bench.sh [path/to/simpipe]` prints host time and simulation rate
(KIPS, MIPS or SG instructions per second) for a fixed set of CPU and GPU
workloads, so you can track speed across versions.

## Accuracy and validation

1. **Functional correctness.**
   - CoreMark, Dhrystone and 17 Embench-IoT programs pass their own
     self-checks on both ISAs. For CoreMark this means its CRCs match the
     reference values; its `Errors detected` line only reflects CoreMark's
     10-second minimum-runtime rule for official scores (see
     [`examples/third_party`](examples/third_party/README.md)).
   - Compiled C programs using musl libc produce byte-identical output to
     native runs, and the multithreaded and OpenMP programs check their own
     results and print checksums that do not depend on the thread count.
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
| SMARTS sampling | full-detail IPC | within 0.2% on the kernel suite |

The GPU suite checks:

- SIMD efficiency in closed form under divergence;
- bank conflicts of 0, 2 and 62 for strides 1, 2 and 32;
- coalescing: 4 sectors for a coalesced SG vs 32 for a strided one;
- DRAM traffic equal to the analytic minimum;
- atomic serialization;
- barrier release cycles, fence drains and collective latencies in closed
  form;
- bit-exact kernel results.

To run everything:

```bash
cargo test --workspace --release && maturin develop && pytest
```

## Teaching with simpipe

The [teaching guide](https://leondavi.github.io/simpipe/guide/teaching.html)
has twelve labs with commands, expected observations and questions. Each one
makes a single idea visible:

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
| Cache coherence and false sharing | `mt-falseshare` | packed vs padded counters on 2 and 4 cores |
| Scaling a parallel program | `par-matmul`, `par-histogram` | `-s cores=N --multithreaded`; `examples/multicore/run_suite.py` |
| Barriers and load imbalance | `examples/gpu/barrier_imbalance.simt` | the barrier statistics and the Cores tab |

## Documentation

- [Website, guides and demo video](https://leondavi.github.io/simpipe)
- [Custom architectures in Python](https://leondavi.github.io/simpipe/guide/custom-architectures.html),
  [Python hardware components](https://leondavi.github.io/simpipe/guide/python-components.html)
  and the [notebooks](docs/notebooks)
- [GPU ISA and timing model](examples/gpu/README.md)
- [Bundled benchmarks](examples/third_party/README.md)
- [Python API reference](https://leondavi.github.io/simpipe/guide/python-api.html);
  module docstrings in [`src_py/simpipe`](src_py/simpipe/__init__.py) describe
  every function
- Rust API: `cargo doc -p simpipe-core --open`

### Building your own programs

Any static RV64GC or x86-64 Linux toolchain works. [zig](https://ziglang.org)
is the easiest:

```bash
pip install ziglang
python -m ziglang cc -target riscv64-linux-musl -static -O2 -o prog prog.c
python -m ziglang cc -target x86_64-linux-musl  -static -O2 -o prog prog.c
```

To time only the part you care about, mark it with the ROI syscall (see
`examples/third_party/simpipe_roi.h`) and add `-s sim.roi_only=true`.
Multithreaded runs report the cycles between the markers on their own.

## How simpipe compares

simpipe complements established simulators rather than replacing them:

- **gem5** offers full-system simulation and broad ISA coverage, at much
  higher complexity and lower speed.
- **ChampSim** and **Sniper** are trace-driven or interval-based and suited to
  large studies.
- **GPGPU-Sim** and **Accel-Sim** model existing commercial GPUs in detail
  and run CUDA programs.

simpipe sits between them: execution-driven and cycle-level, but small, fast
and easy to modify. Its GPU is open and documented instead of
vendor-specific, which suits teaching and early-stage research. If you need
full-system effects (operating system, devices, virtual memory), use gem5.

## Repository layout

```text
src_rs/
  simpipe-core/     Rust engine: ISA frontends, CPU/GPU timing models, memory, predictors
  simpipe-cli/      `simpipe` command-line tool
  simpipe-py/       PyO3 bindings (simpipe._core)
  simpipe-ui/       egui desktop application
src_py/
  simpipe/          Python package (arch/: architecture builder, hw/: Python components)
examples/           programs, benchmarks, GPU kernels, configs, Python scripts,
                    v1 gem5 trace samples (examples/legacy)
docs/               project website and guides (GitHub Pages), notebooks
scripts/            one-line installers, benchmark script
packaging/          installer builds
tests/python/       Python API tests
```

## Origins: simpipe v1

simpipe began as a Python model of a multithreaded in-order pipeline that
replays instruction traces sampled from gem5, built by David Leon and Yossi
Eni for their M.Sc. research. That model, with its history, now lives in its
own repository, [leondavi/legacy_simpipe](https://github.com/leondavi/legacy_simpipe).

`simpipe legacy` reproduces those experiments on the new engine. You keep
the v1 parameter names and the original regression, and the Rust engine runs
them natively, so you no longer need a Python installation:

```sh
simpipe legacy params                      # v1 parameters, defaults, mapping
simpipe legacy run examples/legacy/traces/histtab_tid_0_ctr_0.csv -P NUM_THREADS=4 -P ISSUE_POLICY=EVENT
simpipe legacy regression examples/legacy/traces/histtab_tid_0_ctr_0.csv --csv rgr.csv   # the original permutations
simpipe legacy regression examples/legacy/traces/histtab_tid_0_ctr_0.csv -P NUM_THREADS=1,2,4 -P ISSUE_POLICY=RR,EVENT
```

The last command sweeps two parameters in parallel and prints one CSV row
per point, as the v1 regression did:

```text
NUM_THREADS,ISSUE_POLICY,IPC,TICKS,COMMITTED_INSTS,MISPREDICTS
1,RR,0.51,96,49,7
1,EVENT,0.51,96,49,7
2,RR,0.778,126,98,14
2,EVENT,0.817,120,98,14
4,RR,0.966,203,196,28
4,EVENT,0.966,203,196,28
```

The same is available from Python as `simpipe.legacy` (`legacy.run`,
`legacy.regression`, `legacy.to_config`). The parameters map onto the
`simpipe-mt` in-order core:

| v1 `Definitions.py` | simpipe |
|---|---|
| `NUM_THREADS`, `NUM_STAGES`, `ISSUE_POLICY` | `inorder.threads`, `inorder.execute_stages`, `inorder.thread_policy` |
| `PREFETCH_DELAY`, `FETCH_SIZE`, `IQ_SIZE` | `inorder.fetch_delay`, `inorder.fetch_width`, `inorder.fetch_queue` |
| `FORWARD_EN`, `BP_EN`, `BTB_TABLE_SIZE` | `inorder.forwarding`, `inorder.branch_prediction`, `bpred.*` |
| `SPECULATIVE` | `inorder.branch_resolve_stage` |

See [Legacy simpipe (v1)](https://leondavi.github.io/simpipe/guide/running-programs.html#legacy-simpipe-v1)
in the guide and [`examples/legacy`](examples/legacy/README.md).

## Limitations

simpipe makes a few simplifications. They're listed here so you can
interpret your results correctly.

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
  - With SMT, fetch serves one thread per cycle.
- **Multi-core:** threads of a multithreaded program (`--multithreaded`)
  share memory, with a MESI or MOESI directory and an optional crossbar, ring
  or mesh interconnect. Functional execution, however, is sequentially
  consistent in fetch order: coherence decides only timing, and there is no
  weaker memory model. The directory is unbounded unless you size it
  (`mem.coherence.directory_entries`), and operating-system costs are zero
  unless you set `sim.os.*`; signals are not delivered to individual
  threads. Without `--multithreaded` each core runs its own copy of the
  program and nothing is shared.
- **x86-64:** no MMX, AVX or SSE3+ opcodes. The x87 FPU is modelled exactly
  except its transcendental instructions (`fsin`, `fcos`, `fsincos`, `fptan`,
  `fpatan`, `f2xm1`, `fyl2x`, `fyl2xp1`) and BCD loads/stores, so `long double`
  functions built on them (musl's `expl`, `logl`, `powl`, `atan2l`...) stop
  with an `Unsupported` error. Unmasked x87/SSE exceptions stop the simulation
  (signal delivery is not modelled). The decoder frontend (uop cache, legacy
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
- **GPU:** instruction fetch is ideal, there is no constant cache, and the GPU
  uses a classic SIMT stack by default (independent thread scheduling and MIMD are
  optional models). The L2 is one cache by default; `l2_slices` splits it into
  address-interleaved slices behind a crossbar (`xbar`) with per-port
  bandwidth and latency. Atomics are performed at the L2 whatever their
  scope, and WG collectives work on 32-bit integers and floats.
- **Custom units:** at most four per core (custom-0 slots 0 to 3). They are
  not supported with `--multithreaded`, checkpoints or SimPoint flows. A
  unit's cache traffic bypasses the core's load and store queues. Python
  components run slower than the Rust models; from the command line and the
  app they run in the Python environment, so live pipeline, core and memory
  views are not available for them (the Python API has them). Python
  prefetchers, replacement policies and predictors are not supported.

## Citing simpipe

simpipe is created, developed and maintained by **David Leon**. If simpipe
helps your research or teaching, please cite it. GitHub's "Cite this
repository" button uses [`CITATION.cff`](CITATION.cff) and produces APA and
BibTeX.

> Leon, D., & Eni, Y. (2026). *simpipe: A Fast, Flexible and Accurate CPU/GPU
> Micro-architecture Simulator* (Version 0.1.9) [Computer software].
> https://github.com/leondavi/simpipe

```bibtex
@software{leon_simpipe_2026,
  author    = {Leon, David and Eni, Yossi},
  title     = {simpipe: A Fast, Flexible and Accurate {CPU/GPU} Micro-architecture Simulator},
  year      = {2026},
  version   = {0.1.9},
  url       = {https://github.com/leondavi/simpipe},
  license   = {GPL-3.0-or-later}
}
```

## Contributing

Issues and pull requests are welcome: new predictors, prefetchers, ISA
extensions, GPU features, validation tests and teaching material. Please run
`cargo fmt`, `cargo clippy --workspace -- -D warnings` and the test suites
before submitting. The
[extending guide](https://leondavi.github.io/simpipe/guide/extending.html)
shows where things plug in.

## License and acknowledgements

simpipe is released under the GNU General Public License v3.0 or later
([LICENSE](LICENSE)).

- **Author, main developer and maintainer:** [David Leon](https://github.com/leondavi)
- **Co-author and credits:** [Yossi Eni](https://www.linkedin.com/in/yossi-eni-b2aa96133/)
  co-developed the original simpipe (v1) pipeline model, which this version
  grew out of ([legacy_simpipe](https://github.com/leondavi/legacy_simpipe)).

The bundled benchmarks are third-party open-source software under their own
licenses:

- CoreMark by EEMBC (Apache-2.0 with EEMBC terms)
- Dhrystone 2.1 via riscv-tests (BSD-3-Clause)
- Embench-IoT (GPL-3.0-or-later)
- The Computer Language Benchmarks Game, six C programs (BSD-3-Clause)
- MachSuite, five kernels (BSD-3-Clause)
- Rodinia 3.1, four GPU kernels (BSD-style Rodinia license)
- SHOC, three GPU kernels (BSD-3-Clause)
- Parboil 2.5, three GPU kernels (NCSA)
- The Khronos OpenCL SDK, one GPU kernel (Apache-2.0)

See [`examples/third_party`](examples/third_party/README.md) and
[`examples/gpu/thirdparty`](examples/gpu/thirdparty/README.md) for details.

The Windows setup program is built with [Inno Setup](https://jrsoftware.org/isinfo.php)
by Jordan Russell and Martijn Laan; its license notice is in
`THIRD-PARTY-LICENSES.txt` in the installation folder.

---

<p align="center"><sub>Created, developed and maintained by <a href="https://github.com/leondavi">David Leon</a>.</sub></p>

---
title: Quick start
description: Install simpipe with one command, run a first benchmark, open the GUI and write a first Python script.
lede: From a fresh machine to your first top-down breakdown in about five minutes. One command installs everything on macOS, Linux and Windows; no compiler or Rust needed.
---

## 1. Install simpipe

On macOS or Linux, open a terminal and run:

```shell
curl -fsSL https://leondavi.github.io/simpipe/install.sh | sh
```

On Windows (x86-64), open PowerShell and run:

```powershell
irm https://leondavi.github.io/simpipe/install.ps1 | iex
```

The script downloads the latest release for your system and installs it:

- macOS (11 or newer, Apple silicon or Intel): `simpipe.app` in Applications and the `simpipe` command.
- Debian 12+, Ubuntu 22.04+ and their derivatives (x86-64 or ARM64): the `.deb` package, installed through apt, with `simpipe`, `simpipe-ui` and a menu entry.
- Other Linux distributions with glibc 2.35 or newer, such as Fedora and Arch (x86-64 or ARM64): the portable tarball, unpacked into `~/.local`, or into `/usr/local` when the script runs as root or with sudo. `SIMPIPE_PREFIX=DIR` picks another folder.
- Windows 10 or newer: `simpipe.exe`, `simpipe-ui.exe` and the examples in `%LOCALAPPDATA%\simpipe`, added to your user PATH and to the Start menu. No administrator rights are needed; `uninstall.ps1` in that folder removes it again.

On macOS and Linux it may ask for your password once. You can read [install.sh](../install.sh) or [install.ps1](../install.ps1) before running them. Every package also installs the manual page (`man simpipe`) and completions for bash, zsh and fish; `simpipe completions <shell>` prints them, also for PowerShell.

Check that it worked:

```shell
simpipe --version
```

:::note Other ways to install
Prefer to download yourself? Every [release](https://github.com/leondavi/simpipe/releases/latest) has a `.dmg` and a `.pkg` for macOS, a `.deb` and a portable `.tar.gz` for each Linux architecture (`tar -xzf simpipe-*.tar.gz -C ~/.local --strip-components=1`), and a `.zip` for Windows (unzip anywhere and run `simpipe.exe`). A macOS file downloaded with a browser is not notarized, so macOS blocks it the first time: open it once, then click **Open Anyway** in System Settings › Privacy & Security. On Windows, SmartScreen may warn about the unsigned programs from a downloaded zip: click **More info**, then **Run anyway**. For a container, `docker build -t simpipe .` in a checkout builds an image with the CLI and the examples (`docker run --rm simpipe simpipe run coremark`). On other systems, [build from source](#build-from-source).
:::

## 2. Meet the bundled benchmarks

simpipe ships prebuilt static Linux binaries of CoreMark, Dhrystone and 17 Embench-IoT programs, for RISC-V and x86-64, and `simpipe` finds them by name. `simpipe run nosuch` lists them all.

## 3. Run your first benchmark

Run CoreMark on a 4-wide out-of-order core:

```shell
simpipe run coremark -p ooo-medium
```

The program's own output comes first (on stdout), then simpipe's report (on stderr). This is the complete output:

```output title="output"
2K performance run parameters for coremark.
CoreMark Size    : 666
Total ticks      : 469
Total time (secs): 0.000469
Iterations/Sec   : 21321.961620
ERROR! Must execute for at least 10 secs for a valid result!
Iterations       : 10
Compiler version : Clang 22.1.8
Compiler flags   : -O2 static
Memory location  : Please put data memory location here
			(e.g. code in flash, data on heap etc)
seedcrc          : 0xe9f5
[0]crclist       : 0xe714
[0]crcmatrix     : 0x1fd7
[0]crcstate      : 0x8e3a
[0]crcfinal      : 0xfcaf
Errors detected
==================== simpipe report ====================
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

:::warning "ERROR! Must execute for at least 10 secs" is expected
CoreMark refuses to publish an official score for a run shorter than ten seconds. The bundled build runs only 10 iterations so that detailed simulation stays fast. The run is correct when the four CRCs read `0xe9f5`, `0xe714`, `0x1fd7` and `0x8e3a`, as above.
:::

Here is how to read the most important lines. The [understanding results](results.html) page explains all of them.

| Line | Meaning |
|---|---|
| `cycles`, `instructions`, `IPC` | 3.56 million instructions in 1.46 million cycles: 2.44 instructions per cycle |
| `branches ... MPKI 1.61` | 1.61 branch mispredictions per thousand instructions; TAGE predicts 99.24% of branches correctly |
| `top-down` | Where the issue slots went: 61% did useful work, 18% were lost waiting for the front end, 8% waiting for memory |
| `l1d ... miss rate 0.08%` | CoreMark's data fits in the 32 KiB L1 data cache |
| `Total ticks`, `Iterations/Sec` | CoreMark's own timing, in microseconds of simulated time: 1.46 million cycles at 3 GHz. Programs see the simulated clock, so each configuration reports its own score |

Now change one thing and run again. Try the scalar in-order core, or give the out-of-order core a smaller window:

```shell
simpipe run coremark -p inorder-scalar -q
simpipe run coremark -p ooo-medium -s ooo.rob_size=32 -q
simpipe run x86/coremark -p ooo-medium -q      # the x86-64 build
```

`-q` prints only the summary line. `-s` overrides any parameter by its dotted path. `x86/NAME` picks the x86-64 build of a benchmark.

## 4. Run your own assembly

simpipe has a built-in RISC-V assembler, so small experiments need no compiler. Save this as `hello.s`:

```asm title="hello.s"
    .text
_start:
    li   a0, 1              # fd = stdout
    la   a1, msg
    li   a2, 20             # length
    li   a7, 64             # write
    ecall
    li   a0, 0
    li   a7, 93             # exit
    ecall

    .data
msg:
    .string "Hello from simpipe!\n"
```

```shell
simpipe run hello.s
```

The first line of the output is `Hello from simpipe!`, followed by the report. The [running programs](running-programs.html) page shows how to compile C for RISC-V and x86-64.

## 5. Open the GUI

```shell
simpipe-ui            # Linux; on macOS: open -a simpipe, or simpipe in Applications
```

The welcome screen lists built-in demos and the bundled benchmarks. Click a card: the program loads and runs at a speed you can follow, and every view fills in live. Open the **Pipeline** tab to see each instruction move through the stages. The [GUI tour](gui.html) explains every view.

<figure class="shot"><a href="../assets/screenshots/00-home.png"><img src="../assets/screenshots/00-home.png" width="1600" height="900" loading="lazy" alt="The simpipe welcome screen with built-in demo cards and the bundled CoreMark, Dhrystone and Embench-IoT benchmarks"></a><figcaption>The welcome screen. Click any card to load and run it.</figcaption></figure>

On Linux you can also open a file directly: `simpipe-ui hello.s`.

## 6. Your first Python script

The Python package wraps the same engine. Install it from the release (Python 3.9 or newer, on Linux x86-64 or ARM64 and macOS):

```shell
python3 -m venv .venv && source .venv/bin/activate
pip install simpipe -f https://github.com/leondavi/simpipe/releases/expanded_assets/v0.1.4
```

Then compare how much instruction-level parallelism each core extracts from the bundled `dep_chain.s` demo:

```python title="first.py"
import simpipe as sp

for preset in ["inorder-scalar", "inorder-dual", "ooo-small", "ooo-medium", "ooo-large"]:
    st = sp.run("dep_chain.s", preset)    # a bundled program, or any path
    print(f"{preset:15} IPC {st.ipc:.2f}  cycles {st.cycles}")
```

```output
inorder-scalar  IPC 1.00  cycles 40157
inorder-dual    IPC 1.32  cycles 30347
ooo-small       IPC 1.52  cycles 26399
ooo-medium      IPC 1.80  cycles 22198
ooo-large       IPC 1.98  cycles 20217
```

Half of `dep_chain.s` is one long chain of dependent adds that no machine can speed up; the other half has eight independent chains that a wider out-of-order core can overlap. The [Python guide](python.html) covers configurations, sweeps and statistics in depth.

## Build from source

Use this for other systems, the newest changes, or to change simpipe itself. Install Rust 1.87 or newer (1.96 or newer for the desktop app) with [rustup](https://rustup.rs), then:

```shell
git clone https://github.com/leondavi/simpipe
cd simpipe
cargo build --release                      # the CLI: target/release/simpipe
cargo run --release -p simpipe-ui          # the desktop app
pip install maturin && maturin develop     # the Python package, into the active environment
```

On Linux, building the desktop app also needs the keyboard library headers, for example `sudo apt-get install -y libxkbcommon-dev` on Debian or Ubuntu. From a checkout, the examples on these pages work with paths such as `examples/bin/riscv/coremark` as well as by name.

## Where to go next

<div class="cards">
<a class="card" href="gui.html"><svg class="icon" aria-hidden="true"><use href="#i-window"/></svg><span><strong>GUI tour</strong><span>Read the pipeline diagram and the dashboards.</span></span></a>
<a class="card" href="running-programs.html"><svg class="icon" aria-hidden="true"><use href="#i-terminal"/></svg><span><strong>Running programs</strong><span>Benchmarks, assembly, C with zig, ROI markers.</span></span></a>
<a class="card" href="results.html"><svg class="icon" aria-hidden="true"><use href="#i-chart"/></svg><span><strong>Understanding results</strong><span>IPC, top-down, MPKI and cache statistics explained.</span></span></a>
<a class="card" href="gpu-simt.html"><svg class="icon" aria-hidden="true"><use href="#i-gpu"/></svg><span><strong>GPU programming</strong><span>Your first SIMT kernel.</span></span></a>
</div>

---
title: Quick start
description: Install simpipe with one command, run a first benchmark, open the GUI and write a first Python script.
lede: From a fresh machine to your first top-down breakdown in about five minutes. One command installs everything on macOS and on Debian, Ubuntu and other Debian-based Linux; no compiler or Rust needed.
---

## 1. Install simpipe

Open a terminal and run:

```shell
curl -fsSL https://leondavi.github.io/simpipe/install.sh | sh
```

The script downloads the latest release for your system and installs it. On macOS (11 or newer, Apple silicon or Intel) you get `simpipe.app` in Applications and the `simpipe` command; on Debian 12+, Ubuntu 22.04+ and their derivatives (x86-64 or ARM64), the `.deb` package installed through apt, with `simpipe`, `simpipe-ui` and a menu entry. It may ask for your password once. You can [read the script](../install.sh) before running it.

Check that it worked:

```shell
simpipe --version
```

:::note Other ways to install
Prefer to download yourself? Every [release](https://github.com/leondavi/simpipe/releases/latest) has a `.dmg` and a `.pkg` for macOS and a `.deb` for each Linux architecture. A macOS file downloaded with a browser is not notarized, so macOS blocks it the first time: open it once, then click **Open Anyway** in System Settings › Privacy & Security. On Windows or other Linux distributions, [build from source](#build-from-source).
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
Total ticks      : 3
Total time (secs): 0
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
cycles        : 1423491
instructions  : 3553784
IPC           : 2.4965
host time     : 0.366s (9698.7 KIPS)
--- core 0 [ooo]
  IPC 2.4965  CPI 0.4006  uops 3553784  squashed 2967
  branches 750504  mispredicts 5399  MPKI 1.52  accuracy 99.28%
  top-down: retiring 62.4%  bad-spec 7.0%  frontend 16.6%  backend-mem 8.4%  backend-core 5.5%
  avg ROB occ 57.7  IQ occ 31.3  avg load latency 4.0  store->load forwards 36295
l1i   accesses     421514  miss rate   0.04%  MPKI    0.05  mshr-merge 111  prefetch 226/209 useful
l1d   accesses     796043  miss rate   0.07%  MPKI    0.16  mshr-merge 475  prefetch 50/36 useful
l2    accesses        142  miss rate  85.92%  MPKI    0.03  mshr-merge 17  prefetch 103/37 useful
l3    accesses        105  miss rate 100.00%  MPKI    0.03  mshr-merge 0  prefetch 0/0 useful
dram  reads 429  writes 0  row-hit 76.0%  avg latency 105.8
```

:::warning "ERROR! Must execute for at least 10 secs" is expected
CoreMark refuses to publish an official score for a run shorter than ten seconds. The bundled build runs only 10 iterations so that detailed simulation stays fast. The run is correct when the four CRCs read `0xe9f5`, `0xe714`, `0x1fd7` and `0x8e3a`, as above.
:::

Here is how to read the most important lines. The [understanding results](results.html) page explains all of them.

| Line | Meaning |
|---|---|
| `cycles`, `instructions`, `IPC` | 3.55 million instructions in 1.42 million cycles: 2.50 instructions per cycle |
| `branches ... MPKI 1.52` | 1.52 branch mispredictions per thousand instructions; TAGE predicts 99.28% of branches correctly |
| `top-down` | Where the issue slots went: 62% did useful work, 17% were lost waiting for the front end, 8% waiting for memory |
| `l1d ... miss rate 0.07%` | CoreMark's data fits in the 32 KiB L1 data cache |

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
pip install simpipe -f https://github.com/leondavi/simpipe/releases/expanded_assets/v0.1.3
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

Use this for Windows, other Linux distributions, the newest changes, or to change simpipe itself. Install Rust 1.87 or newer (1.96 or newer for the desktop app) with [rustup](https://rustup.rs), then:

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

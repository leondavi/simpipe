---
title: Quick start
description: Install Rust, build simpipe, run a first benchmark, open the GUI and write a first Python script.
lede: From a fresh machine to your first top-down breakdown in about five minutes. You need Rust 1.82 or newer and, for the Python API, Python 3.9 or newer.
---

## 1. Install Rust

simpipe is written in Rust. If you do not have it yet, install it with [rustup](https://rustup.rs), the official installer:

```shell
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
rustc --version        # 1.82 or newer
```

:::note Linux desktop dependencies
The command-line tool and the Python package need nothing else. To build the GUI on Linux, install the windowing libraries first, for example on Debian or Ubuntu: `sudo apt-get install -y libxkbcommon-dev libgtk-3-dev`. macOS and Windows need no extra packages.
:::

## 2. Build simpipe

```shell
git clone https://github.com/leondavi/simpipe
cd simpipe
cargo build --release -p simpipe-cli
```

The first build downloads dependencies and takes a minute or two. The result is a single executable, `target/release/simpipe`. You can copy it anywhere on your `PATH`, or call it by its path as the examples below do.

## 3. Run your first benchmark

The repository ships prebuilt static Linux binaries of CoreMark, Dhrystone and 17 Embench-IoT programs for RISC-V and x86-64. Run CoreMark on a 4-wide out-of-order core:

```shell
./target/release/simpipe run examples/bin/riscv/coremark -p ooo-medium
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
cycles        : 1395147
instructions  : 3553404
IPC           : 2.5470
host time     : 0.821s (4325.9 KIPS)
--- core 0 [ooo]
  IPC 2.5470  CPI 0.3926  uops 3553404  squashed 2955
  branches 750483  mispredicts 5676  MPKI 1.60  accuracy 99.24%
  top-down: retiring 63.7%  bad-spec 6.9%  frontend 15.1%  backend-mem 8.7%  backend-core 5.7%
  avg ROB occ 59.3  IQ occ 32.0  avg load latency 4.0  store->load forwards 37793
l1i   accesses     421763  miss rate   0.03%  MPKI    0.04  mshr-merge 94  prefetch 210/192 useful
l1d   accesses     794454  miss rate   0.07%  MPKI    0.16  mshr-merge 484  prefetch 46/33 useful
l2    accesses        148  miss rate  86.49%  MPKI    0.04  mshr-merge 20  prefetch 106/40 useful
l3    accesses        108  miss rate 100.00%  MPKI    0.03  mshr-merge 0  prefetch 0/0 useful
dram  reads 417  writes 0  row-hit 93.5%  avg latency 90.4
warning: unimplemented syscalls returned -ENOSYS: 123 (x1) (stop instead with -s sim.strict_syscalls=true)
```

:::warning "ERROR! Must execute for at least 10 secs" is expected
CoreMark refuses to publish an official score for a run shorter than ten seconds. The bundled build runs only 10 iterations so that detailed simulation stays fast. The run is correct when the four CRCs read `0xe9f5`, `0xe714`, `0x1fd7` and `0x8e3a`, as above.
:::

The last line is a warning, not an error: the program made one system call that simpipe does not implement (number 123, `sched_getaffinity`), which returned `-ENOSYS` to the program and is counted in `unknown_syscalls` in the JSON statistics; add `-s sim.strict_syscalls=true` to stop the run there instead.

Here is how to read the most important lines. The [understanding results](results.html) page explains all of them.

| Line | Meaning |
|---|---|
| `cycles`, `instructions`, `IPC` | 3.55 million instructions in 1.40 million cycles: 2.55 instructions per cycle |
| `branches ... MPKI 1.60` | 1.60 branch mispredictions per thousand instructions; TAGE predicts 99.24% of branches correctly |
| `top-down` | Where the issue slots went: 64% did useful work, 15% were lost waiting for the front end, 9% waiting for memory |
| `l1d ... miss rate 0.07%` | CoreMark's data fits in the 32 KiB L1 data cache |

Now change one thing and run again. Try the scalar in-order core, or give the out-of-order core a smaller window:

```shell
./target/release/simpipe run examples/bin/riscv/coremark -p inorder-scalar -q
./target/release/simpipe run examples/bin/riscv/coremark -p ooo-medium -s ooo.rob_size=32 -q
```

`-q` prints only the summary line. `-s` overrides any parameter by its dotted path.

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
./target/release/simpipe run hello.s
```

The first line of the output is `Hello from simpipe!`, followed by the report. The [running programs](running-programs.html) page shows how to compile C for RISC-V and x86-64.

## 5. Open the GUI

```shell
cargo run --release -p simpipe-ui
```

The welcome screen lists built-in demos and the bundled benchmarks. Click a card: the program loads and runs at a speed you can follow, and every view fills in live. Open the **Pipeline** tab to see each instruction move through the stages. The [GUI tour](gui.html) explains every view.

<figure class="shot"><a href="../assets/screenshots/00-home.png"><img src="../assets/screenshots/00-home.png" width="1600" height="900" loading="lazy" alt="The simpipe welcome screen with built-in demo cards and the bundled CoreMark, Dhrystone and Embench-IoT benchmarks"></a><figcaption>The welcome screen. Click any card to load and run it.</figcaption></figure>

You can also open a file directly: `cargo run --release -p simpipe-ui -- examples/gpu/saxpy.simt`.

## 6. Your first Python script

The Python package wraps the same engine. Build it into your active Python environment with [maturin](https://www.maturin.rs):

```shell
python3 -m venv .venv && source .venv/bin/activate
pip install maturin
maturin develop --release
```

Then compare how much instruction-level parallelism each core extracts from the bundled `dep_chain.s` demo:

```python title="first.py"
import simpipe as sp

for preset in ["inorder-scalar", "inorder-dual", "ooo-small", "ooo-medium", "ooo-large"]:
    st = sp.run("examples/riscv/dep_chain.s", preset)
    print(f"{preset:15} IPC {st.ipc:.2f}  cycles {st.cycles}")
```

```output
inorder-scalar  IPC 1.00  cycles 40161
inorder-dual    IPC 1.32  cycles 30248
ooo-small       IPC 1.52  cycles 26367
ooo-medium      IPC 1.81  cycles 22148
ooo-large       IPC 1.99  cycles 20150
```

Half of `dep_chain.s` is one long chain of dependent adds that no machine can speed up; the other half has eight independent chains that a wider out-of-order core can overlap. The [Python guide](python.html) covers configurations, sweeps and statistics in depth.

## Where to go next

<div class="cards">
<a class="card" href="gui.html"><svg class="icon" aria-hidden="true"><use href="#i-window"/></svg><span><strong>GUI tour</strong><span>Read the pipeline diagram and the dashboards.</span></span></a>
<a class="card" href="running-programs.html"><svg class="icon" aria-hidden="true"><use href="#i-terminal"/></svg><span><strong>Running programs</strong><span>Benchmarks, assembly, C with zig, ROI markers.</span></span></a>
<a class="card" href="results.html"><svg class="icon" aria-hidden="true"><use href="#i-chart"/></svg><span><strong>Understanding results</strong><span>IPC, top-down, MPKI and cache statistics explained.</span></span></a>
<a class="card" href="gpu-simt.html"><svg class="icon" aria-hidden="true"><use href="#i-gpu"/></svg><span><strong>GPU programming</strong><span>Your first SIMT kernel.</span></span></a>
</div>

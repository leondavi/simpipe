---
title: GUI tour
description: A guided tour of the simpipe desktop app - home screen, pipeline view, dashboard, code hot spots, memory, sweeps, A/B comparison, exports, GPU mode, settings and keyboard shortcuts.
lede: The simpipe desktop app shows the machine at work. The simulation runs on a background thread, so the interface stays responsive even at full speed. This page walks through every view and explains how to read it.
---

## Starting the app

Install simpipe with one command (`curl -fsSL https://leondavi.github.io/simpipe/install.sh | sh`, see the [quick start](quick-start.html)). The app is then **simpipe** in Applications on macOS and in the application menu on Linux, or from a terminal:

```shell
simpipe-ui                  # Linux
open -a simpipe             # macOS
# or open a program or kernel straight away (Linux)
simpipe-ui prog.elf
simpipe-ui kernel.simt
```

From a source checkout, `cargo run --release -p simpipe-ui` builds and starts it, and `cargo run --release -p simpipe-ui -- examples/gpu/vector_add.simt` opens a kernel.

## The window at a glance

<figure class="shot"><a href="../assets/screenshots/01-cpu-dashboard.png"><img src="../assets/screenshots/01-cpu-dashboard.png" width="1600" height="900" loading="lazy" alt="The simpipe window in CPU mode showing the dashboard after running CoreMark: KPI tiles, top-down bar, dispatch stalls and IPC over time"></a><figcaption>CPU mode after a CoreMark run. Click any screenshot to open it full size.</figcaption></figure>

| Area | What it holds |
|---|---|
| **Top bar** | The **CPU / GPU** mode switch, the **Program** picker, the **Machine** (preset) picker, the run controls (**Run**, **Step**, reset), the speed control, live cycle and IPC counters, and the **More** menu (files, recent files, exports, Compare, Settings) |
| **Left panel** | The machine configuration: every parameter of the current preset, grouped and searchable |
| **Tabs** | The views described below. In CPU mode: Home, Dashboard, Architecture, Pipeline, Code, Registers, Memory, Console, Sweep, Compare. In GPU mode: Home, Kernel, Launch, GPU Dashboard, Architecture, Buffers, Console |
| **Metrics strip** | The key numbers of the current run, always visible: IPC, CPI, cycles, instructions, branch MPKI, prediction accuracy, miss rates, load latency |
| **Status bar** | Run state, program, ISA and preset, and the host simulation speed |

## Home and running a benchmark

<figure class="shot"><a href="../assets/screenshots/00-home.png"><img src="../assets/screenshots/00-home.png" width="1600" height="900" loading="lazy" alt="Home tab with built-in demo cards (ILP, branchy, pointer chase, store-to-load forwarding) and open-source benchmark cards"></a><figcaption>Home: built-in demos first, then the bundled open-source benchmarks.</figcaption></figure>

The Home tab is the fastest way in. Each **built-in demo** is a small RISC-V program that makes one idea visible (instruction-level parallelism, unpredictable branches, memory latency, store-to-load forwarding). The **open-source benchmarks** are CoreMark, Dhrystone and the Embench-IoT suite.

{.steps}
1. **Pick a machine.** Choose a preset in the **Machine** picker, for example `ooo-medium`.
2. **Click a card.** The program loads and starts running at a watchable speed.
3. **Watch the views fill in.** Switch tabs while it runs: everything updates live.
4. **Change the speed.** The speed control offers step-by-step speeds (1 cycle per second, 1 instruction per second), watchable speeds (1K to 100K cycles per second) and fast speeds up to **Max**.
5. **Run again or compare.** When the program exits, a banner shows the exit code, cycles, instructions and IPC. Change a parameter in the left panel, press **Apply & reset**, and run again.

## Pipeline view

The Pipeline tab is a Konata-style diagram of the most recent micro-ops. Each row is one micro-op, oldest at the top, and time runs from left to right in cycles. The coloured segments show which stage the micro-op was in during each cycle.

<figure class="shot"><a href="../assets/screenshots/02-cpu-pipeline.png"><img src="../assets/screenshots/02-cpu-pipeline.png" width="1600" height="900" loading="lazy" alt="Pipeline view: rows of micro-ops with coloured stage segments, mispredicted branch markers and dashed redirect lines"></a><figcaption>The pipeline view of an out-of-order core running CoreMark.</figcaption></figure>

### What the letters mean

| Letter | Stage | What is happening |
|---|---|---|
| **F** | Fetch | The instruction was fetched from the I-cache into the fetch buffer |
| **D** | Decode | It is in the decode pipeline (the front-end depth) |
| **Q** | Issue queue | Renamed and dispatched; waiting in the issue queue for its operands and a functional unit |
| **X** | Execute | Executing in a functional unit, or waiting for memory if it is a load |
| **C** | Wait to retire | Finished executing; waiting for older instructions so it can retire in program order |
| **R** | Retire | Retired (committed) |

<figure class="diagram">
<svg viewBox="0 8 600 236" role="img" aria-labelledby="pv-t pv-d">
<title id="pv-t">How to read the pipeline diagram</title>
<desc id="pv-d">Five example rows. A load spends a long time in execute because it misses in the cache (long-latency load, highlighted orange). An add that depends on it waits in the issue queue until the load completes. An independent add executes early and then waits to retire. A mispredicted branch is marked with a red triangle; a dashed line marks where it resolves, and the next instruction is fetched only after that.</desc>
<g font-family="var(--font-mono)">
<text x="0" y="34" class="a-m" style="font-family:var(--font-mono)">ld a0, 0(a0)</text>
<rect x="190" y="22" width="30" height="16" rx="3" class="st-f"/><text x="194" y="34" class="st-letter">F</text>
<rect x="222" y="22" width="30" height="16" rx="3" class="st-d"/><text x="226" y="34" class="st-letter">D</text>
<rect x="254" y="22" width="14" height="16" rx="3" class="st-q"/><text x="257" y="34" class="st-letter st-letter--light">Q</text>
<rect x="270" y="22" width="230" height="16" rx="3" class="st-long"/><text x="274" y="34" class="st-letter">X</text>
<text x="386" y="34" class="st-letter" text-anchor="middle">long-latency load (cache miss)</text>
<rect x="502" y="22" width="14" height="16" rx="3" class="st-r"/><text x="505" y="34" class="st-letter">R</text>

<text x="0" y="66" class="a-m" style="font-family:var(--font-mono)">add a1, a0, a2</text>
<rect x="190" y="54" width="30" height="16" rx="3" class="st-f"/><text x="194" y="66" class="st-letter">F</text>
<rect x="222" y="54" width="30" height="16" rx="3" class="st-d"/><text x="226" y="66" class="st-letter">D</text>
<rect x="254" y="54" width="246" height="16" rx="3" class="st-q"/><text x="258" y="66" class="st-letter st-letter--light">Q</text>
<text x="378" y="66" class="st-letter st-letter--light" text-anchor="middle">waits for a0</text>
<rect x="502" y="54" width="14" height="16" rx="3" class="st-x"/><text x="505" y="66" class="st-letter">X</text>
<rect x="518" y="54" width="14" height="16" rx="3" class="st-r"/><text x="521" y="66" class="st-letter">R</text>

<text x="0" y="98" class="a-m" style="font-family:var(--font-mono)">addi a3, a3, 1</text>
<rect x="206" y="86" width="30" height="16" rx="3" class="st-f"/><text x="210" y="98" class="st-letter">F</text>
<rect x="238" y="86" width="30" height="16" rx="3" class="st-d"/><text x="242" y="98" class="st-letter">D</text>
<rect x="270" y="86" width="14" height="16" rx="3" class="st-q"/><text x="273" y="98" class="st-letter st-letter--light">Q</text>
<rect x="286" y="86" width="14" height="16" rx="3" class="st-x"/><text x="289" y="98" class="st-letter">X</text>
<rect x="302" y="86" width="228" height="16" rx="3" class="st-c"/><text x="306" y="98" class="st-letter st-letter--light">C</text>
<text x="416" y="98" class="st-letter st-letter--light" text-anchor="middle">done early, retires in order</text>
<rect x="532" y="86" width="14" height="16" rx="3" class="st-r"/><text x="535" y="98" class="st-letter">R</text>

<text x="0" y="130" class="a-m" style="font-family:var(--font-mono)">bne a3, a4, loop</text>
<path d="M196 122l9 6-9 6z" fill="var(--rose)"/>
<rect x="206" y="118" width="30" height="16" rx="3" class="st-f"/><text x="210" y="130" class="st-letter">F</text>
<rect x="238" y="118" width="30" height="16" rx="3" class="st-d"/><text x="242" y="130" class="st-letter">D</text>
<rect x="270" y="118" width="14" height="16" rx="3" class="st-q"/><text x="273" y="130" class="st-letter st-letter--light">Q</text>
<rect x="286" y="118" width="14" height="16" rx="3" class="st-x"/><text x="289" y="130" class="st-letter">X</text>
<rect x="302" y="118" width="244" height="16" rx="3" class="st-c"/><text x="306" y="130" class="st-letter st-letter--light">C</text>
<rect x="548" y="118" width="14" height="16" rx="3" class="st-r"/><text x="551" y="130" class="st-letter">R</text>
<path d="M300 140V196" stroke="var(--rose)" stroke-width="1.5" stroke-dasharray="4 3" fill="none"/>

<text x="0" y="162" class="a-m" style="font-family:var(--font-mono)">lw t0, 8(sp)</text>
<rect x="318" y="150" width="30" height="16" rx="3" class="st-f"/><text x="322" y="162" class="st-letter">F</text>
<rect x="350" y="150" width="30" height="16" rx="3" class="st-d"/><text x="354" y="162" class="st-letter">D</text>
<rect x="382" y="150" width="14" height="16" rx="3" class="st-q"/><text x="385" y="162" class="st-letter st-letter--light">Q</text>
<rect x="398" y="150" width="62" height="16" rx="3" class="st-x"/><text x="402" y="162" class="st-letter">X</text>
<rect x="462" y="150" width="100" height="16" rx="3" class="st-c"/><text x="466" y="162" class="st-letter st-letter--light">C</text>
<rect x="564" y="150" width="14" height="16" rx="3" class="st-r"/><text x="567" y="162" class="st-letter">R</text>
</g>
<text x="306" y="214" class="a-m" style="fill:var(--rose)">branch resolves: correct path fetched only now</text>
<path d="M190 222H598" class="a-line"/><text x="598" y="238" class="a-m" text-anchor="end">time (cycles)</text>
</svg>
<figcaption>An illustrative pipeline diagram with the patterns you will see most often.</figcaption>
</figure>

### Patterns to look for

- **A staircase of short rows** means the machine is streaming: instructions enter and leave every cycle. The steeper the staircase, the higher the IPC.
- **Long orange execute segments** are *long-latency loads*: execute took 20 or more cycles, which almost always means a cache miss. Rows below them that sit in **Q** are waiting for the loaded value.
- **Long C segments** are instructions that finished early but must wait for an older, slower instruction to retire. On an out-of-order core this is normal and harmless: it is the window doing its job.
- **A red triangle** marks a *mispredicted branch*. A dashed line drops from the point where it resolved. Fetch was blocked until then, so the next row starts after the line: the gap is the misprediction cost.
- **Hatched red rows** were *squashed*: by a memory-order violation (and re-fetched), or because they were on the wrong path of a misprediction (with `ooo.wrong_path` on). Enable the **Squashed** checkbox to see them.

Hover over any row for the details: PC, disassembly, the cycle each stage started, execute latency and memory latency. Click a row to pin the tooltip. **Follow** keeps the newest micro-ops in view, **Fit** zooms to the whole window, **Compact / Default / Large** change the row height, and <kbd>Ctrl</kbd> + mouse wheel zooms the time axis. **Export Kanata** saves the window as a log for the [Konata](https://github.com/shioyadan/Konata) viewer.

### Filtering instructions

The filter row under the toolbar narrows the diagram to the micro-ops you care about. The toolbar then shows how many of the recorded micro-ops match.

- **Text query.** Type one or more words; a micro-op must match all of them. A word matches a mnemonic or its prefix (`add`, `ld`, `beq` also finds `beqz`), a whole register or operand (`a0`, `sp`), a PC (`0x10074`, or four or more hex digits), the enclosing function (`main`) or a class (`load`, `int_div`, `fp_add`). Start a word with `!` to exclude it, for example `!nop`. <kbd>Ctrl/Cmd</kbd>+<kbd>F</kbd> focuses the box and <kbd>Esc</kbd> clears it.
- **Instruction groups.** Loads, Stores, Branches, Integer, Mul/Div, FP/SIMD and System. Select several chips to combine groups.
- **Attributes.** Only **Mispredicted** branches, only **Long latency** loads (20 or more cycles), or only **Squashed** micro-ops. On a multithreaded core, **T0**, **T1** and so on keep a single hardware thread.
- **Hide or Dim.** Hide removes non-matching micro-ops so the matches sit next to each other. Dim keeps every row in place and fades the others, so you still see the timing context around each match.

The filter applies to the recorded window (the most recent micro-ops), and **Clear** shows everything again.

:::tip Step through the pipeline
Pause the run, then press <kbd>S</kbd> to advance one cycle (or one instruction with <kbd>Shift</kbd>+<kbd>S</kbd>). Micro-ops that just entered a new stage glow briefly, which makes the effect of a single cycle easy to see. Clicking **Step** again offers larger steps (10 to 100,000).
:::

## Dashboard and top-down analysis

The Dashboard summarizes the run. The tiles at the top show IPC, CPI, instructions, cycles, branch MPKI, prediction accuracy, L1D and L2 miss rates and average load latency.

**Top-down analysis** splits every issue slot into five categories: *retiring* (useful work), *bad speculation* (slots lost to mispredictions), *frontend* (no instructions available to issue), *backend memory* (waiting on loads) and *backend core* (waiting on execution resources or dependencies). The largest non-retiring category tells you where to look first. The [understanding results](results.html#top-down-analysis) page explains each category with examples.

**Dispatch stalls** count the cycles in which rename could not dispatch, by reason: fetch empty, issue queue full, ROB full, load or store queue full, physical registers exhausted, mispredict recovery, I-cache stall, serializing instructions. A large *ROB full* share on a memory-bound program, for example, says a bigger window would help.

The time series on the right plot **IPC over time** (per interval and cumulative), the L1D miss rate and branch MPKI. Program phases show up as plateaus and steps. The small export button at the top right of each plot saves it as a PNG image or an SVG figure (see [Exporting results and figures](#exporting-results-and-figures)).

## Architecture view

The Architecture tab draws the simulated machine as a die seen from above: every block is placed like a floorplan (caches large, execution lanes small), and its colour shows how busy it is. The picture follows the configuration, so a wider core gets more decoder lanes and issue ports, a bigger ROB gets a taller block, and a machine without an L3 has none. It updates live while the simulation runs.

<figure class="shot"><a href="../assets/screenshots/17-cpu-architecture.png"><img src="../assets/screenshots/17-cpu-architecture.png" width="1600" height="900" loading="lazy" alt="Architecture tab: a top view of an out-of-order core with its front end, out-of-order window, issue ports, load/store unit, L2, L3 and memory controller, each block coloured by utilization"></a><figcaption>An out-of-order core, its caches and memory controller, coloured by utilization.</figcaption></figure>

**Colours.** Idle blocks are a cool steel blue. As a block gets busier it turns teal, amber, orange and red, and a saturated block is a dark red-brown that glows. The colours get darker as they get hotter, so the order also reads in grayscale. The legend under the die gives the scale.

**What "busy" means.** Every block reports a utilization between 0 and 100%:

| Block | Utilization |
|---|---|
| Fetch | cycles in which fetch delivered micro-ops / cycles |
| Decoder, rename and issue lanes | cycles in which at least that many micro-ops passed / cycles (lane 1 is busiest) |
| ROB, scheduler, load and store queues, store buffer, fetch buffer | mean occupancy / capacity |
| Physical register files (integer, FP, and vector when the core has a vector unit) | mean renamed registers in use / registers left for renaming (the physical registers less the ISA's architectural ones: RISC-V 31 integer, 32 FP and 32 vector; x86-64 17 integer with RFLAGS and 16 XMM) |
| Issue ports (one column per functional unit) | busy cycles / cycles |
| Commit | committed micro-ops / (cycles x commit width) |
| Direction predictor, BTB, return stack | predictions / (cycles x fetch blocks per cycle) |
| In-order hardware threads | the thread's issued micro-ops / (cycles x issue width): the threads' figures add up to the issue slots used |
| In-order execute stages | issued micro-ops / (cycles x issue width): every micro-op passes each stage in turn, so the stages read alike |
| Caches | accesses / (cycles x ports); a sliced L3 counts all its slices (ports x slices) |
| L3 slices (chip view) | the slice's accesses / (cycles x its ports) |
| Interconnect (ring, mesh or crossbar, chip view) | flits / (cycles x links): a link carries one flit per cycle |
| Memory controller | DRAM data-bus busy cycles / (cycles x channels); a controller of the chip view is one channel: its busy cycles / cycles |

A thin bar along the bottom of a cache shows its MSHR occupancy (blue); on the branch predictor it shows the mispredict rate (red, full at 20%). Hover any block for its exact numbers, or click it to pin a card: its large figure is the exact value the colour stands for (the utilization, or in Power mode the power relative to the hottest block), with a sparkline of its recent history. Wires carry moving light pulses whose speed and density follow the traffic on that link: fetched micro-ops, the issue bus, loads and stores, and the requests one cache level sends to the next (misses that fetch a line, prefetches and write-backs) over the next level's ports, or, into DRAM, the lines they move over the DRAM's bandwidth.

**Busy time booked ahead.** The memory system books a DRAM transfer when it schedules it, which can be ahead of the simulated time (writes drained after a GPU kernel ends, for example). The DRAM blocks count only the busy cycles that have elapsed at each snapshot. Functional units, the in-order store buffer and the GPU's local memory book their whole occupancy when an operation issues; what that moves between windows is at most one operation's latency per unit, which a window of millions of cycles does not show, and a reading never exceeds 100%.

**Live or whole run.** *Live* shows what the simulation did during the last 0.3 seconds of wall-clock time (between the newest statistics snapshot and one taken 0.3 s earlier), so you see program phases come and go: a memory-bound phase lights up the caches and the memory controller while the core cools, a compute phase heats the issue ports. Just after a start, when there is less history than that, it covers the run since the first snapshot. How many simulated cycles 0.3 s holds depends on the host's speed, so Live screenshots differ from machine to machine; *Whole run* (`,whole` in screenshot mode) is reproducible. *Whole run* shows averages since the start. When the run is paused or finished, the picture holds still.

**Power.** The **Utilization / Power** switch recolours the blocks by power instead: each block's share of the energy spent in the window (live or whole run), from the [first-order energy model](energy.html), with the same palette. The block with the most power is drawn hottest and the others in proportion; the hover card gives a block's average power in milliwatts and its share of the total, and the corner shows the chip's average power. Every energy component is counted exactly once: a structure drawn as several blocks (decoder lanes, issue ports, the two crossbar halves) shares its energy among them, the energy of a sliced L2 or L3 is the slices' own (the GPU's L2 is split by the slices' accesses), and the DRAM's is split among the channels by their busy cycles. Components without a block of their own, the clock above all, are shared among the blocks of their core (or CU, or the memory side) in proportion to the blocks' own energy, so the blocks of a view add up to the energy of what it shows. A core tile drawn around a miniature carries no power of its own (its blocks do; its hover card gives the core's total), and the in-order execute stages and the interconnect, which the energy model does not price, stay cool.

**Several cores.** With more than one core, the **Chip** view shows every core as a tile with a miniature of its floorplan, around the shared L3 and the memory controllers (one per DRAM channel); click a tile (or pick **Core**) to open that core. When the L3 is sliced (`mem.noc`), the chip view draws each slice, between two bands of the ring, mesh or crossbar that links them to the cores. With many cores the tiles become too small for a miniature and are drawn as one block each, coloured by the core's issue-slot use, with the core's L2 as a strip. Double-click the background to return to the chip.

**GPU.** In GPU mode the **Device** view shows the compute units (CUs) in clusters on both sides of the L2, with the memory controllers (one per DRAM channel) along the top and bottom edges. A CU tile's colour is its issue-slot use; the strip along its bottom shows its ALU, SFU and LD/ST pipelines, and its matrix units when the configuration has any. Click a tile (or pick **CU**) to open one compute unit: its Sub-Group (SG) schedulers, register file, ALU, SFU and LD/ST pipelines (one column per unit, with its SIMD lanes), matrix units, local memory banks, L1 data cache and barrier unit. Under MIMD the schedulers become an array of scalar cores and every SIMD lane a scalar unit. The wire from the LD/ST pipelines to the L1 carries every global memory sector request; the wire from the L1 to the crossbar port, and the cluster links, carry only what goes on to the L2 (L1 misses, stores and atomics). Both are measured against what the LD/ST units can send (one 128-byte segment per unit per cycle), or, with a bandwidth-limited crossbar (`xbar.port_bytes`), as bytes through the CUs' ports over the port bandwidth.

<figure class="shot"><a href="../assets/screenshots/18-gpu-architecture.png"><img src="../assets/screenshots/18-gpu-architecture.png" width="1600" height="900" loading="lazy" alt="Architecture tab in GPU mode: compute-unit tiles around a central L2, memory controllers along the edges"></a><figcaption>A GPU device: compute units around the L2, memory controllers along the edges.</figcaption></figure>

## Code and hot spots

<figure class="shot"><a href="../assets/screenshots/03-cpu-code.png"><img src="../assets/screenshots/03-cpu-code.png" width="1600" height="900" loading="lazy" alt="Code tab with disassembly, execution counts and stall cycles, and a hot-spot list on the right"></a><figcaption>Disassembly with per-instruction execution counts and stall cycles, and the hot-spot ranking.</figcaption></figure>

The Code tab shows the disassembly around the current PC with symbol names. Two columns are filled in as the program runs: **EXEC**, how many times each instruction committed, and **STALL CYC**, how many cycles it spent blocking retirement at the head of the ROB. **Hot spots** ranks the instructions by their share of stall cycles: these are the instructions that cost time. Each hot spot also shows its L1D (and L2) misses, how often it was mispredicted and what its stall cycles mostly waited for (L1, L2, L3, DRAM, the store buffer or the core); the [per-instruction profile](results.html#per-instruction-profile) section explains the fields. In CoreMark they are byte and word loads in the list-processing code. **Follow PC** keeps the view on the instruction being executed.

## Registers

The Registers tab shows the architectural register file of each thread in hexadecimal and decimal. Registers that changed in the last step are highlighted, which is useful when you single-step a small assembly program.

## Memory

<figure class="shot"><a href="../assets/screenshots/05-cpu-memory.png"><img src="../assets/screenshots/05-cpu-memory.png" width="1600" height="900" loading="lazy" alt="Memory tab: hierarchy diagram with L1I, L1D, L2, L3 and DRAM boxes coloured by miss rate, and a cache statistics table"></a><figcaption>The memory hierarchy, coloured by miss rate, with the full cache table below.</figcaption></figure>

The Memory tab draws the hierarchy as one tree per core: each core's L1 instruction and data caches feed its private L2, and the L2s feed the shared L3 (when configured) and DRAM. With many cores, each core's two L1 caches share one card so that the whole machine fits; beyond about six cores the diagram scrolls sideways. Each box shows the cache's size, associativity and latency. The bar in each box is green for hits and orange for misses, and the arrows carry the miss counts down to DRAM. The table below lists accesses, hits, misses, miss rate, MPKI, MSHR merges, MSHR and port stall cycles, writebacks, and prefetches issued and useful. DRAM shows reads, row-buffer hit rate and average latency.

:::note A high L2 miss rate is not always bad
In the CoreMark screenshot the L2 misses most of its accesses (86%), yet the program barely notices: the L1 filters almost everything and the L2 sees only a few hundred accesses. Always read miss rates together with MPKI (misses per thousand instructions). See [understanding results](results.html#miss-rate-and-mpki).
:::

## Console

The Console shows the program's output (stdout and stderr) and an event log: program loaded, configuration applied, run finished, errors. If a program fails, the error and the PC where it happened appear here.

## Sweep

<figure class="shot"><a href="../assets/screenshots/07-cpu-sweep.png"><img src="../assets/screenshots/07-cpu-sweep.png" width="1600" height="900" loading="lazy" alt="Sweep tab with parameter, values, instruction limit and metric fields"></a><figcaption>Sweep any parameter and plot the result.</figcaption></figure>

The Sweep tab runs the loaded program once per value of a parameter, in parallel, and plots the chosen metric. Pick a **Parameter** (any dotted path, for example `ooo.rob_size`), enter **Values** separated by commas (or use the *Powers of two* helper), set an **Instruction limit** to keep runs short (0 runs to completion), choose one or two **Metrics**, and press **Run sweep**. Results can be exported to CSV.

## Comparing two runs (A/B)

<figure class="shot"><a href="../assets/screenshots/19-cpu-compare.png"><img src="../assets/screenshots/19-cpu-compare.png" width="1600" height="900" loading="lazy" alt="Compare tab: CoreMark on ooo-medium (A) and ooo-small (B), a speedup banner, a table of key statistics with differences, top-down bars for both runs and their IPC over time"></a><figcaption>Compare: the same program on two machines, side by side.</figcaption></figure>

The Compare tab puts two CPU runs side by side, **A** and **B**. Each side can come from:

- **Run A and B**: the loaded program, run on two configurations in parallel. For each side, pick the **Current configuration** (the left panel), a preset or a configuration file, and optionally type **overrides** such as `ooo.rob_size=64, mem.l1d.size_kb=16` (the same `key=value` paths as the CLI's `-s`). The **Instruction limit** keeps the runs short (0 runs the whole program).
- **Load JSON**: a statistics file written by `simpipe run --json` (also `--sample` results) or by the app's **Export statistics**.
- **Use current run**: the statistics of the run on screen (finished or not).

The banner sums up the result, for example *B is 1.956x slower than A (95.6% more cycles)*. When the runs committed different numbers of instructions it says so instead, since only IPC and rates then compare like for like.

The **Key statistics** table lists IPC, CPI, cycles and instructions; the top-down breakdown (as shares of the dispatch slots); branch MPKI and prediction accuracy; the miss rate and MPKI of every cache level; the average load latency; and DRAM reads, read latency and row-hit rate. Each row shows A, B, the difference **B - A** (in percentage points for percentages) and the relative change. Green marks an improvement, red a regression; counts that only describe the run (instructions, ROB occupancy) are not rated. The export button at the top of the table saves it as CSV.

On the right, **Over time** overlays the two runs' IPC, L1D miss rate, branch MPKI or ROB occupancy (A solid, B dashed), against committed instructions (so the same program phase lines up in both runs) or cycles. **Smooth** plots a moving average over about 5% of the run; the raw samples are short intervals and noisy. Below it, two stacked bars compare the top-down breakdowns. **Swap A and B** exchanges the sides. Recently loaded statistics files are also in **More &gt; Recent files**.

## Exporting results and figures

| What | How | Format |
|---|---|---|
| The run's statistics | **More &gt; Export statistics (JSON)**, or <kbd>Ctrl/Cmd</kbd>+<kbd>E</kbd> | The JSON of `simpipe run --json` (in GPU mode, of `simpipe gpu --json`). The Compare tab loads it back. Exporting before the run ends saves the statistics so far |
| A plot | The export button at the top right of a plot (Dashboard, Sweep, Compare): **Save as PNG image** or **Save as SVG figure** | PNG: the plot as on screen. SVG: a vector figure redrawn from the same data in a light, print-friendly style, ready for papers and slides |
| The window | **More &gt; Export window as PNG**, or <kbd>Ctrl/Cmd</kbd>+<kbd>Shift</kbd>+<kbd>E</kbd> | PNG of the whole window, at the screen's resolution |
| The comparison table | The export button of **Key statistics** in the Compare tab | CSV: one row per metric with A, B, the difference and the relative change |
| A sweep | **Export CSV** in the Sweep tab | CSV: one row per value |

## Settings, scale and session

<figure class="shot"><a href="../assets/screenshots/20-settings.png"><img src="../assets/screenshots/20-settings.png" width="1600" height="900" loading="lazy" alt="Settings window with interface scale buttons from 75% to 200%, session options and the list of keyboard shortcuts"></a><figcaption>Settings: interface scale, session options and every keyboard shortcut.</figcaption></figure>

Open **More &gt; Settings and all shortcuts** (<kbd>Ctrl/Cmd</kbd>+<kbd>,</kbd>).

- **Interface scale** enlarges or shrinks everything, text included, from 75% to 200%. <kbd>Ctrl/Cmd</kbd>+<kbd>Plus</kbd>, <kbd>Ctrl/Cmd</kbd>+<kbd>Minus</kbd> and <kbd>Ctrl/Cmd</kbd>+<kbd>0</kbd> change it from anywhere.
- **The session is kept between runs**: the machine configuration (preset and edits, CPU and GPU), the last program, the speed, the interface scale, the window size and the panel widths, and up to 12 recent files (programs, configurations and statistics files) in **More &gt; Recent files**. With **Reopen the last program at start** (on by default) the app loads it again, paused, ready to run. A program given on the command line takes its place.
- **Restore default settings** resets the scale and the session options; **Clear recent files** empties the list.

The session is stored in the app-data folder of the operating system (`~/Library/Application Support/simpipe` on macOS, `~/.local/share/simpipe` on Linux, `%APPDATA%\simpipe\data` on Windows). Deleting that folder starts the app afresh.

## The configuration panel

The left panel shows every parameter of the current machine, grouped like the configuration tree (core, out-of-order core, in-order core, branch predictor, caches, DRAM, simulation control). Hover a parameter for an explanation of what it does. Type in **Search parameters** to filter, for example `mshr` or `rob`.

Edited values are *pending* until you press **Apply & reset** (or <kbd>R</kbd>): the simulation restarts with the new configuration. **Revert** discards pending edits. The two icons at the bottom save the configuration to a file and load one; the files are the same TOML/JSON format the CLI and Python API read.

## GPU mode

Switch to **GPU** in the top bar. The left panel now holds the GPU configuration, with the theoretical occupancy of the current kernel and its limiting resource at the top.

<figure class="shot"><a href="../assets/screenshots/08-gpu-kernel.png"><img src="../assets/screenshots/08-gpu-kernel.png" width="1600" height="900" loading="lazy" alt="GPU Kernel tab: kernel source editor on the left and the assembled listing with reconvergence points on the right"></a><figcaption>Kernel: the source on the left, the assembled listing on the right.</figcaption></figure>

- **Kernel**: a source editor with syntax highlighting and the assembled listing, which shows register and shared-memory usage and the reconvergence point of every divergent branch. **Assemble** checks the kernel; **Save** writes it to a file. Pick a built-in kernel from the **Program** picker or open your own `.simt` file.
- **Launch**: the grid and Work-Group (WG) dimensions (up to 3-D), and the kernel arguments. Each buffer has a type (`f32`, `u32`, `i32`), an element count and an initial value (zeros, ones, iota, random). Scalars follow the buffers in parameter order. The **Execution model** selector runs the kernel as SIMT warps, with independent thread scheduling (ITS) or on MIMD cores, with the parameters of each model. Press **Launch kernel** (or <kbd>Ctrl/Cmd</kbd>+<kbd>Enter</kbd>).
- **GPU Dashboard**: cycles, IPC, thread instructions, achieved occupancy, SIMD efficiency, coalescing, bank conflicts and divergent branches; the issue-slot breakdown (issued, scoreboard, memory, pipeline, mem_throttle, barrier, idle, drained); occupancy and cache hit rates with a plain-language explanation of the limiter; a per-SM timeline and IPC per SM. An execution-model panel shows the model's own counters (reconvergences and yields under ITS, cores, collectives and merged requests under MIMD), a histogram of active lanes per issued warp instruction (SIMT and ITS) and a heatmap of every scheduler's or core's issue utilization. Under MIMD, core utilization replaces SIMD efficiency.
- **Buffers**: device memory contents after the launch, to check results.

<figure class="shot"><a href="../assets/screenshots/10-gpu-gpudashboard.png"><img src="../assets/screenshots/10-gpu-gpudashboard.png" width="1600" height="900" loading="lazy" alt="GPU dashboard with KPI tiles, issue-slot breakdown, occupancy and efficiency bars, timeline and IPC per SM"></a><figcaption>The GPU dashboard after a vector-add launch.</figcaption></figure>

**Stepping a launch.** A launch runs in steps of a chosen number of cycles, and every view (the GPU dashboard, the Architecture tab and the buffers) refreshes between steps. The **Launch** button in the top bar is a split button: the left part launches, then pauses and resumes (<kbd>Space</kbd>); the chevron opens the launch options: **Cycles per step** (1 to 100K; the current value is shown on the button), the speed (step by step, watch, max), **Step one chunk** (<kbd>S</kbd>) and **Restart with fresh buffers** (<kbd>R</kbd>). **Step** next to it advances a paused launch by one step, starting one if needed. Stepping never changes the results: a launch run in steps gives exactly the statistics and buffers of one run straight through.

The [GPU programming guide](gpu-simt.html) explains how to read these numbers and how to improve them.

## Importing programs

Use **File &gt; Import program** (in the **More** menu), press <kbd>Ctrl/Cmd</kbd>+<kbd>O</kbd>, or drag a file onto the window. The import wizard recognizes the file type and guides you through the remaining choices before the program loads. You can import:

- static Linux ELF executables for RISC-V (RV64GCV) or x86-64;
- RISC-V assembly (`.s`), assembled by the built-in assembler;
- self-contained x86-64 object files (`.o`);
- SIMT kernels (`.simt`), which switch the app to GPU mode;
- legacy gem5 CSV traces; use **Open gem5 trace directory** for a directory of `histtab_tid_*.csv` files.

**Open a file directly** in the same menu skips the wizard. The [running programs](running-programs.html) page explains how to build binaries that simpipe can run.

## Keyboard shortcuts

| Key | Action |
|---|---|
| <kbd>Space</kbd> | Run or pause; in GPU mode, launch, pause or resume the kernel |
| <kbd>S</kbd> | Step one cycle (or one instruction, if the step unit is set to Instr); in GPU mode, advance the launch by one step |
| <kbd>Shift</kbd>+<kbd>S</kbd> | Step one instruction |
| <kbd>R</kbd> | Reset, applying pending configuration changes; in GPU mode, restart the launch with fresh buffers |
| <kbd>Ctrl/Cmd</kbd>+<kbd>R</kbd> | Run or pause (launch, pause or resume in GPU mode), also while a button has the keyboard focus |
| <kbd>Ctrl/Cmd</kbd>+<kbd>O</kbd> | Import a program |
| <kbd>Ctrl/Cmd</kbd>+<kbd>E</kbd> | Export the run's statistics (JSON) |
| <kbd>Ctrl/Cmd</kbd>+<kbd>Shift</kbd>+<kbd>E</kbd> | Export the window as a PNG image |
| <kbd>Ctrl/Cmd</kbd>+<kbd>F</kbd> | Filter the pipeline diagram (Pipeline tab) |
| <kbd>Ctrl/Cmd</kbd>+<kbd>Enter</kbd> | Launch the kernel (GPU mode) |
| <kbd>Ctrl/Cmd</kbd>+<kbd>1</kbd> .. <kbd>8</kbd> | Go to the first .. eighth tab |
| <kbd>Ctrl/Cmd</kbd>+<kbd>9</kbd> | Go to the last tab (Compare in CPU mode) |
| <kbd>Ctrl</kbd>+<kbd>Tab</kbd> | Next tab (<kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>Tab</kbd>: previous) |
| <kbd>Ctrl/Cmd</kbd>+<kbd>,</kbd> | Settings |
| <kbd>Ctrl/Cmd</kbd>+<kbd>Plus</kbd> / <kbd>Minus</kbd> / <kbd>0</kbd> | Interface scale up, down, back to 100% |
| <kbd>Tab</kbd> / <kbd>Shift</kbd>+<kbd>Tab</kbd> | Move the keyboard focus between controls (buttons, pickers, tabs); the focused one has a blue ring |
| <kbd>Enter</kbd> or <kbd>Space</kbd> | Press the focused control |
| <kbd>Ctrl</kbd>+mouse wheel | Zoom the pipeline diagram |

Shortcuts are ignored while a text field has keyboard focus, so typing a parameter value never starts a run. Tooltips and menus show the shortcut of each control, and **Settings** lists them all. The **More** menu also has **Save configuration**, **Load configuration**, **Recent files**, the exports and **About, credits and citation**.

## Screenshots for papers and slides

Set `SIMPIPE_UI_SHOTS` to a directory and the app renders a screenshot of every view into it, at a fixed size, with a demo program loaded:

```shell
SIMPIPE_UI_SHOTS=shots cargo run --release -p simpipe-ui
```

Screenshot mode always starts from the defaults: it neither reads nor writes the saved session, so the shots look the same on every machine. Besides every tab it captures the import wizard, a single-step pipeline view, the Compare tab (the showcase program on its machine and on `ooo-small`, 2 million instructions each) and the Settings window. `SIMPIPE_UI_SHOTS_ONLY=architecture` limits the run to the tabs named (comma-separated; also `wizard`, `step`, `compare` and `settings`), and `SIMPIPE_UI_ARCH_VIEW` picks the Architecture tab's view (`chip`, `core:2`, `device`, `cu:5`, optionally followed by `,whole`, `,noflow` or `,power`). The GPU shots run the built-in vector add unless `SIMPIPE_UI_GPU_KERNEL` names a `.simt` file, launched as `SIMPIPE_UI_GPU_LAUNCH` says (for example `grid=4,4,1;block=32,1,1;scalars=64;buffers=u32:2048:ones,u32:2048:ones,f32:4096:zero`). `SIMPIPE_UI_VIDEO_ARCH=tour.mp4` records a one-minute tour of the Architecture tab (it needs `ffmpeg`); the simulations advance by scripted steps, so the recording looks the same on any machine.

---
title: GUI tour
description: A guided tour of the simpipe desktop app: the home screen, pipeline view, dashboard, code hot spots, memory, sweeps, A/B comparison, exports, GPU mode, settings and keyboard shortcuts.
lede: The desktop app lets you watch the simulated machine at work, from a single micro-op moving down the pipeline to sixteen cores sharing a program. The simulation runs on a background thread, so the interface stays responsive even at full speed. This page walks you through each view: what it shows, and when you'd reach for it.
---

## Starting the app

The one-line installer from the [quick start](quick-start.html) installs the app along with the CLI:

```shell
curl -fsSL https://github.com/leondavi/simpipe/releases/latest/download/install.sh | sh
```

On Windows, `irm https://github.com/leondavi/simpipe/releases/latest/download/install.ps1 | iex` in PowerShell does the same. Afterwards you'll find **simpipe** in Applications on macOS, in the application menu on Linux, and in the Start menu on Windows. To start it from a terminal:

```shell
simpipe-ui                  # Linux and Windows
open -a simpipe             # macOS
# or open a program or kernel straight away (Linux and Windows)
simpipe-ui prog.elf
simpipe-ui kernel.simt
```

Working from a source checkout instead? `cargo run --release -p simpipe-ui` builds and starts the app, and `cargo run --release -p simpipe-ui -- examples/gpu/vector_add.simt` opens it on a kernel.

### Graphics drivers, virtual machines and remote desktops

The app draws with the GPU through wgpu: Direct3D 12 on Windows, Metal on macOS and Vulkan on Linux, with OpenGL as wgpu's last choice. A machine without a usable graphics driver still gets a picture, drawn in software: Windows' Basic Render Driver, or Mesa's llvmpipe or lavapipe on Linux. If wgpu can't start at all, the app tries again with its own OpenGL renderer. If that fails too, it explains what happened (in a message box on Windows, in the terminal elsewhere).

To make the choice yourself, set these environment variables:

| Variable | Effect |
|---|---|
| `SIMPIPE_UI_SOFTWARE=1` | Draw in software even when a GPU is present (also sets `LIBGL_ALWAYS_SOFTWARE=1` for Mesa's OpenGL) |
| `SIMPIPE_UI_RENDERER=glow` | Use the OpenGL renderer only; `wgpu` uses wgpu only, without the fallback |
| `WGPU_BACKEND=dx12`, `vulkan`, `metal` or `gl` | The graphics API wgpu uses |
| `WGPU_POWER_PREF=high` or `low` | On a machine with two GPUs, prefer the discrete or the integrated one |

In PowerShell, set them with `$env:SIMPIPE_UI_SOFTWARE = "1"` before running `simpipe-ui`. The app follows each monitor's scale, even when you move the window between monitors with different scales, and the interface scale in [Settings](#settings-scale-and-session) applies on top.

## The window at a glance

<figure class="shot"><a href="../assets/screenshots/01-cpu-dashboard.png"><img src="../assets/screenshots/01-cpu-dashboard.png" width="1600" height="900" loading="lazy" alt="The simpipe window in CPU mode showing the dashboard after running CoreMark: KPI tiles, top-down bar, dispatch stalls and IPC over time"></a><figcaption>CPU mode after a CoreMark run. Click any screenshot to open it full size.</figcaption></figure>

| Area | What it holds |
|---|---|
| **Top bar** | The **CPU / GPU** mode switch, the **Program** picker, the **Machine** (preset) picker, the run controls (**Run**, **Step**, reset), the speed control, live cycle and IPC counters, the **Settings** button (the gear) and the **More** menu (files, recent files, exports, Compare, About) |
| **Left panel** | The machine configuration: every parameter of the current preset, grouped and searchable. In a narrow window (or at a large interface scale) it starts folded into a rail at the left edge; click the rail to open it, or the arrow in its header to fold it |
| **Tabs** | The views described below. In CPU mode: Home, Dashboard, Architecture, Pipeline, Cores, Code, Registers, Memory, Console, Events, Sweep, Compare. In GPU mode: Home, Kernel, Launch, GPU Dashboard, Architecture, Cores, Buffers, Console, Events. Tabs that do not fit the window's width are in the **+N** menu at the end of the row (a dot on it marks unread warnings or errors in Events) |
| **Metrics strip** | The key numbers of the current run, always visible: IPC, CPI, cycles, instructions, branch MPKI, prediction accuracy, miss rates, load latency |
| **Status bar** | Run state, program, ISA and preset, and the host simulation speed |

## Home and running a benchmark

<figure class="shot"><a href="../assets/screenshots/00-home.png"><img src="../assets/screenshots/00-home.png" width="1600" height="900" loading="lazy" alt="Home tab with built-in demo cards (ILP, branchy, pointer chase, store-to-load forwarding) and open-source benchmark cards"></a><figcaption>Home: built-in demos first, then the bundled open-source benchmarks.</figcaption></figure>

The Home tab is the fastest way in. Each **built-in demo** is a small RISC-V program that makes one idea visible (instruction-level parallelism, unpredictable branches, memory latency, store-to-load forwarding). The **open-source benchmarks** are CoreMark, Dhrystone and the Embench-IoT suite.

{.steps}
1. **Pick a machine.** Choose a preset in the **Machine** picker, for example `ooo-medium`.
2. **Click a card.** The program loads and starts running at a watchable speed.
3. **Watch the views fill in.** Switch tabs while it runs: everything updates live.
4. **Change the speed.** The speed control offers step-by-step speeds (1 cycle per second, 1 instruction per second), watchable speeds (100 to 100K cycles per second) and fast speeds up to **Max**.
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
Pause the run, then press <kbd>S</kbd> to advance one cycle (or one instruction with <kbd>Shift</kbd>+<kbd>S</kbd>). Micro-ops that just entered a new stage glow briefly, which makes the effect of a single cycle easy to see. **Step** in the top bar is a split button: its left part steps once, and its chevron offers larger steps (10 to 100,000).
:::

## Cores and threads

The Pipeline tab follows one core in fine detail. The **Cores** tab, right next to it, steps back and shows every core of the machine at once: what each hardware thread is running, the instruction at the head of its window and why it waits, how full the window is, and how fast the core commits.

Reach for it when a multithreaded program runs slower than you expected: you'll see which cores are busy, which threads are blocked, and what they're waiting on. The tab updates live while the simulation runs and after every step, and it keeps the final state when the run ends.

<figure class="shot"><a href="../assets/screenshots/22-cpu-cores-4core.png"><img src="../assets/screenshots/22-cpu-cores-4core.png" width="1600" height="900" loading="lazy" alt="Cores tab: four core cards with IPC rings, thread chips, program counters, occupancy bars and stall badges, and a sortable table of software threads with their placement over time"></a><figcaption>A producer-consumer program on four cores: one card per core, and the software threads below.</figcaption></figure>

**Core cards.** Each card shows the core's number, its model and its current stall: the top-down class of its last cycle (*Retiring*, *Front end*, *Bad speculation*, *Memory*, *Core bound*, *Serializing*, *Idle* or *Done*). The ring shows the core's IPC in the heat colours of the Architecture tab, cool when it commits little of its width and warm when it commits most of it. Beside the ring, one chip per hardware thread names what runs there (`tid 1003` for a software thread of a multithreaded process, `T0` otherwise), coloured by its state, followed by the address and disassembly of its oldest instruction in flight.

Three bars show how full the window is: ROB (reorder buffer), issue queue and load/store queues on an out-of-order core; operations in flight, fetch queues and store buffer on an in-order core. The white tick on each bar is its average over the whole run, so a bar far past its tick means the core is in an unusually busy phase. The footer gives the L1D and L2 miss rates and the branch MPKI. Hover over a card for a summary. With more than 16 cores the cards turn compact; **Cards / Compact** switches by hand.

**Live and whole run.** **Live** shows the IPC of the last sampling interval and the occupancy at this instant, which is what you want while watching program phases. **Whole run** shows the IPC and average occupancy since the start.

**Thread states.** The colours are the same everywhere in the tab, and the legend above the cards counts each state:

| State | Colour | Meaning |
|---|---|---|
| Running | green | Executing on a hardware context |
| Ready | blue | Runnable, waiting for a free context |
| Blocked | amber | Waiting on a futex (a lock, condition variable or join), whose address is shown |
| Sleeping | violet | Waiting for simulated time to pass (`nanosleep`, `clock_nanosleep`) |
| Exited | grey | Finished |
| Idle | slate | A context with no thread to run |

### A core in detail

Click a card (or move to it with the arrow keys and press <kbd>Enter</kbd>) to open its details, and press <kbd>Esc</kbd> to close them. A single-core run opens straight on its core. In a wide window the cards stay on the left, compact, so you can switch cores with one click.

<figure class="shot"><a href="../assets/screenshots/21-cpu-cores.png"><img src="../assets/screenshots/21-cpu-cores.png" width="1600" height="900" loading="lazy" alt="Cores tab for a single out-of-order core running CoreMark: figures, the hardware thread with its PC, the oldest instructions of the reorder buffer with their states, IPC and occupancy charts, recent PCs and private caches"></a><figcaption>One core running CoreMark: its hardware thread, the oldest instructions in flight, recent PCs and live charts.</figcaption></figure>

The details answer "what is this core doing, and why isn't it going faster?":

- **Hardware threads.** For each context: its state, the software thread on it, its oldest instruction in flight with the enclosing function (`core_list_find+0x1c`), its instructions and IPC, and the futex a blocked thread waits on. On an SMT core (`ooo.threads` > 1) each thread's row also has ROB, issue-queue and load/store-queue sparkbars, measured against its partition or the shared pool, and the tooltip lists the shares; the window below merges the oldest instructions of every thread in rename order. Hover for the architectural PC (the frontend executes ahead of commit), the stack pointer and the thread pointer.
- **Oldest instructions.** The head of the reorder buffer (or of an in-order thread's queues), oldest first. Each one shows where it is (*waiting for operands*, *ready to issue*, *executing*, *waiting on memory* with the level that serves it, *ready to commit*, *serializing*) and, in plain words, why it has not moved on: "missed in the cache, data comes from DRAM", "waits for 2 older instructions to issue".
- **Recent intervals.** The IPC and the three occupancies at the end of each of the last sampling intervals.
- **Recent PCs.** The last instructions the core committed, with their disassembly and function, the newest marked and function entries highlighted. They come from the pipeline recorder (`sim.pipeview_capacity`, always on in the app).
- **Private caches.** Miss rate and MPKI of the core's L1I, L1D and private L2.
- **Software threads on this core** (multithreaded runs): the threads running here, or that last ran here.

**Pipeline** (or <kbd>P</kbd>) opens the Pipeline tab on this core. With several cores, the Pipeline tab records whichever core you picked, here or in its own core picker, and **Export Kanata** follows it. **Code at PC** (or <kbd>C</kbd>) shows the disassembly at the core's oldest instruction.

<figure class="shot"><a href="../assets/screenshots/23-cpu-cores-16core.png"><img src="../assets/screenshots/23-cpu-cores-16core.png" width="1600" height="900" loading="lazy" alt="Cores tab with sixteen cores: compact cards on the left and the details of core 5 on the right"></a><figcaption>Sixteen cores of a stencil program: compact cards beside the details of one core.</figcaption></figure>

### Software threads

In a multithreaded run (`sim.multithreaded`) the table under the cards lists every thread of the process: its state, Linux thread id, the core it runs on (in brackets, the core it last ran on), its placement over time, its PC and function (or the futex it waits on), its instructions, and how often it was switched onto a context, migrated between cores and waited on a futex.

The **placement** strip is the quickest way to spot a scheduling problem. It draws one segment per stay on a core, coloured by core, from the start of the run to now. Gaps are times when the thread wasn't running. The app samples placement with each snapshot (about 14 per second while running), so a stay shorter than that can be missed, but the migration and dispatch counts in the table are exact. Click a column caption to sort, and pick a state above the table to filter. The line under the table totals the scheduler's context switches, preemptions, migrations and futex traffic, and the coherence directory's misses and invalidations.

You can get the same snapshot without the app: `Simulator.cores()` in Python returns it (see the [Python guide](python.html#simulator-run-step-and-inspect)), and `simpipe run --cores-report` prints a table of the cores and threads at the end of a run, after the report's multicore section listed in full.

### Cores in GPU mode: compute units, work-groups and sub-groups

In GPU mode the **Cores** tab (after **Architecture**) shows what every compute unit (CU) holds at this moment of the launch. It's where you answer questions such as "which work-groups are stuck at the barrier?" or "why is this sub-group not issuing?". The tab follows a stepped launch live, step by step or at full speed, and keeps the final state when the launch ends. Pause a launch (<kbd>Space</kbd>), or start one paused with **Step**, to read it at leisure.

<figure class="shot"><a href="../assets/screenshots/25-gpu-cores-live.png"><img src="../assets/screenshots/25-gpu-cores-live.png" width="1600" height="900" loading="lazy" alt="GPU Cores tab: a grid of 16 compute units with state bars and pipeline meters, the work-groups of CU 0 with barrier rings, its schedulers, and a table of its sub-groups with PC, instruction, active lanes, state and stall reason"></a><figcaption>A tiled matrix multiply on research-medium, paused at cycle 6,000: some work-groups gather at their barrier while others still load their tiles.</figcaption></figure>

The tab reads from top to bottom, from the whole device down to a single sub-group (SG):

- **The CU grid.** One tile per CU, from large tiles for a few CUs to compact cells for a hundred or more. The bar shows the CU's SG slots by state (ready, issued, stalled, at a barrier, done; the empty part is free). The meters show how busy its ALU, SFU, LD/ST and matrix pipelines were in the last cycle, and the number is its occupancy. Hover a tile for its counts, stall reasons, pipelines and L1. Click it, or focus the grid with <kbd>Tab</kbd> and use the arrow keys (<kbd>Home</kbd> and <kbd>End</kbd> jump to the first and last CU), to inspect it. The legend above the grid counts every SG of the launch by state.
- **The selected CU.** Occupancy, resident SGs and WGs, local memory and registers in use against the CU's capacity, L1 hit rate and MSHRs (miss status holding registers) in flight, IPC, and each pipeline's units busy now against its utilization so far.
- **Work-groups.** Every resident work-group (WG) with its position in the grid, the cycles since it was dispatched and the instructions its SGs issued. Its ring shows the synchronization point it is gathering at (SGs arrived over SGs expected), each kind in its own colour: a named barrier, a WG collective (`wgreduce`, `wgscan`, `wgbcast`) or the grid barrier of a cooperative launch. A WG with no synchronization point pending shows its SGs still running instead. Click a WG to list only its SGs.
- **Schedulers.** One row per scheduler: what its issue slot did in the last cycle (the SG it issued, or why it could not), its SGs as chips coloured by state (the one it issued last is outlined), and the breakdown of its issue slots since the launch started, in the colours of the GPU Dashboard.
- **Sub-groups.** One row per resident SG: its slot, WG and index, a state badge, the next instruction with its PC, the active lanes (32 or 64 tiny cells: active, inactive, exited), what it waits on, and its last PCs as a small trail (a jump back is a loop). "What it waits on" gives the arrivals of the barrier, collective or grid barrier it waits at, or the cycles until a memory or scoreboard wait clears. Order the rows **By WG** or **By scheduler**. Click a row, or focus the table and use the up and down arrows, for the SG's lanes, its divergence (the reconvergence stack under SIMT; the lane groups and convergence barriers under ITS) and its recent instructions; <kbd>Esc</kbd> clears the selection. The code button, <kbd>Enter</kbd> or **Show in Kernel** opens the Kernel listing at that PC. While a launch runs, the listing also marks how many SGs of the selected CU wait at each instruction.

Here is what a barrier looks like while it gathers. WG 0's ring reads 7/8: seven of its SGs already wait at `barrier.wait`, and the table shows the eighth (SG 0) still issuing its store with only a few lanes active, diverged by the tree step of the reduction. As soon as it arrives, the ring closes and all eight SGs resume.

<figure class="shot"><a href="../assets/screenshots/gpu-cores-barrier.png"><img src="../assets/screenshots/gpu-cores-barrier.png" width="1600" height="900" loading="lazy" alt="Cores tab during reduce_shared on edu-small: WG 0 has 7 of its 8 SGs waiting at barrier 0 while SG 0 still stores its partial sum with a few lanes active"></a><figcaption>reduce_shared on edu-small, paused at cycle 1,220: in WG 0, seven SGs wait at barrier 0 while SG 0 still stores its partial sum.</figcaption></figure>

Under MIMD the rows are threads and the schedulers are the scalar cores, each with its thread contexts. When the launch ends the tab opens on its **Last live view**, the WGs and SGs just before the end; **Final state** shows every CU's instructions, completed WGs, average occupancy and pipeline utilization. A launch shorter than one step still shows its WGs and SGs: the app takes a view where its first WG issues. On GPUs with more than 2,048 SG slots in all, the live snapshots carry the WGs and SGs of the selected CU only (every CU still has its counts), which keeps a fast launch fast. In Python, `LaunchRun.cores()` returns the same snapshot (see [stepping a launch](python.html#stepping-a-launch)).

**During a launch plan.** A plan's launches appear here one after another, live and with the same detail. A plan bar names the launch running (*Launch 4 of 10: lud_diagonal*) above a strip of the plan's launches, each marked done, running or queued. Pick a finished launch in the strip or the menu to inspect its final state (the app keeps the last 64), and **Follow the plan** to come back to the launch running. Between launches the tab says what the plan is doing, such as *Copying buffers (stream 0)* with the copies in flight and the next launch. **Step** advances the plan and the view follows it; at the end the tab shows the last launch.

<figure class="shot"><a href="../assets/screenshots/31-gpu-plan-cores.png"><img src="../assets/screenshots/31-gpu-plan-cores.png" width="1600" height="900" loading="lazy" alt="GPU Cores tab during the SHOC prefix-sum launch plan: a plan bar naming the launch running (launch 1 of 3, reduce), a strip of the plan's three launches, and below it the four compute units, full, with work-groups gathering at barrier 0 and their sub-groups"></a><figcaption>The prefix-sum plan (Prefix sum (SHOC) in the catalog) at cycle 30,000: its first launch fills the four CUs, and its WGs gather at a barrier.</figcaption></figure>

## Dashboard and top-down analysis

The Dashboard is the place to start after a run: it tells you how fast the program ran and what held it back. The tiles at the top show IPC, CPI, instructions, cycles, branch MPKI, prediction accuracy, L1D and L2 miss rates and average load latency.

**Top-down analysis** splits every issue slot into five categories: *retiring* (useful work), *bad speculation* (slots lost to mispredictions), *frontend* (no instructions available to issue), *backend memory* (waiting on loads) and *backend core* (waiting on execution resources or dependencies). The largest non-retiring category tells you where to look first. The [understanding results](results.html#top-down-analysis) page explains each category with examples.

**Dispatch stalls** count the cycles in which rename could not dispatch, by reason: fetch empty, issue queue full, ROB full, load or store queue full, physical registers exhausted, mispredict recovery, I-cache stall, serializing instructions. A large *ROB full* share on a memory-bound program, for example, says a bigger window would help.

The time series on the right plot **IPC over time** (per interval and cumulative), the L1D miss rate, branch MPKI and ROB occupancy. Program phases show up as plateaus and steps. The GUI samples every 2,000 cycles. On a long run the series stays bounded (`sim.max_samples`: adjacent samples merge and the interval doubles), and each plot draws at most about 2,000 points, keeping each stretch's minimum and maximum. That keeps the window fast and small however long the run. The small export button at the top right of each plot saves it as a PNG image or an SVG figure (see [Exporting results and figures](#exporting-results-and-figures)).

## Architecture view

The Architecture tab draws the simulated machine as a die seen from above: every block is placed like a floorplan (caches large, execution lanes small), and its colour shows how busy it is. The picture follows the configuration, so a wider core gets more decoder lanes and issue ports, a bigger ROB gets a taller block, and a machine without an L3 has none. It updates live while the simulation runs.

<figure class="shot"><a href="../assets/screenshots/17-cpu-architecture.png"><img src="../assets/screenshots/17-cpu-architecture.png" width="1600" height="900" loading="lazy" alt="Architecture tab: a top view of an out-of-order core with its front end, out-of-order window, issue ports, load/store unit, L2, L3 and memory controller, each block coloured by utilization"></a><figcaption>An out-of-order core, its caches and memory controller, coloured by utilization.</figcaption></figure>

**Colours.** Idle blocks are a cool steel blue. As a block gets busier it turns teal, amber, orange and red, and a saturated block is a dark red-brown that glows. The colours get darker as they get hotter, so the order also reads in greyscale. The legend under the die gives the scale.

**What "busy" means.** Every block reports a utilization between 0 and 100%:

| Block | Utilization |
|---|---|
| Fetch | cycles in which fetch delivered micro-ops / cycles |
| Decoder, rename and issue lanes | cycles in which at least that many micro-ops passed / cycles (lane 1 is busiest) |
| ROB, scheduler, load and store queues, store buffer, fetch buffer | mean occupancy / capacity (the fetch buffer counts the micro-ops past the front-end latches, as its capacity check does) |
| Physical register files (integer, FP, and vector when the core has a vector unit) | mean renamed registers in use / registers left for renaming (the physical registers less the ISA's architectural ones: RISC-V 31 integer, 32 FP and 32 vector; x86-64 17 integer with RFLAGS and 16 XMM) |
| Issue ports (one column per functional unit) | busy cycles / cycles |
| Commit | committed micro-ops / (cycles x commit width) |
| Direction predictor, BTB, return stack | predictions / (cycles x fetch blocks per cycle) |
| In-order hardware threads | the thread's issued micro-ops / (cycles x issue width): the threads' figures add up to the write-back block; more than 64 threads show as 63 chips and a "+N" mark |
| SMT thread chips (T0, T1, ... between Fetch and the fetch buffer of an out-of-order core with `ooo.threads` > 1) | the thread's committed micro-ops / (cycles x commit width): the threads add up to Commit; the fetch unit names its policy, and the fetch buffer and register files are measured against their SMT capacities |
| Core tiles (chip view) | IPC / commit width (issue width for an in-order core), as the gauge of the Cores tab |
| In-order execute stages | issued micro-ops / (cycles x issue width): every micro-op passes each stage in turn, so the stages read alike |
| Caches | accesses / (cycles x ports); a sliced L3 counts all its slices (ports x slices) |
| L3 slices (chip view) | the slice's accesses / (cycles x its ports); its MSHR bar uses the slice's own share of `mem.l3.mshrs` (the first slices take the remainder) |
| Interconnect (crossbar bands, the ring's middle block) | flits / (cycles x links that exist): a link carries one flit per cycle; a mesh's edge routers have no outward links |
| Interconnect links and routers (ring and mesh, chip view) | a link: its flits / cycles; a router: the flits of its outgoing links / (cycles x links) |
| Coherence directory (multithreaded runs on several cores) | directory requests / (cycles x L3 slice ports); its card gives the invalidations, cache-to-cache transfers and true and false sharing |
| Perfect memory (`mem.perfect`) | loads and stores / (cycles x L1D ports) |
| Memory controller | DRAM data-bus busy cycles / (cycles x channels); a controller of the chip view is one channel: its busy cycles / cycles |

A thin bar along the bottom of a block adds a second figure, keyed in the legend. On a cache it's the MSHR occupancy (blue). On the direction predictor it's the mispredict rate (red, full at 20%). On the BTB it's the decode redirects: the BTB misses of taken branches that cost a fetch redirect (amber, full at 20% of the branches; a miss on a not-taken branch costs nothing, and a mispredicted branch counts at the direction predictor). On the interconnect and the GPU crossbar it's the waiting for busy links (violet).

The figure printed on a block is its reading over the window, and the colour eases towards it. Hover over any block for its exact numbers, or click it to pin a card. The card's large figure is the exact value the colour stands for (the utilization, or in Power mode the power relative to the hottest block), with a sparkline of its recent history.

Wires carry moving light pulses whose speed and density follow the traffic on that link: fetched micro-ops, the issue bus, loads and stores, and the requests one cache level sends to the next (misses that fetch a line, prefetches and write-backs). Between cache levels the traffic is measured over the next level's ports; into DRAM, it's the lines moved over the DRAM's bandwidth.

**Busy time booked ahead.** The memory system books a DRAM transfer when it schedules it, which can be ahead of the simulated time (writes drained after a GPU kernel ends, for example). Functional units and the in-order store buffer book their whole occupancy when an operation issues. The statistics report the part booked after the snapshot's cycle (`channel_busy_ahead`, `fu_unit_ahead`, `store_buffer_ahead`), and the view counts only the busy cycles that have elapsed. The GPU's local memory books its occupancy the same way; what that moves between windows is at most one access's latency per bank, and a reading never exceeds 100%.

**Live or whole run.** *Live* shows what the simulation did during the last 0.3 seconds of wall-clock time (between the newest statistics snapshot and one taken 0.3 s earlier). That lets you watch program phases come and go: a memory-bound phase lights up the caches and the memory controller while the core cools, and a compute phase heats the issue ports. The history is kept whatever tab is open, so the live window is ready when you open the tab. A load, a reset, an applied configuration or a new GPU launch starts it again, and just after a start, when there's less history than that, it covers the run since its start.

*Whole run* shows averages since the start. How many simulated cycles 0.3 s holds depends on the host's speed, so Live screenshots differ from machine to machine, while *Whole run* (`,whole` in screenshot mode) is reproducible. When the run is paused or finished, the picture holds still.

**Power.** The **Utilization / Power** switch recolours the blocks by power instead: each block's share of the energy spent in the window (live or whole run), from the [first-order energy model](energy.html), with the same palette. The block with the most power is drawn hottest and the others in proportion. The hover card gives a block's average power in milliwatts and its share of the total, and the corner shows the chip's average power.

Every energy component is counted exactly once: a structure drawn as several blocks (decoder lanes, issue ports, the two crossbar halves) shares its energy among them, the energy of a sliced L2 or L3 is the slices' own (the GPU's L2 is split by the slices' accesses), and the DRAM's is split among the channels by their busy cycles. Components without a block of their own, the clock above all, are shared among the blocks of their core (or CU, or the memory side) in proportion to the blocks' own energy, so the blocks of a view add up to the energy of what it shows. A core tile drawn around a miniature carries no power of its own (its blocks do; its hover card gives the core's total), and the in-order execute stages and the interconnect, which the energy model does not price, stay cool.

**Which configuration is drawn.** The view draws the configuration the statistics come from: the one sent with the last load or **Apply & reset**, or the launched one in GPU mode. Editing a parameter does not change the picture until it is applied (or launched); meanwhile a note next to the window figure says the editor holds changes. Before any run, the view follows the editor.

**Several cores.** With more than one core, the **Chip** view shows every core as a tile with a miniature of its floorplan, around the shared L3 and the memory controllers (one per DRAM channel); click a tile (or pick **Core**) to open that core.

With no interconnect model or a crossbar (`mem.noc`), the L3 slices form a bar between the two rows of cores, between two bands of the crossbar, with the memory controllers at the sides. A **ring** or **mesh** is drawn as the simulator places it: a mesh's routers on its grid (`mem.noc.mesh_columns` x rows, empty routers included), a ring's stops in order around a loop, each tile holding its core and the L3 slice on its router. Every link is a wire of its own, one per direction, coloured by its traffic (flits per cycle); its hover card names it as the reports do (`(1,2)E`, `4>5`), and the three busiest links have a halo. The memory controllers on the network (`mem.noc.mc_placement`) sit next to their routers; without a placement they sit behind the slices, as a row with no network wires.

In a multithreaded run the coherence directory is drawn beside the L3 (a part beside each slice of a ring or mesh). With perfect memory (`mem.perfect`) one block stands for the whole memory, with no caches or miss wires. With many cores the tiles become too small for a miniature and are drawn as one block each, coloured by the core's IPC over its width, with the core's L2 as a strip. Double-click the background to return to the chip.

**GPU.** In GPU mode the **Device** view shows the compute units (CUs) in clusters on both sides of the L2 (a single CU sits beside it, the pair centred), with the memory controllers (one per DRAM channel) along the top and bottom edges. A sliced L2 or a bandwidth-limited crossbar draws the crossbar between the CUs and the L2: its figure is the busier of its CU ports and its L2-slice ports, and its bar the contention, contention cycles / (cycles x CUs). A CU tile's colour is its issue-slot use, and a hatched tile has no resident WG in the window. The strip along its bottom shows its ALU, SFU and LD/ST pipelines, and its matrix units when the configuration has any. Click a tile (or pick **CU**) to open one compute unit: its sub-group (SG) schedulers (each with its share of the SG slots; more than 32 show as 31 and a "+N" mark), its SG slots with the SG width, register file, ALU, SFU and LD/ST pipelines (one column per unit, with its SIMD lanes), matrix units, local memory banks, L1 data cache and barrier unit. Under MIMD the schedulers become an array of scalar cores and every SIMD lane a scalar unit.

The wire from the LD/ST pipelines to the L1 carries every global memory sector request; the wire from the L1 to the crossbar port, and the cluster links, carry only what goes on to the L2 (L1 misses, stores and atomics). Both are measured against what the LD/ST units can send (one 128-byte segment per unit per cycle), or, with a bandwidth-limited crossbar (`xbar.port_bytes`), as bytes through the CUs' ports over the port bandwidth.

<figure class="shot"><a href="../assets/screenshots/18-gpu-architecture.png"><img src="../assets/screenshots/18-gpu-architecture.png" width="1600" height="900" loading="lazy" alt="Architecture tab in GPU mode: compute-unit tiles around a central L2, memory controllers along the edges"></a><figcaption>A GPU device: compute units around the L2, memory controllers along the edges.</figcaption></figure>

**Custom units.** Custom units from the configuration (`custom.units`, GPU `custom_units`) appear next to the issue ports, or next to the matrix units of a CU, with their name, slot and latency. An amber accent and an "RS" badge mark a built-in Rust unit, a rose accent and "PY" a Python component. Their colour is the busy ratio of the unit, and the hover card shows calls and busy cycles, plus the mean call time of a Python component.

**Export figure.** The button in the tab's toolbar saves an [architecture figure](architecture-figures.html) of the current machine as SVG: the same drawing as `simpipe arch figure`, in the light theme, ready for papers and slides.

## Code and hot spots

<figure class="shot"><a href="../assets/screenshots/03-cpu-code.png"><img src="../assets/screenshots/03-cpu-code.png" width="1600" height="900" loading="lazy" alt="Code tab with disassembly, execution counts and stall cycles, and a hot-spot list on the right"></a><figcaption>Disassembly with per-instruction execution counts and stall cycles, and the hot-spot ranking.</figcaption></figure>

Once the Dashboard has told you *what* limits a program, the Code tab tells you *where*. It shows the disassembly around the current PC with symbol names. Two columns are filled in as the program runs: **EXEC**, how many times each instruction committed, and **STALL CYC**, how many cycles it spent blocking retirement at the head of the ROB.

**Hot spots** ranks the instructions by their share of stall cycles: these are the instructions that cost time. Each hot spot also shows its L1D (and L2) misses, how often it was mispredicted and what its stall cycles mostly waited for (L1, L2, L3, DRAM, the store buffer or the core); the [per-instruction profile](results.html#per-instruction-profile) section explains the fields. In CoreMark they are byte and word loads in the list-processing code.

**Follow PC** keeps the view on the instruction being executed. With several cores or hardware threads, the picker at the left of the toolbar chooses whose PC and code are shown; it is shared with the Registers tab, and selecting a core or a hardware thread on the Cores tab chooses it too.

## Registers

The Registers tab shows the architectural register file of a hardware thread in hexadecimal and decimal. Registers that changed in the last step are highlighted, which is useful when you single-step a small assembly program. With several cores or hardware threads, the picker next to the title chooses the thread (each entry shows its state); clicking a hardware thread in a core's details on the Cores tab, or selecting the core, chooses it too.

## Memory

<figure class="shot"><a href="../assets/screenshots/05-cpu-memory.png"><img src="../assets/screenshots/05-cpu-memory.png" width="1600" height="900" loading="lazy" alt="Memory tab: hierarchy diagram with L1I, L1D, L2, L3 and DRAM boxes coloured by miss rate, and a cache statistics table"></a><figcaption>The memory hierarchy, coloured by miss rate, with the full cache table below.</figcaption></figure>

The Memory tab draws the hierarchy as one tree per core: each core's L1 instruction and data caches feed its private L2, and the L2s feed the shared L3 (when configured) and DRAM. With many cores, each core's two L1 caches share one card so that the whole machine fits; beyond about six cores the diagram scrolls sideways. Each box shows the cache's size, associativity and latency. The bar in each box is green for hits and orange for misses, and the arrows carry the miss counts down to DRAM. The table below lists accesses, hits, misses, miss rate, MPKI, MSHR merges, MSHR and port stall cycles, writebacks, and prefetches issued and useful. DRAM shows reads, row-buffer hit rate and average latency.

:::note A high L2 miss rate is not always bad
In the CoreMark screenshot the L2 misses most of its accesses (86%), yet the program barely notices: the L1 filters almost everything and the L2 sees only a few hundred accesses. Always read miss rates together with MPKI (misses per thousand instructions). See [understanding results](results.html#miss-rate-and-mpki).
:::

## Console

<figure class="shot"><a href="../assets/screenshots/06-cpu-console.png"><img src="../assets/screenshots/06-cpu-console.png" width="1600" height="900" loading="lazy" alt="Console tab: the full-height output of a program with line numbers, standard-error lines marked in red in the gutter, a search box with a match count, and a footer with the line count, the standard-input source and the follow state"></a><figcaption>The Console: the program's standard output and error, with line numbers and search.</figcaption></figure>

The Console is the program's own terminal: its standard output and standard error, using the whole height of the tab. Lines written to standard error have a red mark in the gutter and a warmer colour. When a multithreaded program (`sim.multithreaded`) prints from more than one thread, a column names the thread that wrote each line (`main`, `T1001`...). On a machine with Python components, what the components print shows up in place among the program's lines, marked in pink.

- **Follow.** While the program runs, the newest output stays in view. Scroll up to read earlier lines and following stops; the rows on screen keep still while more output arrives, and a **Jump to latest** button at the bottom says how many new lines came in. Press it, scroll back to the end or press **End** to follow again (**Home** goes to the oldest line).
- **Search.** Type in the search box (or press **Cmd/Ctrl+F**): every match is highlighted and counted, and **Enter** / **Shift+Enter** (or the arrows) step to the next or previous one. The search is not case-sensitive and keeps up with new output.
- **Wrap** soft-wraps long lines to the width of the view; **Numbers** shows or hides the line numbers. Both are remembered between sessions.
- **Select, copy, save.** Click a line to select it, Shift+click or drag to select a range, **Cmd/Ctrl+A** to select every line. **Cmd/Ctrl+C** or the copy button copies the selection (or all the output when nothing is selected); the save button writes the output to a text file. The clear button empties the view; the run goes on.
- The footer counts the lines and the standard-error lines, names the program's standard input (a file chosen in the import wizard's Configure step, or *empty*: reads return end of file) and shows whether the view is following.

However much a program prints, the Console keeps the latest 200,000 lines and lays out only the rows on screen, so a program that prints millions of lines stays smooth; a note at the top says how many earlier lines were dropped. The simulator itself keeps the first 8 MiB and the last 8 MiB of a longer output; where output was left out, a note row says how many bytes are missing.

In GPU mode the Console says that kernels on the simulated device do not print: launch messages, warnings and errors are in the Events tab.

## Events

<figure class="shot"><a href="../assets/screenshots/29-cpu-events.png"><img src="../assets/screenshots/29-cpu-events.png" width="1600" height="900" loading="lazy" alt="Events tab: a list of events with severity tags, wall-clock time, simulated cycle and source chips, severity filter chips with counts, a source menu and a search box"></a><figcaption>Events: what the app and the simulator did, with severity, time, cycle and source.</figcaption></figure>

The Events tab lists what the app and the simulator did: programs loaded, runs started and finished, kernels assembled and launched, configurations applied, loaded and saved, files written, Python mode messages, and every warning and error. Each event shows its severity, the wall time since the app started, the simulated cycle of the run or launch it is about, and its source (CPU run, GPU launch, Python mode, files and import, configuration).

- **Filter** with the severity chips (each with its count; with everything shown, a click shows only that severity) and the source menu, or **search** the text (**Cmd/Ctrl+F**). The filters are remembered between sessions.
- An event with more to say (a Python traceback, a long error) has a chevron: click it to open its details, with a button to copy them.
- **Copy** and **save** take the events shown, one per line, with their details indented.
- New warnings and errors put a small count on the tab's label until you open it. Clicking a warning or error notification, or the error in the status bar, opens the tab at that event.

The status bar keeps its short summary of the run; the full story is here.

## Sweep

<figure class="shot"><a href="../assets/screenshots/07-cpu-sweep.png"><img src="../assets/screenshots/07-cpu-sweep.png" width="1600" height="900" loading="lazy" alt="Sweep tab with parameter, values, instruction limit and metric fields"></a><figcaption>Sweep any parameter and plot the result.</figcaption></figure>

The Sweep tab runs the loaded program once per value of a parameter, in parallel, and plots the chosen metric. Pick a **Parameter** (any dotted path, for example `ooo.rob_size`) and enter **Values** separated by commas (or use the *Powers of two* helper). Set an **Instruction limit** to keep runs short (0 runs to completion), choose one or two **Metrics**, and press **Run sweep**. **Cancel** stops a running sweep and keeps the values that finished, and you can export the results to CSV.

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
| The window | **More &gt; Export window as PNG**, or <kbd>Ctrl/Cmd</kbd>+<kbd>Shift</kbd>+<kbd>E</kbd> | PNG of the whole window, at the screen's resolution (twice the window's size in points on a 2x display) |
| The comparison table | The export button of **Key statistics** in the Compare tab | CSV: one row per metric with A, B, the difference and the relative change |
| A sweep | **Export CSV** in the Sweep tab | CSV: one row per value |

## Settings, scale and session

<figure class="shot"><a href="../assets/screenshots/20-settings.png"><img src="../assets/screenshots/20-settings.png" width="1600" height="900" loading="lazy" alt="The Settings window: sections on the left with a search box, the Appearance settings on the right, each with a one-line description"></a><figcaption>Settings: sections on the left, each setting with what it does.</figcaption></figure>

Open **Settings** with the gear button at the right of the top bar, next to **More**, or with <kbd>Ctrl/Cmd</kbd>+<kbd>,</kbd>. The sections are on the left; the **Search settings** box above them filters every setting by its name, description or related words (*zoom*, *font*, *folder*, *limit*), and the sections show how many settings match. Changes apply at once and are kept between sessions. A setting that takes effect later says so with a chip: **Next start** or **Next import**. **Reset section** puts a section back to its defaults, and **Data and privacy &gt; Reset all settings** does it for every section; both ask first. Python mode is never reset this way.

| Section | Settings |
|---|---|
| **Appearance** | **Interface scale** (75% to 200%; everything scales, text included; <kbd>Ctrl/Cmd</kbd>+<kbd>Plus</kbd>, <kbd>Minus</kbd> and <kbd>0</kbd> change it from anywhere), **Reduce motion** (no animated transitions), **Console text size** (the Console and the Events list), **Digit grouping** of counts (1,234,567, a thin space, or none) |
| **Simulation** | The **CPU machine at start** and **GPU machine at start** (a preset, or the last one used with its edits), **Reopen the last program** (paused), the **CPU speed** and **CPU step** (cycles or instructions), **Run programs when picked** from the Program menu or Home, the **GPU cycles per step** and **GPU launch speed**, and the **Instruction limit for imports** (where the import wizard's *Stop after* starts). The speeds and steps apply now and at every start; the top bar still changes them any time |
| **Console and Events** | **Wrap long lines** and **Line numbers**, the **Console history** (20,000 to 1,000,000 lines; 200,000 by default) and **Event history** (1,000 to 50,000 events), **Show Events on errors** (switch to the Events tab when an error is logged), and **Event filters** (**Show all** brings back hidden severities and sources) |
| **Files** | The **Open folder** and **Save folder** file dialogs start in (the system's choice by default), and how many **Recent files** to keep (5 to 30), with **Clear** |
| **Python components** | Python mode and its environment (see below) |
| **OpenCL support** | The compiler that opens OpenCL C kernels, its status, and a compiler you already have (see below) |
| **Keyboard** | Every keyboard shortcut |
| **Data and privacy** | The folders simpipe uses, each with **Open** (your programs, your architectures, the Python and OpenCL environments and the saved session); **Session history &gt; Forget** clears the recent files, the last program and the view options; **Reset all settings** |
| **About** | Version and licence, credits and the citation (**Copy BibTeX**, **Copy APA**), and links to the documentation, the website and the source code |

**The session is kept between runs**: the machine configuration (preset and edits, CPU and GPU), the last program, the speed, the settings, the window size and the panel widths, and the recent files (programs, configurations and statistics files) in **More &gt; Recent files**. With **Reopen the last program** (on by default) the app loads it again, paused, ready to run. A program given on the command line takes its place. The settings are versioned: a session saved by an earlier simpipe loads with its settings, and anything new takes its default.

The session is stored in the app-data folder of the operating system (`~/Library/Application Support/simpipe` on macOS, `~/.local/share/simpipe` on Linux, `%APPDATA%\simpipe\data` on Windows). Deleting that folder starts the app afresh.

### Python components {#python-components}

<figure class="shot"><a href="../assets/screenshots/28-settings-python-installing.png"><img src="../assets/screenshots/28-settings-python-installing.png" width="1600" height="900" loading="lazy" alt="Setting up Python components: a list of steps with checks and a spinner, a progress bar with the elapsed time, pip's latest line and a Show details link"></a><figcaption>Setting up Python components: each step, the progress and pip's latest line.</figcaption></figure>

**Settings &gt; Python components** turns on [Python mode](python-mode.html), which runs architectures whose hardware components are written in Python. It is off by default, and nothing is installed until you turn the switch on and confirm.

- **Before.** Turning the switch on looks for Python 3.9 or newer, then shows what will be set up: the Python found (and where), a private environment in the simpipe home (nothing else on the computer changes), and simpipe's components with NumPy (about 60 MB). **PyTorch (CPU)** is an optional box with its size. A card recalls the cost: simulations with Python components run slower, and a component runs Python code, so use architectures you trust. **Install** starts; **Install from a wheel file...** installs offline from a simpipe wheel you downloaded.
- **During.** The steps (find Python, create the environment, install the components, PyTorch if chosen, verify) each show a check, a spinner, a warning or an error. The bar follows the steps and pip's progress, with the elapsed time and the size downloaded. **Show details** opens pip's output, which can be selected and copied. **Cancel** is always there: it stops pip and removes everything installed so far. The app stays responsive, and quitting during an install cleans up the same way.
- **After.** The sheet says what is ready (for example NumPy 2.2 and Python 3.12). **Try an example** loads `mac-soc-py`, an SoC with a MAC array written in Python. If the install fails, the sheet names the likely cause and what to do: install Python 3.9 or newer, or **Choose Python...**; check the network, or install from a wheel file; set up the proxy or the company certificate for pip; free disk space. **Retry** runs the same install again and **Copy details** copies pip's output. pip's output also goes to the Events tab, with the outcome.

While Python mode is on, **Environment** shows the Python, NumPy, PyTorch and simpipe versions, the size and the folder, with **Update** (after a new simpipe), **Add PyTorch**, **Repair** (builds the environment again; the old one stays until the new one works), **Open folder** and **Remove...**. **Interpreter** chooses the Python the environment is made from (found automatically by default). Turning the switch off asks first, and can also remove the environment (or keep it, so turning on again is instant).

### OpenCL support {#opencl-support}

OpenCL C kernels (`.cl`) are compiled to SPIR-V by clang before they run; simpipe uses the open-source `ziglang` package for that (about 100 MB to download, 400 MB on disk). Nothing is installed until you ask (see [OpenCL setup](opencl.html#setup) for the command line).

- **Opening a kernel without a compiler.** Picking an OpenCL kernel from the PROGRAM menu, Home, **File &gt; Open**, Your programs or the import wizard shows a sheet instead of an error. **Install OpenCL support** sets up a private environment in the simpipe home with the same guided steps as Python components (find Python, create the environment, install ziglang, compile a test kernel), then opens and launches the kernel. **I'll install it myself** shows the two commands to run, each with **Copy** (it confirms with *Copied*): create an environment with `ziglang` 0.17.1, then point simpipe at it with `simpipe opencl enable --use`. **Use a compiler I have...** picks a clang, a Python with ziglang or its environment folder, and **Check again and open** looks for the compiler and opens the kernel once it is there. The import wizard's inspection offers the same sheet.
- **The switch.** **Settings &gt; OpenCL support** turns it on after showing what will be installed, where and the size. Declining or cancelling leaves the switch off, with the notice *OpenCL support needs a compiler: install it to open .cl kernels.* Failures say what to do next (no Python 3.9 or newer, the network, a proxy or certificate, a full disk, no ziglang for the platform), with **Retry**, **Copy details**, **Use a compiler I have...** and **I'll install it myself**.
- **The status.** While it is on, **Compiler** shows the ziglang and Python versions, the size and the folder, with **Repair** (builds the environment again beside the current one), **Open folder** and **Remove...**. When `SIMPIPE_CLANG` is set, or simpipe finds ziglang or a SPIR-V capable clang by itself, the switch reads on and is marked *Found*: the status names the compiler and its version, and nothing needs installing. **Use a compiler you have** chooses one (it must compile a test kernel). Turning the switch off asks first, and can also remove the environment.

<figure class="shot"><a href="../assets/screenshots/32-opencl-needed.png"><img src="../assets/screenshots/32-opencl-needed.png" width="1600" height="900" loading="lazy" alt="The OpenCL support sheet over the GPU window: why a compiler is needed, what Install OpenCL support sets up (ziglang in a private environment), its size, and the choices I'll install it myself, Not now and Install OpenCL support"></a><figcaption>Opening an OpenCL C kernel without a compiler: install it in one click, or do it yourself.</figcaption></figure>

<figure class="shot"><a href="../assets/screenshots/33-settings-opencl.png"><img src="../assets/screenshots/33-settings-opencl.png" width="1600" height="900" loading="lazy" alt="Settings, OpenCL support section: the switch turned on, and the compiler's status with the ziglang and Python versions, the size and the folder, with Repair, Open folder and Remove"></a><figcaption>Settings &gt; OpenCL support once the compiler is set up.</figcaption></figure>

## Choosing a machine: presets, library and your architectures {#machine-picker}

The machine picker in the toolbar has three sections:

- **Presets**, the complete machines simpipe defines;
- **Library**, the ready-made [architectures](custom-architectures.html#library) that ship with simpipe;
- **Your architectures**, the ones in your architectures folder: saved from Python with `arch.install()`, with `simpipe arch install`, or from this menu.

Each entry shows its description, with chips for custom units and Python components. Entries with Python components are dimmed while Python mode is off; clicking one opens the Settings section. The menu's footer can **Import architecture file...** (it lists any Python code the file would run and asks first), **Save current machine as architecture...** (the configuration panel's machine, saved as changes over its preset with a name and description), and **Open architectures folder**. The session remembers an architecture by name, and falls back to the default preset if it has gone.

Opening an architecture file from elsewhere that contains Python components shows a sheet listing the modules and folders it would import; choose **Run this architecture's Python code** to allow it. The app remembers the choice for that file and asks again if the file changes.

A machine with Python components runs in the Python environment: its toolbar shows a *Python environment* badge, Run becomes Stop, and Pause, Step and the speed picker are disabled. The Dashboard and the Architecture tab update live from the run's statistics. The Pipeline, Cores, Registers and Memory tabs, and Sweep and Compare, explain that they need the live engine, and point to the Python API instead.

## The configuration panel

The left panel shows every parameter of the current machine, grouped like the configuration tree (core, out-of-order core, in-order core, branch predictor, caches, DRAM, simulation control, and a read-only *Custom units* group when the machine has any). Hover a parameter for an explanation of what it does. Type in **Search parameters** to filter, for example `mshr` or `rob`.

Edited values are *pending* until you press **Apply & reset** (or <kbd>R</kbd>): the simulation restarts with the new configuration. **Revert** discards pending edits. The two icons at the bottom save the configuration to a file and load one; the files are the same TOML/JSON format the CLI and Python API read.

## GPU mode

Switch to **GPU** in the top bar to write, launch and profile kernels. The left panel now holds the GPU configuration, with the theoretical occupancy of the current kernel and its limiting resource at the top, so you see at once what a change to registers or local memory does to it.

<figure class="shot"><a href="../assets/screenshots/08-gpu-kernel.png"><img src="../assets/screenshots/08-gpu-kernel.png" width="1600" height="900" loading="lazy" alt="GPU Kernel tab: kernel source editor on the left and the assembled listing with reconvergence points on the right"></a><figcaption>Kernel: the source on the left, the assembled listing on the right.</figcaption></figure>

- **Kernel**: a source editor with syntax highlighting and the assembled listing, which shows register and local-memory usage and the reconvergence point of every divergent branch. **Assemble** checks the kernel; **Save** writes it to a file. Pick a built-in kernel from the **Program** picker or open your own `.simt` file.
- **Launch**: the grid and Work-Group (WG) dimensions (up to 3-D), and the kernel arguments. Each buffer has a type (`f32`, `u32`, `i32`), an element count and an initial value (zeros, ones, iota, random). Scalars follow the buffers in parameter order. The **Execution model** selector runs the kernel as SIMT sub-groups, with independent thread scheduling (ITS) or on MIMD cores, with the parameters of each model. Press **Launch kernel** (or <kbd>Ctrl/Cmd</kbd>+<kbd>Enter</kbd>).
- **GPU Dashboard**: the launch at a glance. The tiles give cycles, IPC, thread instructions, achieved occupancy, SIMD efficiency, coalescing, bank conflicts and divergent branches. The issue-slot breakdown (issued, scoreboard, memory, pipeline, mem_throttle, barrier, idle, drained) tells you what kept the schedulers from issuing, and the occupancy and cache panels explain the limiter in plain words. Below them come a timeline across all CUs (set `timeline_interval` to record it) and the IPC of each CU. An execution-model panel shows the model's own counters (reconvergences and yields under ITS; cores, collectives and merged requests under MIMD), a histogram of active lanes per issued SG instruction (SIMT and ITS) and a heatmap of every scheduler's or core's issue utilization. Under MIMD, core utilization replaces SIMD efficiency.
- **Work-group barriers** (a Dashboard card, shown when the kernel executed a named barrier): how much time SGs spend waiting for the rest of their WG. It gives the barrier instances, the arrival skew (cycles from the first to the last SG of an instance, average and maximum: load imbalance inside a WG), the SG-cycles spent waiting, and, when they are not zero, the release latency (`barrier.release_latency`) and the fence drain of barriers with a fence (`barrier.wait.dev`). WG collectives and `grid.sync` count in the SG wait. A bar list splits the wait by SG index in the WG (thread index under MIMD), which shows at a glance which SGs arrive early and wait for the slow one. With a timeline, the SGs waiting at barriers are plotted over time. [Lab 12](teaching.html#lab-12-barriers-and-load-imbalance-in-a-work-group) works through an example.
- **Cores**: every compute unit of the launch, live, and the work-groups and sub-groups of the one you select (see [Cores in GPU mode](#cores-in-gpu-mode-compute-units-work-groups-and-sub-groups)).
- **Buffers**: device memory contents after the launch, to check results.

<figure class="shot"><a href="../assets/screenshots/10-gpu-gpudashboard.png"><img src="../assets/screenshots/10-gpu-gpudashboard.png" width="1600" height="900" loading="lazy" alt="GPU dashboard with KPI tiles, issue-slot breakdown, occupancy and efficiency bars, timeline and IPC per CU"></a><figcaption>The GPU dashboard after a vector-add launch.</figcaption></figure>

**Stepping a launch.** A launch runs in steps of a chosen number of cycles, and every view (the GPU dashboard, the Architecture tab and the buffers) refreshes between steps. The **Launch** button in the top bar is a split button. Its left part launches, then pauses and resumes (<kbd>Space</kbd>), and its chevron opens the launch options: **Cycles per step** (1 to 100K; the current value is shown on the button), the speed (step by step, watch, max), **Step one chunk** (<kbd>S</kbd>) and **Restart with fresh buffers** (<kbd>R</kbd>). **Step** next to it advances a paused launch by one step, starting one if needed. Stepping never changes the results: a launch run in steps gives exactly the statistics and buffers of one run straight through.

The [GPU programming guide](gpu-simt.html) explains how to read these numbers and how to improve them.

## Importing programs

Use **File &gt; Import program** (in the **More** menu), press <kbd>Ctrl/Cmd</kbd>+<kbd>O</kbd>, or drag a file onto the window. The import wizard recognizes the file type and guides you through the remaining choices before the program loads. In CPU mode it offers programs; in GPU mode, GPU kernels. You can import:

- static Linux ELF executables for RISC-V (RV64GCV) or x86-64;
- RISC-V assembly (`.s`), assembled by the built-in assembler;
- self-contained x86-64 object files (`.o`);
- checkpoints written by `simpipe checkpoint`, which continue from their saved state;
- GPU kernels: SIMT assembly (`.simt`), OpenCL C (`.cl`, compiled to SPIR-V and translated, which needs a clang with the SPIR-V target), SPIR-V (`.spv`) and launch plans (`.toml`, run whole: every copy, launch and event on its streams, with the plan's buffers, scalars and grids; the Launch tab lists them and the GPU Dashboard shows the plan's totals, a timeline of its commands and the statistics of each launch). A kernel whose inputs are structured data held by a plan (the Rodinia, SHOC, Parboil and Khronos kernels, and the suite's BFS, SpMV and Needleman-Wunsch) runs from that plan when picked in the **Program** menu or on Home. They switch the app to GPU mode;
- gem5 CSV traces of the original simpipe (v1), such as the samples in `examples/legacy/traces` (listed in the **Program** picker under *Legacy gem5 traces*); use **Open gem5 trace directory** for a directory of `histtab_tid_*.csv` files. To run them with the v1 parameter names, use [`simpipe legacy`](running-programs.html#legacy-simpipe-v1).

The **Inspect** step shows what the file is: for an ELF file, the ISA, the entry point, the loaded sections and the symbols; for a GPU kernel, the kernel with its registers and local memory; for a checkpoint, where it was taken. **Configure** sets the name, a description, the program's arguments, its standard input, environment entries (`KEY=VALUE`, one per line) and the files it can open (`/guest/path=/host/path`, one per line; a folder maps with everything in it), the machine and the run options. **Review** sums it all up before **Run now** or **Load only**. **Back** keeps what you typed; **Esc** or **Cancel** closes the wizard without loading anything.

**Open a file directly** in the same menu skips the wizard; it also loads configuration files (`.toml`, `.json`) as **Load configuration** does. The [running programs](running-programs.html) page explains how to build binaries that simpipe can run.

### Describe and save your program {#your-programs}

An imported program can be kept, with everything needed to run it again, under **Your programs** at the top of the **Program** menu.

{.steps}
1. **Describe it.** In the wizard's **Configure** step, give it a name and, optionally, a description ("What does this program do?"). Review shows both.
2. **Save it.** Leave **Save to Your programs** ticked in **Review** (it is on by default) and press **Run now** or **Load only**.
3. **Run it again.** Pick it under **Your programs** in the **Program** menu, or on the Home tab. It loads with all its saved settings, as the wizard did. Hover it to read its description. Like the rest of the menu, it is listed in the mode it runs in: GPU kernels in GPU mode, the others in CPU mode.
4. **Edit or remove it.** Right-click it: **Edit description**, **Edit in the import wizard** (every setting, saved back to the same entry) or **Remove from Your programs** (after a confirmation). Removing never deletes the file you imported.

Each program is one JSON file, `<name>.simpipe.json`, in the `programs` folder of the simpipe home, next to the [user architectures](custom-architectures.html) folder:

| System | Your programs folder |
|---|---|
| macOS | `~/Library/Application Support/simpipe/programs` |
| Linux | `~/.local/share/simpipe/programs` (or `$XDG_DATA_HOME/simpipe/programs`) |
| Windows | `%APPDATA%\simpipe\programs` |

`SIMPIPE_HOME` moves it with the rest of the simpipe home. Program files up to 64 MiB are copied next to it, into `programs/files/<name>/`, so the entry keeps working when the original moves, changes or is deleted; larger files (long traces) and trace folders are referenced where they are. Either way the file's size and SHA-256 are stored: if the file is missing or changed, the app says so and offers to **Locate** it, **Import again** (your description and settings are kept), run it anyway, or remove the entry.

```json
{
  "format": "simpipe-program/1",
  "name": "Echo inputs",
  "description": "Prints its environment, then its input and a file.",
  "kind": "riscv-asm",
  "isa": "RISC-V",
  "program": {
    "path": "/Users/me/Library/Application Support/simpipe/programs/files/echo-inputs/echo.s",
    "original": "/Users/me/labs/echo.s",
    "copied": true,
    "size": 1460,
    "sha256": "5d1f..."
  },
  "args": ["one", "two words"],
  "stdin": "/Users/me/labs/stdin.txt",
  "files": [{ "guest": "/data", "host": "/Users/me/labs/data" }],
  "env": ["GREETING=hello"],
  "machine": "ooo-medium",
  "run": { "watchable": false, "max_insts": 0, "warmup_insts": 0, "roi_only": false,
           "sampling": false, "sampling_unit": 10000, "sampling_interval": 1000000,
           "pipeline_capture": 4096 },
  "gpu": null,
  "created": "2026-12-26T09:30:00Z",
  "simpipe_version": "0.1.9",
  "about": "Prints its environment, then its input and a file.",
  "stresses": [], "size": "", "inputs": "arguments: one two words",
  "origin": "Imported by you"
}
```

`kind` is one of `elf`, `x86-object`, `riscv-asm`, `checkpoint`, `gem5-trace`, `simt`, `opencl`, `spirv` or `plan`. A GPU kernel stores its launch in `gpu` (`grid`, `block`, `buffers` as `"f32:4096:iota"`, `scalars`) and its GPU preset in `machine`. `about`, `stresses`, `size`, `inputs` and `origin` are the fields of the menu's hover description, as in the bundled programs. The files are plain JSON: you can copy them to another computer (with the program file, or the `files` folder) or edit them by hand. A file that can't be read is skipped and named in the log.

## Keyboard shortcuts

Everything in the app can be driven from the keyboard. The ones worth learning first are <kbd>Space</kbd> to run or pause, <kbd>S</kbd> to step, and <kbd>Ctrl/Cmd</kbd>+<kbd>1</kbd> .. <kbd>9</kbd> to jump between tabs.

| Key | Action |
|---|---|
| <kbd>Space</kbd> | Run or pause; in GPU mode, launch, pause or resume the kernel |
| <kbd>S</kbd> | Step one cycle (or one instruction, if the step unit is set to Instr); in GPU mode, advance the launch by one step |
| <kbd>Shift</kbd>+<kbd>S</kbd> | Step one instruction |
| <kbd>R</kbd> | Reset, applying pending configuration changes; in GPU mode, restart the launch with fresh buffers |
| <kbd>Ctrl/Cmd</kbd>+<kbd>R</kbd> | Run or pause (launch, pause or resume in GPU mode), also while a button has the keyboard focus |
| <kbd>Ctrl/Cmd</kbd>+<kbd>O</kbd> | Import a program (a GPU kernel in GPU mode) |
| <kbd>Ctrl/Cmd</kbd>+<kbd>S</kbd> | Save the machine configuration (TOML or JSON) |
| <kbd>Ctrl/Cmd</kbd>+<kbd>L</kbd> | Load a configuration or architecture file |
| <kbd>Ctrl/Cmd</kbd>+<kbd>E</kbd> | Export the run's statistics (JSON) |
| <kbd>Ctrl/Cmd</kbd>+<kbd>Shift</kbd>+<kbd>E</kbd> | Export the window as a PNG image |
| <kbd>Ctrl/Cmd</kbd>+<kbd>F</kbd> | Filter the pipeline diagram (Pipeline tab) |
| <kbd>Ctrl/Cmd</kbd>+<kbd>Enter</kbd> | Launch the kernel (GPU mode) |
| <kbd>Ctrl/Cmd</kbd>+<kbd>1</kbd> .. <kbd>8</kbd> | Go to the first .. eighth tab (in CPU mode, <kbd>Ctrl/Cmd</kbd>+<kbd>5</kbd> is Cores; in GPU mode, <kbd>Ctrl/Cmd</kbd>+<kbd>6</kbd>) |
| <kbd>Ctrl/Cmd</kbd>+<kbd>9</kbd> | Go to the last tab (Compare in CPU mode) |
| <kbd>Ctrl</kbd>+<kbd>Tab</kbd> | Next tab (<kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>Tab</kbd>: previous) |
| <kbd>Ctrl/Cmd</kbd>+<kbd>,</kbd> | Settings |
| <kbd>Ctrl/Cmd</kbd>+<kbd>Plus</kbd> / <kbd>Minus</kbd> / <kbd>0</kbd> | Interface scale up, down, back to 100% |
| <kbd>Tab</kbd> / <kbd>Shift</kbd>+<kbd>Tab</kbd> | Move the keyboard focus between controls (buttons, pickers, tabs); the focused one has a blue ring |
| <kbd>Enter</kbd> or <kbd>Space</kbd> | Press the focused control |
| <kbd>Ctrl</kbd>+mouse wheel | Zoom the pipeline diagram |

In the **Cores** tab:

| Key | CPU mode | GPU mode |
|---|---|---|
| Arrow keys | Move between the cores | With the CU grid focused (<kbd>Tab</kbd>): move between the CUs; <kbd>Home</kbd> / <kbd>End</kbd> go to the first / last. With the sub-group table focused: <kbd>Up</kbd> / <kbd>Down</kbd> move between the SGs |
| <kbd>Enter</kbd> | Open the selected core's details | Open the Kernel listing at the selected SG's PC |
| <kbd>Esc</kbd> | Close the details | Clear the selected SG |
| <kbd>P</kbd> / <kbd>C</kbd> | The selected core's pipeline / its code at the PC | |

Shortcuts are ignored while a text field has keyboard focus, so typing a parameter value never starts a run. Tooltips and menus show the shortcut of each control, and **Settings &gt; Keyboard** lists them all (**More &gt; All keyboard shortcuts...** opens it). The **More** menu also has **Save configuration**, **Load configuration**, **Recent files**, the exports and **About, credits and citation**.

## Screenshots for papers and slides

Need a figure of a view for a paper, a slide deck or a lab handout? Screenshot mode renders every view at a fixed size (1600 x 900), with a demo program loaded, and exits. Set `SIMPIPE_UI_SHOTS` to a directory:

```shell
SIMPIPE_UI_SHOTS=shots cargo run --release -p simpipe-ui
```

On Windows, in PowerShell, start the app and wait for it to finish (`simpipe-ui.exe` is a windowed program, so PowerShell does not wait by itself):

```powershell
$env:SIMPIPE_UI_SHOTS = "shots"; Start-Process -Wait .\target\release\simpipe-ui.exe
```

Next to the images, `renderer.txt` names the renderer and device that drew them, such as a software device on a build server. Screenshot mode always starts from the defaults: it neither reads nor writes the saved session, so the shots look the same on every machine.

Besides every tab, it captures the import wizard, a single-step pipeline view, the Compare tab (the showcase program on its machine and on `ooo-small`, 2 million instructions each), the Settings window (each section, a search and a reset waiting for its confirmation) and the Python components states, the Cores tab with pthreads programs on 4 and 16 cores (`mt-prodcons` and `mt-stencil`), and the GPU Cores tab twice: after the launch and in the middle of one, started paused and stepped part way. The Events tab is captured in both modes (with a warning and an error from the app's own paths), and so is the GPU mode Console. The files are named `<nn>-<mode>-<view>.png`, for example `21-cpu-cores.png` and `25-gpu-cores-live.png`.

These variables shape the run:

| Variable | Effect |
|---|---|
| `SIMPIPE_UI_SHOTS=<dir>` | Capture every view into `<dir>` and exit |
| `SIMPIPE_UI_SHOTS_ONLY=<view>[,<view>]` | Capture only the views named (the Home shot always runs first). Tab names in lower case, such as `architecture`, `dashboard`, `cores` (the CPU Cores tab and its 4- and 16-core shots) or `gpucores` (the GPU Cores tab after the launch), and `wizard`, `step`, `compare`, `settings` (every Settings view), `python` (the Python components states) and `cores-live` (the paused GPU launch) |
| `SIMPIPE_UI_PRESET=<name>`, `SIMPIPE_UI_GPU_PRESET=<name>` | The CPU and GPU machines of the showcase |
| `SIMPIPE_UI_SET=key=value[,key=value]`, `SIMPIPE_UI_GPU_SET=...` | Override CPU or GPU parameters before the showcase loads (for example `cores=4`) |
| `SIMPIPE_UI_SPEED=<cycles/s>` | Slow the showcase run down |
| `SIMPIPE_UI_SCALE=<factor>` | Interface scale of the captures, 0.75 to 2.0 |
| `SIMPIPE_UI_PIPE_FILTER=<query>` | Pre-fill the pipeline filter (prefix `dim:` to dim instead of hide) |
| `SIMPIPE_UI_ARCH_VIEW=<view>` | The Architecture tab's view: `chip`, `core:2`, `device` or `cu:5`, optionally followed by `,whole`, `,noflow` or `,power` |
| `SIMPIPE_UI_WIZARD_FILE=<file>` | The program the import-wizard shots import |
| `SIMPIPE_UI_GPU_KERNEL=<file.simt>` | Run this kernel in the GPU shots instead of the built-in vector add |
| `SIMPIPE_UI_GPU_LAUNCH=<spec>` | How to launch it, for example `grid=4,4,1;block=32,1,1;scalars=64;buffers=u32:2048:ones,u32:2048:ones,f32:4096:zero` |
| `SIMPIPE_UI_GPU_PAUSE_AT=<cycles>` | How far the paused GPU Cores shot steps its launch before the capture (default 3000) |
| `SIMPIPE_UI_CORES_CU=<n>` | The CU the paused GPU Cores shot selects |
| `SIMPIPE_UI_CORES_MT=<n>[,<n>]` | The core counts of the Cores shots that run a pthreads program (4 and 16 by default) |
| `SIMPIPE_UI_VIDEO_ARCH=<file.mp4>` | Record a one-minute tour of the Architecture tab instead (needs `ffmpeg`). The simulations advance by scripted steps, so the recording looks the same on any machine |
| `SIMPIPE_UI_VIDEO=<file.mp4>` | Record the scripted product tour with an animated cursor (needs `ffmpeg`) |

The guide's GPU Cores screenshots, for example, come from `matmul_tiled` on `research-medium` paused at cycle 6,000, and from `reduce_shared` on `edu-small` paused at cycle 1,220.

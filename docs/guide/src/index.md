---
title: Introduction
description: What simpipe is, the concepts behind it, and where to start in the simpipe documentation.
lede: simpipe tells you how fast a program would run on a given machine, and why. It is a cycle-level CPU and GPU micro-architecture simulator. Give it an unmodified RISC-V or x86-64 Linux binary, single-threaded or multithreaded, and it runs it on in-order or out-of-order cores with caches, coherence, DRAM and branch predictors. An open SIMT GPU is included too. You can drive it from the command line, from Python or from a desktop app.
---

<div class="cards">
<a class="card" href="quick-start.html"><svg class="icon" aria-hidden="true"><use href="#i-terminal"/></svg><span><strong>Quick start</strong><span>Install simpipe with one line and run a first benchmark in about five minutes.</span></span></a>
<a class="card" href="gui.html"><svg class="icon" aria-hidden="true"><use href="#i-window"/></svg><span><strong>GUI tour</strong><span>Watch instructions move through the pipeline and read the dashboards.</span></span></a>
<a class="card" href="python.html"><svg class="icon" aria-hidden="true"><use href="#i-code"/></svg><span><strong>Python guide</strong><span>Configurations, sweeps, statistics and GPU launches from a script or notebook.</span></span></a>
<a class="card" href="custom-architectures.html"><svg class="icon" aria-hidden="true"><use href="#i-cpu"/></svg><span><strong>Custom architectures</strong><span>Design your own CPU or GPU in Python, draw it, run it and share it by name.</span></span></a>
<a class="card" href="python-components.html"><svg class="icon" aria-hidden="true"><use href="#i-tip"/></svg><span><strong>Hardware in Python</strong><span>Prototype an accelerator with NumPy and run it inside a simulated core or GPU.</span></span></a>
<a class="card" href="gpu-simt.html"><svg class="icon" aria-hidden="true"><use href="#i-gpu"/></svg><span><strong>GPU programming</strong><span>Write SIMT kernels from a first vector add to tuned local-memory code.</span></span></a>
<a class="card" href="teaching.html"><svg class="icon" aria-hidden="true"><use href="#i-school"/></svg><span><strong>Teaching labs</strong><span>Twelve ready-to-use labs with commands, observations and questions.</span></span></a>
<a class="card" href="configuration.html"><svg class="icon" aria-hidden="true"><use href="#i-sliders"/></svg><span><strong>Configuration reference</strong><span>Every parameter, its default and what it does.</span></span></a>
</div>

## What simpipe is

A micro-architecture simulator answers one question: *how fast would this program run on that machine, and why?* simpipe answers it one clock cycle at a time. It models how instructions are fetched, decoded, scheduled, executed and retired. It follows loads through the caches to DRAM, watches branch predictors guess the path ahead, and sees threads on different cores fight over cache lines and GPU sub-groups wait for each other at a barrier.

New here? The [quick start](quick-start.html) gets you from install to a first report in a few minutes. Read on if you'd like the ideas first. simpipe is built to be:

- **Easy to start with.** One line installs it. There are no full-system images to build and no traces to generate. Prebuilt CoreMark, Dhrystone, Embench-IoT and multithreaded programs are included, and you can write small experiments in RISC-V assembly without a cross compiler.
- **Accurate by construction.** Programs execute exactly. Their output, exit code and instruction count are identical under every timing configuration (unless they depend on the simulated time they read), and the timing models are checked against throughput derived by hand from each configuration.
- **Fast.** The Rust engine simulates a detailed 4-wide out-of-order core at millions of instructions per second on compute-bound code, and statistical sampling estimates long runs in a fraction of the time.
- **Transparent.** Every parameter is visible and editable, and the results explain themselves: top-down breakdowns, per-instruction stall profiles, a pipeline diagram and cache statistics.

## Core concepts

### Functional first, timing second

simpipe separates *what* a program computes from *when* each step happens. An ISA frontend executes the program instruction by instruction, exactly as the hardware would, and emits a stream of micro-operations. The timing models consume that stream and decide in which cycle every micro-op is fetched, issued, executed and retired. This split is what lets you change any timing parameter without worrying that the program now computes something different.

<figure class="diagram">
<svg viewBox="0 24 760 182" role="img" aria-labelledby="ff-t ff-d" class="archsvg">
<title id="ff-t">Functional-first simulation</title>
<desc id="ff-d">A program is executed exactly by a functional frontend, which produces a correct-path micro-op stream. The timing model turns that stream into cycles, talking to branch predictors and the memory system, and produces statistics.</desc>
<rect x="1" y="60" width="120" height="80" rx="10" class="a-box a-box--soft"/>
<text x="61" y="94" text-anchor="middle" class="a-t a-b">Program</text>
<text x="61" y="114" text-anchor="middle" class="a-m">ELF, .s, .o, .simt</text>
<path d="M123 100H151" class="a-line"/><path d="M146 95l6 5-6 5" class="a-line"/>
<rect x="155" y="40" width="172" height="120" rx="10" class="a-box"/>
<text x="241" y="72" text-anchor="middle" class="a-h">FUNCTIONAL</text>
<text x="241" y="96" text-anchor="middle" class="a-t">executes exactly</text>
<text x="241" y="116" text-anchor="middle" class="a-m">registers, memory,</text>
<text x="241" y="134" text-anchor="middle" class="a-m">Linux system calls</text>
<path d="M329 100H419" class="a-flow"/><path d="M413 95l7 5-7 5" class="a-line" style="stroke:var(--accent)"/>
<text x="374" y="88" text-anchor="middle" class="a-acc a-mono">micro-ops</text>
<rect x="423" y="40" width="172" height="120" rx="10" class="a-box a-box--acc"/>
<text x="509" y="72" text-anchor="middle" class="a-h">TIMING</text>
<text x="509" y="96" text-anchor="middle" class="a-t">decides when</text>
<text x="509" y="116" text-anchor="middle" class="a-m">pipeline, caches,</text>
<text x="509" y="134" text-anchor="middle" class="a-m">DRAM, predictors</text>
<path d="M597 100H625" class="a-line"/><path d="M620 95l6 5-6 5" class="a-line"/>
<rect x="629" y="60" width="130" height="80" rx="10" class="a-box a-box--soft"/>
<text x="694" y="94" text-anchor="middle" class="a-t a-b">Statistics</text>
<text x="694" y="114" text-anchor="middle" class="a-m">IPC, top-down, MPKI</text>
<text x="241" y="186" text-anchor="middle" class="a-m">what the program computes</text>
<text x="509" y="186" text-anchor="middle" class="a-m">how long it takes</text>
</svg>
<figcaption>The frontend depends on the timing model only for the simulated time a program reads, so changing the machine never changes the results of a program that does not act on the clock.</figcaption>
</figure>

Two consequences are worth remembering:

- **Results are deterministic and comparable.** Two configurations commit exactly the same instructions, so a difference in cycles is caused by the machine, not by a different execution.
- **The wrong path is optional.** By default a branch misprediction is charged in time: fetch is blocked until the branch resolves, plus a redirect penalty, and the wrong path does not touch the caches. With `ooo.wrong_path = true` the out-of-order core fetches and executes the mispredicted path speculatively, as hardware does. When the branch resolves, the frontend restores the exact architectural state, so the results stay identical. See [wrong-path execution](results.html#wrong-path-execution); the [accuracy page](accuracy.html) lists the other modelling choices.

### Micro-ops

Every instruction is turned into one or more **micro-ops** (uops). A micro-op is a small operation with a class (integer ALU, load, store, branch, floating-point multiply, and so on), source and destination registers, and, for memory operations, an address and a size. RISC-V instructions are usually one micro-op. x86-64 instructions such as `add [rax], rbx` are *cracked* into several (load, add, store). The timing model schedules micro-ops, which is why reports count both instructions and uops.

### Cores

simpipe has two CPU core models:

- The **in-order pipeline** issues instructions in program order. It supports fine-grained multithreading with four thread-selection policies, configurable depth, optional forwarding and branch prediction. It is the descendant of the original simpipe model.
- The **out-of-order core** renames registers, keeps up to hundreds of instructions in a reorder buffer (ROB), issues them as soon as their operands are ready, and retires them in order. It models fetch blocks, a unified scheduler, load and store queues with memory-dependence prediction, store-to-load forwarding and functional-unit pools. With `ooo.threads` it becomes a simultaneous multithreading (SMT) core whose hardware threads issue in the same cycles.

You can run several cores (`cores = N`), each with private L1 and L2 caches and a shared L3. By default each core runs its own copy of the program. With `--multithreaded`, the cores run the threads of one pthreads or OpenMP program, which share its memory. A coherence directory keeps their caches coherent, optionally over a ring, mesh or crossbar (see [Multithreaded programs](multicore.html)).

### Caches, DRAM and branch predictors

The memory system has any number of set-associative cache levels, each with MSHRs (miss status holding registers, the slots that track outstanding misses), prefetchers and a replacement policy. Behind them sits a DRAM controller model with FR-FCFS scheduling, standard DDR timing parameters, refresh, read/write turnarounds, open, closed or timeout page policies and hashed address mappings.

For branch prediction you can choose TAGE, TAGE-SC-L, hashed perceptron, tournament, gshare, bimodal, static or perfect predictors, together with a BTB, a return-address stack and a path-table or ITTAGE indirect-target predictor. New predictors plug in through a small trait interface (see [Extending simpipe](extending.html)).

### Presets and parameters

A configuration is one tree of parameters. **Presets** are named starting points, from a scalar teaching pipeline to an 8-wide core. Pick the one closest to what you want to study, then change what you need:

| Preset | What it models |
|---|---|
| `inorder-scalar` | Scalar in-order pipeline, bimodal predictor (classic 5-stage RISC) |
| `inorder-dual` | Dual-issue in-order core with gshare (embedded application class) |
| `simpipe-mt` | The original simpipe: 4-thread barrel processor, EVENT policy |
| `ooo-small` | 2-wide out-of-order, 64-entry ROB |
| `ooo-medium` | 4-wide out-of-order, 192-entry ROB, TAGE (mobile performance class); the default |
| `ooo-large` | 8-wide fetch, 6-wide rename, 512-entry ROB |
| `ideal` | Very wide core with perfect caches and prediction, for limit studies |

You can override any field: `-s ooo.rob_size=256` on the command line, `cfg["ooo.rob_size"] = 256` in Python, or the configuration panel in the GUI. The [configuration reference](configuration.html) documents every parameter.

### The SIMT GPU

The GPU is a separate device model: a contemporary GPU-style SIMT (single instruction, multiple threads) machine. It has compute units (CUs), sub-groups (SGs) of threads that issue one instruction together, SG schedulers, work-groups (WGs) sharing a local memory, memory coalescing and a cache hierarchy. It models no vendor product, so every parameter is documented.

You program it in an open assembly language (`.simt` files), or in [OpenCL C](opencl.html) compiled through SPIR-V. Work-groups synchronize with barriers, scoped fences, collectives and, in cooperative launches, a grid-wide barrier, all of them timed. The same kernel can also run with independent thread scheduling (per-thread PCs, as on recent GPUs) or on an array of scalar MIMD cores per CU (`exec_model`), so you can compare the cost of each design.

## Three ways to use simpipe

| Interface | Best for | Start here |
|---|---|---|
| `simpipe` command line | Batch runs, scripts, CI, quick checks | [CLI reference](cli.html) |
| `import simpipe` | Notebooks, design-space exploration, plots | [Python guide](python.html) |
| `simpipe-ui` desktop app | Teaching, debugging, building intuition | [GUI tour](gui.html) |

All three use the same engine and the same configuration tree, so a configuration you save in the GUI loads unchanged in Python or on the command line. Start with whichever feels most natural; you can switch at any time.

## How these guides are organized

1. **Getting started**: this page and the [quick start](quick-start.html).
2. **Using simpipe**: the [GUI](gui.html), [running programs](running-programs.html), [multithreaded programs](multicore.html), the [CLI](cli.html), [configuration](configuration.html) and [Python](python.html).
3. **Custom architectures**: [architectures in Python](custom-architectures.html), [hardware components written in Python](python-components.html), [Python mode](python-mode.html) for the CLI and the app, and [architecture figures](architecture-figures.html).
4. **Analysis**: [understanding results](results.html) (IPC, top-down, MPKI, occupancy and more) and [energy and power](energy.html).
5. **GPU**: [SIMT programming](gpu-simt.html), [OpenCL kernels](opencl.html) and [CPU + GPU simulation](heterogeneous.html).
6. **Teaching**: [labs and tips for instructors](teaching.html).
7. **Reference**: [accuracy](accuracy.html), the [FAQ](faq.html) and [how to cite simpipe](cite.html).
8. **Developing**: [extending simpipe](extending.html) with your own components, the [architecture guide](architecture.html) to the source code, and the [API reference](api.html).

:::tip Search
Press <kbd>/</kbd> anywhere in the docs to search. Parameter names such as `mshrs` or `thread_policy` work well as search terms.
:::

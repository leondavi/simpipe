---
title: Python guide
description: The simpipe Python API - Config, Simulator, run and step, statistics and top-down, pipeline views, parallel sweeps with pandas and matplotlib, sampling, the GPU Device, Kernel and Buffer, and the legacy v1 API.
lede: `import simpipe` gives you the full engine from Python: presets and validated overrides, step-by-step control and inspection, statistics as plain dictionaries, parallel sweeps that release the GIL, and the GPU. The outputs shown on this page come from a release build; rerun a command to check it against your version.
---

## Installing

Every release carries prebuilt wheels for Python 3.9 or newer on Linux (x86-64, ARM64) and macOS (Apple silicon and Intel):

```shell
python3 -m venv .venv && source .venv/bin/activate
pip install simpipe -f https://github.com/leondavi/simpipe/releases/expanded_assets/v0.1.4
pip install pandas matplotlib numpy    # optional, for tables, plots and arrays
python -c "import simpipe; print(simpipe.__version__)"
```

`sp.run("coremark", ...)` finds the bundled benchmarks and assembly programs by name when simpipe is installed with the [one-line installer](quick-start.html) (or `SIMPIPE_HOME` points to a folder with the examples); any other program is given by its path.

On other systems, or for the newest changes, build the package from a checkout with [maturin](https://www.maturin.rs): `pip install maturin && maturin develop` in the repository, inside an active virtual environment. Re-run it after pulling new changes. Plain `maturin develop` already builds the engine optimized (the `release-py` profile set in `pyproject.toml`), so `--release` is not needed.

## A one-liner

```python
import simpipe as sp

st = sp.run("examples/bin/riscv/embench-crc32", "ooo-medium")
print(st)
print(st.ipc, st.cycles, st.insts)
```

```output
Stats(ooo-medium: 5433531 insts, 2110429 cycles, IPC 2.575, branch MPKI 0.04, L1D miss 0.0%)
2.574609712053805 2110429 5433531
```

`sp.run(program, config, args=(), stdin=None, env=None, files=None, out_dir=None, **overrides)` builds a simulator, runs it to completion and returns a `Stats` object. `program` can be a path, RISC-V assembly source text, ELF bytes or a `Program`. `config` can be a preset name, a `Config`, a dictionary or `None` (meaning `ooo-medium`). `args`, `stdin`, `env` and `files` are passed to the program as for `Simulator` (below); with `out_dir`, the files the program created or changed are written there afterwards, like the CLI's `--out-dir`. Keyword overrides use double underscores for dots:

```python
st = sp.run("prog", "ooo-medium", ooo__rob_size=256, bpred__kind="gshare", mem__l3=None)
```

## Config

A `Config` wraps the engine's configuration tree with dotted-path access.

```python
cfg = sp.Config.preset("ooo-medium")
cfg["ooo.rob_size"] = 256                                  # set
cfg.set("bpred.kind", "gshare").set("mem.l3", None)        # chainable
cfg["mem.l1d.prefetcher"] = {"kind": "stride", "degree": 4, "table": 64}
print(cfg["mem.l1d.size_kb"])                              # get -> 32
print(list(cfg.keys("bpred"))[:4])
```

```output
32
['bpred.kind', 'bpred.table_bits', 'bpred.history_bits', 'bpred.btb_entries']
```

A misspelled key raises `KeyError` immediately, with the valid keys:

```output
KeyError: "unknown config key `rob_sz` in `ooo.rob_sz`; valid: ['commit_width', 'decode_redirect_penalty', 'fetch_block_bytes', ...]"
```

| Method | What it does |
|---|---|
| `Config.preset(name, **overrides)` | Start from a preset |
| `Config.from_dict(partial)` | Merge a partial tree (optionally with `"preset"`) over a preset |
| `Config.from_file(path)` | Load a JSON or TOML file (TOML needs Python 3.11+ or `tomli`) |
| `cfg[path]`, `cfg.get(path, default)` | Read a value |
| `cfg[path] = v`, `cfg.set(path, v)`, `cfg.update({...})` | Change values (setting a DRAM `preset` loads it) |
| `cfg.copy()` | Independent copy |
| `cfg.validate()` | Validate with the engine now (raises `ValueError`) |
| `cfg.keys(prefix="")` | Iterate leaf paths |
| `cfg.to_dict()`, `cfg.to_json()`, `cfg.to_toml()` | Export |
| `cfg.save(path)` | Write a TOML file for a `.toml` path, JSON otherwise; `Config.from_file` and `simpipe -c` read both back |
| `sp.presets()`, `sp.gpu_presets()` | List presets |
| `sp.dram_presets()` | List DRAM technologies; `cfg.set("mem.dram.preset", "ddr5-4800")` (GPU: `dram.preset`) loads one into the DRAM keys, and keys set after it override it ([DRAM technologies](configuration.html#dram-technologies-and-clocks)) |

Type and range errors are caught by the engine when the simulation is built, or earlier if you call `cfg.validate()`.

## Simulator: run, step and inspect

`Simulator` gives you control over a single simulation.

```python
sim = sp.Simulator("examples/riscv/dep_chain.s", "ooo-medium", sim__pipeview_capacity=64)

sim.step(100)                         # advance up to 100 cycles; returns True while running
print(sim.cycle, sim.committed, sim.done, hex(sim.pc()))
print(sim.disasm(n=3))                # [(pc, text), ...] from the current PC

stats = sim.run()                     # run to completion
print(sim.output)                     # program stdout/stderr
```

```output
100 0 False 0x10004
[(65540, 'addi a0, a0, 1'), (65544, 'addi a0, a0, 1'), (65548, 'addi a0, a0, 1')]
```

After 100 cycles nothing has committed yet: the first instruction fetches miss all the way to DRAM. That is the kind of detail stepping makes visible.

| Member | What it does |
|---|---|
| `Simulator(program, config=None, args=(), stdin=None, env=None, files=None, **overrides)` | Build a simulation. `args` is the full argument vector, `argv[0]` included; when empty, the program gets its file name (without directories) as `argv[0]`. `stdin` is bytes or text the program reads; `env` is a dict or `KEY=VALUE` list extending the default environment; `files` maps guest paths to contents (`bytes`) or host paths, the initial contents of the program's in-memory [guest file system](running-programs.html#guest-files) |
| `run()` | Run to completion or a stop condition; returns `Stats` |
| `step(cycles=1)` | Advance up to `cycles` cycles; `True` while running |
| `run_until(insts, chunk=10000)` | Run until at least `insts` instructions have committed |
| `run_sampled(unit, interval, warmup)` | SMARTS sampling (below) |
| `stats` | Statistics so far, at any point |
| `cycle`, `committed`, `done` | Progress |
| `output` | Program output |
| `report()` | The text report the CLI prints |
| `regs(core=0, thread=0)` | Register values as a dict, including `pc` |
| `pc(core=0, thread=0)` | Current PC |
| `disasm(pc=None, n=16)` | Disassembly |
| `symbols()` | Symbol table `{name: address}` |
| `pipeview(core=0)` | Recorded pipeline timelines (needs `sim.pipeview_capacity`) |
| `kanata(path=None, core=0)` | Kanata log text, written to `path` if given |
| `written_files(core=0, thread=0)` | Files the program created or changed: `{guest path: bytes}` (deleted files and unchanged inputs are not included) |
| `write_files(out_dir, core=0, thread=0)` | Write those files under the host directory `out_dir` at their guest paths, like `--out-dir`; returns how many |
| `run_with(callback, every=10000)` | Run to completion, calling `callback(sim)` every `every` cycles; returning `False` stops early |
| `symbol(name)`, `address(where)` | A symbol's address (`KeyError` naming close matches); `address` also takes `"name+offset"` |
| `read_mem(addr, size)`, `write_mem(addr, data)` | Raw bytes of guest memory; `addr` is an address or a symbol |
| `read_int(addr, size=8, signed=False)`, `write_int(addr, value, size=8)` | Little-endian integers |
| `read_array(addr, count, dtype="u32")`, `write_array(addr, values, dtype="u32")` | Arrays of `u8`..`u64`, `i8`..`i64`, `f32`, `f64` |
| `read_cstring(addr, max_len=4096)` | A NUL-terminated string |

### Periodic callbacks

`run_with` steps the simulation and calls a function between steps, for live plots or custom stop conditions. Stepping does not change results: a run in steps of any size is the same as `run()`.

```python
ipc = []
sim = sp.Simulator("dep_chain.s", "ooo-medium")
final = sim.run_with(lambda s: ipc.append(s.stats.ipc), every=5000)
# Stop at the first 100000 committed instructions:
sim = sp.Simulator("coremark", "ooo-medium")
sim.run_with(lambda s: s.committed < 100_000, every=1000)
```

There is no per-instruction callback: calling into Python on every commit would slow simulation by orders of magnitude, so the hook works at a granularity of cycles. For per-instruction detail use the pipeline records below, the `--profile` hot-PC table, or the Kanata log.

### Guest memory

The program's memory can be read and written from Python at any time, without costing simulated time. Addresses are integers or symbol names, optionally with an offset:

```python
sim = sp.Simulator("prog.elf", "ooo-medium")
sim.write_array("input", [5, 3, 9, 1], "i32")   # set the program's input before it runs
sim.write_int("count", 4, size=4)
sim.run()
print(sim.read_array("input", 4, "i32"), sim.read_cstring("message"))
```

Reads return the functional state of the program, which runs ahead of commit by the instructions in flight (at most the core's window). Writes are seen by instructions that have not executed yet; write before the first step for results that do not depend on how the run is stepped. Memory never written reads as zero. `core=` and `thread=` select another hardware thread.

### Pipeline records

With `sim.pipeview_capacity` set, `pipeview()` returns the last N micro-ops, in fetch order, with the cycle each stage started: fetch, decode, issue queue (rename), execute (issue), complete, retire. A stage that was never reached is 0 (in-order cores have no rename stage); fetch is always reached, possibly in cycle 0. A squashed micro-op is followed by its replay (wrong-path micro-ops, with `ooo.wrong_path`, are squashed and never replayed), and its retire entry is the cycle of the flush. `resolve` is the cycle a mispredicted branch resolved and redirected fetch:

```python
pv = sim.pipeview()
print(pv[0])
sim.kanata("dep_chain.kanata")      # open in the Konata viewer
```

```output
{'id': 39941, 'tid': 0, 'seq': 39941, 'pc': 65620, 'uop_idx': 0, 'class': 'branch', 'stages': [22158, 22159, 22163, 22165, 22166, 22166], 'squashed': False, 'mispredicted': False, 'resolve': 0, 'mem_latency': 0, 'disasm': 'bnez t6, 0x10030'}
```

## Statistics

`Stats` is a dictionary whose keys are also attributes, all the way down. The [results page](results.html) explains what each number means.

```python
st = sp.run("examples/bin/riscv/embench-crc32", "ooo-medium")
print({k: round(v, 3) for k, v in st.topdown().items()})
print(st.cache("l1d").miss_rate, st.core.bpred.mispredicts, st.core.branch_mpki)
print(st.dram)
```

```output
{'retiring': 0.644, 'bad_speculation': 0.002, 'frontend_bound': 0.354, 'backend_memory': 0.001, 'backend_core': 0.0}
0.00018960697183409818 237 0.04361804506130544
{'reads': 109, 'writes': 0, 'row_hits': 101, 'row_misses': 8, 'row_conflicts': 0, 'total_latency': 9788, 'bus_busy_cycles': 872, 'bytes': 6976, 'write_drains': 0, 'reordered_hits': 0, 'turnarounds': 0, 'refresh_delays': 0}
```

| Field or method | Contents |
|---|---|
| `cycles`, `insts`, `ipc`, `exit_code`, `stop_reason` | Whole-run results |
| `host_seconds`, `kips` | Host time and simulation speed |
| `core` | Core 0 (shortcut for `cores[0]`) |
| `branch_mpki()` | Branch mispredictions per 1000 instructions over all cores |
| `level_miss_rate("l1d")` | Miss rate of a cache level over all cores' instances (`l1d.0`, `l1d.1`, ...); `None` if the level does not exist |
| `meta` | What produced the result: version, command, program digests, the full configuration ([details](results.html#reproducing-a-result)) |
| `cores[i]` | Per core: `ipc`, `cpi`, `uops`, `bpred`, `branch_mpki`, `topdown`, `stalls`, `op_mix`, `squashed_uops`, `loads`, `stores`, `store_forwards`, `avg_rob_occupancy`, `avg_iq_occupancy`, `avg_load_latency`, `fu_busy`, `wrong_path` ([wrong-path execution](results.html#wrong-path-execution)) |
| `caches` | List of cache levels; `cache("l1d")` finds one by exact name (with several cores, private caches are `l1d.0`, `l1d.1`, ...) |
| `dram` | Reads, writes, row hits/misses/conflicts, latency, bytes, and the controller's reordered row hits, read/write turnarounds and refresh delays |
| `samples` | Time series (needs `sim.sample_interval`) |
| `profile` | Hot PCs (needs `sim.profile`) |
| `topdown(core=0)` | Top-down fractions of issue slots |
| `topdown_level2(core=0)` | Level-2 fractions: memory by level (`memory_l1` ... `memory_dram`, `memory_store`) and `frontend_latency` / `frontend_bandwidth` |
| `profile_table(sort="cycles", n=None)` | Per-PC profile entries sorted by a column (`cycles`, `count`, `stall`, `misses`, `l2_misses`, `l3_misses`, `mispredicts`, `load_latency`, `bad_spec`), see [per-instruction profile](results.html#per-instruction-profile) |
| `summary()` | One-line summary |
| `flat()` | All numeric leaves as `{"a.b.c": value}` (without `meta`), handy for DataFrames |
| `to_pandas_samples()` | Time series as a DataFrame |
| `plot_topdown(ax=None)` | Stacked top-down bar (matplotlib) |

### Time series

```python
st = sp.run("examples/riscv/branchy.s", "ooo-medium", sim__sample_interval=2000)
print(len(st.samples), st.samples[1])
```

```output
40 {'cycle': 4000, 'insts': 3088, 'ipc': 0.8115, 'l1d_miss_rate': 0.0, 'branch_mpki': 51.13986444855206, 'rob_occupancy': 0.0}
```

With pandas installed, `st.to_pandas_samples()` returns the same data as a DataFrame, ready for `df.plot(x="cycle", y="ipc")`.

## Sweeps

`sp.sweep` runs a program over a grid of parameter values in parallel. The engine releases the GIL while it simulates, so a thread pool uses every core.

```python
rows = sp.sweep("examples/riscv/branchy.s", "ooo-medium",
                {"bpred.kind": ["bimodal", "gshare", "tage", "perfect"]})
print(sp.table(rows, ["bpred.kind", "ipc", "branch_mpki"]))
```

```output
bpred.kind  ipc     branch_mpki
----------  ------  -----------
bimodal     0.7929  60.32
gshare      1.072   30.65
tage        1.108   27.61
perfect     1.843   0
```

Each row holds the parameters, the metrics (by default `cycles`, `insts`, `ipc`, `branch_mpki`, `l1d_miss_rate`, `l2_miss_rate`, all over every core like the CLI's `simpipe sweep` columns), and `error` (`None` when the run succeeded). Several parameters give their cartesian product; pass your own metrics as dotted paths into the statistics or as functions:

```python
rows = sp.sweep("examples/riscv/dep_chain.s", "ooo-medium",
                {"ooo.rob_size": [16, 32, 64], "ooo.issue_width": [2, 6]},
                metrics={"ipc": "ipc", "retiring": lambda s: s.topdown()["retiring"]})
```

| Argument | Meaning |
|---|---|
| `program`, `config` | As for `sp.run` |
| `params` | `{"path": [values]}` (cartesian product) or a list of `{"path": value}` points |
| `metrics` | `{name: "dotted.path" or callable(stats)}` |
| `jobs` | Threads (default: one per CPU, at most one per point) |
| `keep_stats` | Also store the full `Stats` in each row under `"stats"` |
| `args` | Program arguments (full argv) |
| `stdin`, `env`, `files` | Program inputs given to every run, as for `sp.run` (host files are read once) |
| `out_dir` | Write the files each run created or changed under `out_dir/<i>`, `i` being the row's index |
| `on_result` | Callback called with each finished row, for progress bars |

`sp.compare(program, {"name": config, ...})` runs one program on several named configurations, and `sp.grid(params)` returns the list of points without running anything.

```python
res = sp.compare("examples/riscv/branchy.s", {"small": "ooo-small", "big": "ooo-large"})
print(sp.table(res, ["config", "ipc", "branch_mpki"]))
```

```output
config  ipc    branch_mpki
------  -----  -----------
small   1.046  30.65
big     1.068  28.81
```

### Into pandas and matplotlib

```python title="rob_sweep.py"
import matplotlib.pyplot as plt
import simpipe as sp

rows = sp.sweep("examples/riscv/mlp.s", "ooo-medium",
                {"ooo.rob_size": [32, 64, 128, 256], "mem.l1d.mshrs": [4, 16]})
df = sp.to_dataframe(rows)                      # requires pandas

for mshrs, g in df.groupby("mem.l1d.mshrs"):
    plt.plot(g["ooo.rob_size"], g["ipc"], marker="o", label=f"{mshrs} MSHRs")
plt.xscale("log", base=2)
plt.xlabel("ROB entries"); plt.ylabel("IPC"); plt.legend()
plt.savefig("rob_sweep.png", dpi=150, bbox_inches="tight")
```

`examples/python/rob_sweep.py` is a complete script in the same style; it sweeps the ROB size against the branch predictor and prints a table as well.

:::tip Keep sweeps fast
Memory-bound programs simulate more slowly than compute-bound ones because every miss is modelled in detail. Cap each point with `sim__max_insts`, for example `sp.sweep(prog, sp.Config.preset("ooo-medium", sim__max_insts=2_000_000), ...)`, while you explore, then run the final points to completion.
:::

## Statistical sampling

For long programs, SMARTS sampling measures short units in detail and warms caches and predictors functionally in between:

```python
s = sp.Simulator("examples/riscv/build/kernels", "ooo-medium").run_sampled(unit=10_000, interval=200_000)
print(s.ipc_estimate, s.cpi_mean, s.cpi_ci95, s.rel_error_95, s.units)
```

```output
1.2870537393242858 0.7769683343020382 0.12115183313000451 0.1559289198559642 177
```

| Field | Meaning |
|---|---|
| `ipc_estimate`, `cycles_estimate` | The estimates for the whole program |
| `cpi_mean`, `cpi_stddev` | Mean and standard deviation of the per-unit CPI |
| `cpi_ci95`, `rel_error_95` | Half-width of the 95% confidence interval, absolute and relative to the mean |
| `units`, `unit_insts`, `interval_insts` | How many units were measured, and their spacing |
| `detail_warmup_insts` | Detailed, unmeasured instructions before each unit (`warmup=`, default 5000; see the [bias note](cli.html#statistical-sampling)) |
| `total_insts`, `measured_insts`, `measured_cycles` | Coverage |
| `unit_samples` | `(instructions, cycles)` of every unit |
| `detailed` | Full statistics of the measured units |

The confidence interval describes the *statistical* uncertainty: here CPI 0.777 plus or minus 15.6%, because this program has strongly different phases. The actual estimate is far closer: the full detailed run of the same program has IPC 1.2896, 0.2% away from the estimate of 1.2871. More units (a smaller `interval`) narrow the interval.

## Checkpoints and SimPoint

`sp.checkpoint` runs a program functionally and saves its state at instruction counts or at `"roi"` (the region-of-interest marker); it returns the files' contents and writes them when given `out`. A checkpoint is a program like any other: pass its path, or `sp.Program.checkpoint(data)`, to `sp.run`, `Simulator` or `sp.sweep`.

```python
data, = sp.checkpoint("coremark", at=[2_000_000], out="coremark-2M.ckpt")
small = sp.run("coremark-2M.ckpt", "inorder-scalar", sim__warmup_insts=100_000, sim__max_insts=500_000)
large = sp.run(sp.Program.checkpoint(data), "ooo-large", sim__warmup_insts=100_000, sim__max_insts=500_000)
print(small.ipc, large.ipc)
```

The SimPoint flow (see [checkpoints and SimPoint](running-programs.html#checkpoints-and-simpoint)) has one function per step. `sp.bbv` returns the basic-block vectors as `.bb` text, and writes them with `out=`. `sp.checkpoint_simpoints` takes the SimPoint tool's `.simpoints` and `.weights` files (paths or their text) and saves the checkpoints and their plan into a directory. `sp.run_simpoints` simulates them under a configuration and returns the per-point results with `weighted_cpi` and `weighted_ipc`.

```python
sp.bbv("prog", interval=10_000_000, out="prog.bb")
# ... run the SimPoint tool on prog.bb ...
sp.checkpoint_simpoints("prog", "prog.simpoints", "prog.weights", interval=10_000_000,
                        warmup=1_000_000, out_dir="points")
for preset in ["ooo-medium", "ooo-large"]:
    r = sp.run_simpoints("points", preset)
    print(preset, r["weighted_cpi"], r["weighted_ipc"])
```

## GPU: Device, Kernel and Buffer

A kernel launches on a `grid` of **Work-Groups (WGs)** of `block` threads each. Each WG runs on one **Compute Unit (CU)**, in **Sub-Groups (SGs)** of `warp_size` lanes, and shares the CU's **local memory** (OpenCL's `__local`, declared with `.shared` in `.simt`).

```python
from simpipe import gpu

dev = gpu.Device("edu-small")                          # or gpu.Device("edu-small", scheduler="lrr")
a = dev.array([float(i) for i in range(1024)], "f32")  # allocate and fill
b = dev.array([1.0] * 1024, "f32")
c = dev.zeros(1024, "f32")

k = gpu.Kernel.from_file("examples/gpu/vector_add.simt")
print(k, dev.occupancy(k, 256))

st = dev.launch(k, grid=4, block=256, args=[a, b, c, 1024])
print(st, c.read(5))
print(st.simd_efficiency, st.achieved_occupancy, st.occupancy_limiter, st.coalescing_efficiency)
```

```output
Kernel(name="vector_add", instructions=19, regs=15) (4, 'SGs', 1.0)
GpuStats(cycles=998, ipc=0.6092184368737475) [1. 2. 3. 4. 5.]
1.0 0.2238818424566088 SGs 1.0
```

Arguments are passed in the order the kernel reads them with `ld.param`: buffers become their device address, Python `int` a 32-bit integer, Python `float` the bits of an `f32`. Unlike the CLI, you can mix them in any order.

| API | What it does |
|---|---|
| `gpu.Device(config="edu-small", **overrides)` | A simulated GPU with its own memory; overrides use `__` for dots, for example `exec_model="mimd", mimd__coalesce_window=4` |
| `dev.array(values, dtype=None)` | Allocate and fill (lists or NumPy arrays; dtype `f32`, `u32`, `i32`) |
| `dev.zeros(n, dtype)`, `dev.alloc(n, dtype)` | Allocate zero-filled memory |
| `dev.occupancy(kernel, block)` | `(WGs per CU, limiting_resource, occupancy)` without launching; the limiter is `SGs`, `WGs`, `registers` or `local memory` |
| `dev.launch(kernel, grid, block, args)` | Launch `grid` WGs of `block` threads; returns `GpuStats`. `grid` and `block` are ints or tuples |
| `dev.free_all()` | Release all buffers |
| `buf.read(n=None, numpy=None)`, `buf.write(values)` | Copy data back and forth (NumPy arrays if NumPy is installed) |
| `gpu.Kernel(source)`, `gpu.Kernel.from_file(path, name=None)` | Assemble a kernel (`name` selects one of several in a file) |
| `kernel.name`, `regs_used`, `shared_bytes`, `disasm()` | Kernel information (`shared_bytes` is the local memory per WG) and the listing with reconvergence points |
| `gpu.Kernel.from_opencl(src)`, `from_spirv(data)` | OpenCL C and SPIR-V; see [OpenCL kernels](opencl.html) |
| `dev.begin(kernel, grid, block, args)` | Start a stepped launch; returns a `LaunchRun` (below) |

`GpuStats` is a dictionary whose keys are also attributes. It holds every launch statistic. Field names keep their historical spelling: `warp` means SG, `block` WG, `sm` CU and `shared` local memory (so `warp_insts` counts SG instructions and `blocks_per_sm` is WGs per CU):

| Group | Fields |
|---|---|
| Launch | `kernel`, `grid`, `block`, `warps_per_block`, `regs_per_thread` |
| Throughput | `cycles`, `warp_insts`, `thread_insts`, `ipc`, `ipc_per_sm`, `sm_active_cycles`, `sm_warp_insts` |
| Occupancy | `achieved_occupancy`, `theoretical_occupancy`, `occupancy_limiter`, `blocks_per_sm` |
| Control flow | `simd_efficiency`, `branches`, `divergent_branches`, `lane_activity` (issued instructions by number of active lanes) |
| Issue slots | `stalls` (`issued`, `scoreboard`, `memory`, `pipeline`, `mem_throttle`, `barrier`, `idle`, `drained`), `scheduler_stalls` (the same per scheduler or MIMD core), `unit_mix` (`alu`, `sfu`, `ldst`, `ctrl`, `matrix`) |
| Global memory | `global_load_insts`, `global_store_insts`, `global_load_transactions`, `global_store_transactions`, `global_atomic_transactions`, `global_requested_bytes`, `global_transferred_bytes`, `coalescing_efficiency` |
| Local memory, atomics, barriers | `shared_insts`, `shared_bank_conflicts`, `atomic_insts`, `barriers` |
| Caches and DRAM | `l1`, `l2` (the same fields as CPU caches), `l1_hit_rate`, `l2_hit_rate`, `dram`, `l2_flush_lines` and `l2_flush_cycles` (the L2 write-back at the end of the launch, included in `dram`) |
| Profile | `pc_profile` (per instruction: `pc`, `line`, `text`, `execs`, `thread_execs`, `stalls` by reason, `sectors`, `transactions`, `bank_conflicts`), `flops` (`fp32`, `fp16`, `bf16`, `int8`, `matrix_fp16`, `matrix_int8`, `sfu`), `mem_bytes` (`local`, `l1`, `l2`, `dram`), `roofline` (achieved and peak rates, `arithmetic_intensity`, `ridge_point`, `bound`, `ceilings`) |
| Memory model | `memory_model`, `stale_loads` |
| Execution model | `exec_model`, `thread_ipc`, `issue_utilization`, `issue_units_per_sm`, `threads_per_issue_unit`, `logical_warp_size`, `reconvergences` and `its_yields` (ITS), `collectives` and `coalesce_merges` (MIMD) |
| Time series | `timeline` (needs `timeline_interval`) |

The [GPU guide](gpu-simt.html) explains them. `stats.hot_instructions(n)` returns the `n` instructions that took the most issue slots, `stats.profile_table(n)` prints them, `stats.bound()` gives the roofline verdict, and `stats.plot_roofline()` draws the roofline with matplotlib.

### Stepping a launch

`dev.begin` starts a launch that advances in steps. Between steps, `stats()` gives the statistics of the cycles so far and `read(buf)` the contents of a buffer as the launch has written it. Run to the end in steps of any size, the results are exactly those of `dev.launch`:

```python
run = dev.begin(k, grid=4, block=256, args=[a, b, c, 1024])
while run.step(100):
    print(run.cycle, run.stats().thread_insts, run.read(c, 4))
final = run.finish()            # also stored as dev.last_stats
```

| `LaunchRun` member | What it does |
|---|---|
| `step(cycles=1000)` | Advance at most `cycles` cycles; `True` while unfinished. A kernel error raises here |
| `cycle`, `done` | Progress |
| `stats()` | `GpuStats` of the cycles so far (timeline windows still open are left out) |
| `read(buf, n=None, numpy=None)` | A buffer as written so far |
| `run_with(callback, every=1000)` | Run to the end, calling `callback(run)` every `every` cycles; returning `False` abandons the launch |
| `finish()` | Run to the end; the final `GpuStats` |
| `abandon()` | Stop here; memory keeps what was written |

While a launch is in progress the device belongs to it: other calls on the device or its buffers raise `RuntimeError` until it is finished or abandoned. Used in a `with` block, the launch is abandoned on exit unless it was finished.

### Notebooks

`Stats` and `GpuStats` display as summary tables in Jupyter. [`design_space.ipynb`](https://github.com/leondavi/simpipe/blob/master/examples/python/design_space.ipynb) sweeps the ROB size against the L1D MSHRs, plots the result, follows IPC during a run and steps a GPU launch.

### Comparing SG schedulers

```python
k = gpu.Kernel.from_file("examples/gpu/divergence_demo.simt")
for policy in ["lrr", "gto", "two_level"]:
    dev = gpu.Device("edu-small", scheduler=policy)
    out = dev.zeros(4096, "u32")
    s = dev.launch(k, grid=16, block=256, args=[out])
    print(policy, s.cycles, round(s.simd_efficiency, 3), s.divergent_branches, out.read(4, numpy=False))
```

```output
lrr 1167 0.717 128 [40, 24, 40, 24]
gto 1197 0.717 128 [40, 24, 40, 24]
two_level 1171 0.717 128 [40, 24, 40, 24]
```

### Choosing an execution model

`exec_model` selects how threads issue: `simt` (the default, lockstep SGs), `its` (independent thread scheduling) or `mimd` (every thread on its own scalar core context). Pass it like any other override:

```python
k = gpu.Kernel.from_file("examples/gpu/divergence_demo.simt")
for model in ["simt", "its", "mimd"]:
    dev = gpu.Device("edu-small", exec_model=model)
    out = dev.zeros(256, "u32")
    s = dev.launch(k, grid=2, block=128, args=[out])
    print(model, s.cycles, s.warp_insts, round(s.thread_ipc, 2), round(s.issue_utilization, 3), out.read(4, numpy=False))
```

```output
simt 439 240 12.25 0.068 [40, 24, 40, 24]
its 439 240 12.25 0.068 [40, 24, 40, 24]
mimd 422 5504 12.74 0.102 [40, 24, 40, 24]
```

The results are identical. SIMT and ITS issue 240 SG instructions; under MIMD every issue slot holds one thread, so the same work takes 5,504 slots, spread over 32 cores per CU instead of 2 SG schedulers. Each thread runs only its own path, so MIMD finishes slightly sooner here. `examples/python/gpu_exec_models.py` makes the same comparison for a k-way divergent kernel and a strided copy, with and without `mimd__coalesce_window`.

### Exploring occupancy

`occupancy()` answers "how many WGs fit on a CU, and what limits it?" without running anything. Shrinking the register file shows the limiter moving:

```python
k = gpu.Kernel.from_file("examples/gpu/reduce_shared.simt")      # 16 registers, 1 KiB local memory
print(gpu.Device("edu-small").occupancy(k, 256))
print(gpu.Device("edu-small", regs_per_sm=8192).occupancy(k, 256))
```

```output
(4, 'SGs', 1.0)
(2, 'registers', 0.5)
```

## Programs, assembly and functional runs

```python
src = """
    .text
_start:
    li   t0, 1000
loop:
    addi t0, t0, -1
    bnez t0, loop
    li   a0, 0
    li   a7, 93
    ecall
"""
st = sp.run(src, "inorder-scalar")                # source text is assembled on the fly
print(st.insts, st.cycles)                        # 2004 2152

n, code, out = sp.execute("examples/riscv/build/hello")   # functional only: (instructions, exit code, output)
print(sp.disassemble(0x00100513))                 # li a0, 1
```

`sp.execute(program, max_insts=None, args=(), stdin=None, env=None, files=None, out_dir=None)` runs a program functionally, without a timing model, and returns `(instructions, exit code, output)`; the exit code is `None` if `max_insts` stopped it first. With `out_dir`, the files the program created or changed are written there.

`sp.Program.file(path)`, `Program.asm(source)`, `Program.elf(data)`, `Program.x86(code)` and `Program.checkpoint(data)` make the program type explicit; `sp.assemble(source)` returns the sections, symbols and entry point of a RISC-V source.

## Legacy v1 API

The original simpipe (v1) Python model is kept in `src_py/legacy` for reference. `simpipe.legacy` maps its `Definitions.py` parameter names onto the new in-order pipeline, so v1 experiments run unchanged at native speed:

```python
from simpipe import legacy

stats = legacy.run("data/histtab_tid_0_ctr_0.csv", NUM_THREADS=4, ISSUE_POLICY="EVENT", NUM_STAGES=4)
rows = legacy.regression("data/histtab_tid_0_ctr_0.csv")       # the original RGR permutations
cfg = legacy.to_config(NUM_THREADS=2, FORWARD_EN=True)         # inspect the translated Config
```

| v1 parameter | v2 parameter |
|---|---|
| `NUM_THREADS`, `NUM_STAGES`, `ISSUE_POLICY` | `inorder.threads`, `inorder.execute_stages`, `inorder.thread_policy` |
| `PREFETCH_DELAY`, `FETCH_SIZE`, `IQ_SIZE` | `inorder.fetch_delay`, `inorder.fetch_width`, `inorder.fetch_queue` |
| `FORWARD_EN`, `BP_EN`, `BTB_TABLE_SIZE` | `inorder.forwarding`, `inorder.branch_prediction`, `bpred.btb_entries` |
| `SPECULATIVE` | `inorder.branch_resolve_stage` |

`sp.run_trace(path, config="simpipe-mt")` replays a trace with any configuration.

## Example scripts

| Script | What it shows |
|---|---|
| [`quickstart.py`](https://github.com/leondavi/simpipe/blob/master/examples/python/quickstart.py) | One program on five cores, with a top-down table |
| [`rob_sweep.py`](https://github.com/leondavi/simpipe/blob/master/examples/python/rob_sweep.py) | ROB size times branch predictor, in parallel, with a plot |
| [`gpu_saxpy.py`](https://github.com/leondavi/simpipe/blob/master/examples/python/gpu_saxpy.py) | SAXPY under three SG schedulers |
| [`gpu_exec_models.py`](https://github.com/leondavi/simpipe/blob/master/examples/python/gpu_exec_models.py) | A k-way divergent kernel and a strided copy under the SIMT, ITS and MIMD execution models |
| [`legacy_regression.py`](https://github.com/leondavi/simpipe/blob/master/examples/python/legacy_regression.py) | The v1 regression on a gem5 trace |
| [`design_space.ipynb`](https://github.com/leondavi/simpipe/blob/master/examples/python/design_space.ipynb) | A Jupyter notebook: ROB size times L1D MSHRs with plots, IPC during a run, and a stepped GPU launch |

Every function has a docstring: `help(sp.sweep)` or `help(gpu.Device)` in a Python shell.

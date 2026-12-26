---
title: Custom architectures in Python
badge: new
description: Build your own CPU and GPU architectures in Python with simpipe.arch - typed classes for cores, functional units, caches, DRAM, interconnects and GPU compute units, validation with clear messages, evolve and diff, runs and sweeps, saving to TOML, installing by name for the CLI and the desktop app, the built-in library, and architecture figures.
lede: '`simpipe.arch` lets you describe a machine as a few readable Python objects instead of a tree of dotted keys: a `CpuArch` with its core, caches, DRAM and interconnect, or a `GpuArch` with its compute units and pipes. The objects check every value as you set it, run programs and sweeps, draw themselves, and save to an ordinary configuration file that the command line and the desktop app open by name.'
---

## Why a builder

simpipe has always been configurable: every parameter of the machine is a dotted key such as `ooo.rob_size` or `mem.l2.size_kb`, and the [configuration reference](configuration.html) lists them all. That's perfect for one change on the command line. For a whole design, though, the list gets long, and mistakes such as a misspelt key or a size in bytes where KiB was meant only show up when the engine reads the file.

`simpipe.arch` keeps the same keys but gives them a shape. Here is a whole quad-core design, built, run, swept and installed:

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
edge.figure()                                 # an SVG of the design, inline in Jupyter
st = edge.run("coremark", max_insts=2_000_000)
print(st.ipc, st.topdown())
rows = edge.sweep("mem-chase", {"mem.l2.size_kb": [256, 512, 1024]})
edge.install()                                # now `simpipe run -c edge-quad` and the app's machine picker
```

<figure class="shot"><a class="only-dark" href="../assets/figures/py-builder-dark.svg"><img src="../assets/figures/py-builder-dark.svg" loading="lazy" alt="From Python to the simulator: CpuArch or GpuArch objects, validate(), then run(), sweep() and figure() in Python, or install() and use the architecture by name with -c NAME, in the desktop app's machine picker and with simpipe arch figure NAME"></a><a class="only-light" href="../assets/figures/py-builder-light.svg"><img src="../assets/figures/py-builder-light.svg" loading="lazy" alt="From Python to the simulator: CpuArch or GpuArch objects, validate(), then run(), sweep() and figure() in Python, or install() and use the architecture by name with -c NAME, in the desktop app's machine picker and with simpipe arch figure NAME"></a><figcaption>From Python to the simulator: describe, validate, then run in Python or install and use the design by name everywhere.</figcaption></figure>

Everything in this chapter runs on simpipe's Rust models, with no extra dependencies: `simpipe.arch` is plain Python on top of the engine, and it doesn't need NumPy. Architectures that also contain [hardware components written in Python](python-components.html) are built with the same classes.

The [notebooks](https://github.com/leondavi/simpipe/tree/master/docs/notebooks) walk through complete studies: `01-custom-cpu-architectures`, `02-multicore-memory-hierarchy` and `03-custom-gpu-architecture`.

## Concepts

- **An architecture is a value.** Every class is a frozen dataclass: fields have defaults, objects compare equal when their fields do, they're hashable, and they never change after construction. `evolve()` returns a modified copy. That makes them safe to share between cells, to put in a dictionary of designs, or to use as sweep points.
- **Field names are configuration keys.** `OooCore.rob_size` is `ooo.rob_size`, `Cache.mshrs` is `mem.l1d.mshrs` (or `l2`, `l3`), `Dram.t_cas` is `mem.dram.t_cas`. Whatever the configuration reference says about a key applies to the field of the same name. The few exceptions are listed in the [key table](#key-table).
- **Defaults come from the presets.** `OooCore()` is the core of `ooo-medium`, `GpuArch()` is `edu-small`; the values are read from the engine when `simpipe.arch` is imported, so they always match your version.
- **The engine has the last word.** Fields are checked as you set them (types, ranges, choices, units), and `validate()` asks the engine, which also knows the rules that span several fields.

## The classes

```python
from simpipe.arch import (CpuArch, OooCore, InOrderCore, FuPool, FuOp, Smt, BranchPredictor,
                          Cache, Prefetcher, Memory, Dram, Coherence, Noc, Vector, Energy,
                          GpuArch, Pipe, MatrixUnit, Xbar, HostLink, Barrier, Its, Mimd,
                          CustomUnit, GpuCustomUnit, Figure, ArchError, library, units)
```

### CPU

| Class | Configuration | Holds |
|---|---|---|
| `CpuArch` | the whole tree | `name`, `description`, `preset`, `cores`, `freq_ghz`, `core`, `bpred`, `mem`, `vector`, `energy`, `custom_units`, `gpu` |
| `OooCore` | `ooo.*` | widths, `rob_size`, queues, `fus`, `wrong_path`, `threads`, `smt` |
| `InOrderCore` | `inorder.*` | `issue_width`, pipeline depth, `fus`, threads |
| `FuPool`, `FuOp` | `ooo.fus[i]`, `.ops[j]` | a pool of functional units and the operation classes it executes |
| `Smt` | `ooo.smt.*` | fetch and issue policies of SMT cores |
| `BranchPredictor` | `bpred.*` | `kind`, table sizes, BTB, return stack |
| `Memory` | `mem.*` | `perfect`, `l1i`, `l1d`, `l2`, `l3` (`None` removes a level), `dram`, `phys_alloc`, `coherence`, `noc` |
| `Cache` | `mem.l1d.*` ... | `size_kb`, `assoc`, `line_bytes`, `hit_latency`, `mshrs`, `ports`, `replacement`, `write_miss`, `prefetcher`, `inclusion` |
| `Prefetcher` | `mem.l1d.prefetcher` | `Prefetcher.none()`, `.next_line(degree=1)`, `.stride(degree=2, table=64)`, `.stream(...)`, `.best_offset(...)` |
| `Dram` | `mem.dram.*` | every timing and organisation key; `Dram.preset("ddr5-4800", channels=2)` |
| `Coherence`, `Noc` | `mem.coherence.*`, `mem.noc.*` | protocol and directory; topology, L3 slices, hop latency, link width, memory-controller placement |
| `Vector`, `Energy` | `vector.*`, `energy.*` | VLEN and datapath width; the energy model |
| `CustomUnit` | `custom.units[i]` | a custom functional unit reached by custom instructions ([below](#custom-units)) |

`FuPool` has helpers that mirror the engine's default pools: `FuPool.alu(count=4)`, `.mul()`, `.fpu()`, `.load()`, `.store()`, and `default_fus(alus, muls, fpus, loads, stores)` for a whole set.

### GPU

| Class | Configuration | Holds |
|---|---|---|
| `GpuArch` | the GPU tree | `name`, `description`, `preset`, `cus`, `sg_size`, occupancy limits, `local_mem_per_cu`, schedulers, pipes, `matrix`, `l1`, `l2`, `l2_slices`, `dram`, `xbar`, `host_link`, `barrier`, `its`, `mimd`, `energy`, `custom_units` |
| `Pipe` | `alu`, `sfu`, `ldst` | `units`, `lanes`, `latency` |
| `MatrixUnit` | `matrix.*` | `units`, `macs_per_cycle`, `int8_macs_per_cycle`, `latency` |
| `Xbar`, `HostLink`, `Barrier` | `xbar.*`, `host_link.*`, `barrier.*` | the crossbar to the L2 slices, the link to the host, barrier release |
| `Its`, `Mimd` | `its.*`, `mimd.*` | independent thread scheduling, the MIMD execution model |
| `GpuCustomUnit` | `custom_units[i]` | a custom SG-wide unit reached by `xop` instructions |

`GpuArch` reuses `Cache`, `Dram` and `Energy`.

### The key table {#key-table}

Field names match the configuration keys, with these exceptions:

| Python | Configuration |
|---|---|
| `CpuArch.core` (an `OooCore` or `InOrderCore`) | `ooo.*` or `inorder.*`; `model` follows from the class |
| `CpuArch.custom_units` | `custom.units` |
| `FuOp.cls` | `class` (a Python keyword) |
| `CpuArch.name`, `.description` | `name` and the `[arch]` table of a saved file |
| the `preset` field of `CpuArch` and `GpuArch` | `preset` of a saved file: the base of every key the file does not set |

GPU configuration keys keep the names they've always had, but `GpuArch` uses the neutral names used throughout this guide:

| `GpuArch` field | GPU configuration key |
|---|---|
| `cus` | `num_sms` |
| `sg_size` | `warp_size` |
| `max_sgs_per_cu` | `max_warps_per_sm` |
| `max_wgs_per_cu` | `max_blocks_per_sm` |
| `regs_per_cu` | `regs_per_sm` |
| `local_mem_per_cu` | `shared_mem_per_sm` (bytes) |
| `schedulers_per_cu` | `schedulers_per_sm` |
| `wg_dispatch_per_cycle` | `cta_dispatch_per_cycle` |
| `wg_launch_latency` | `block_launch_latency` |
| `local_latency`, `local_banks`, `local_bank_bytes` | `shared_latency`, `shared_banks`, `shared_bank_bytes` |
| `mimd.cores_per_cu` | `mimd.cores_per_sm` |

Run controls (`sim.*`: instruction limits, warm-up, sampling, `sim.multithreaded`) describe an experiment, not a machine, so they are not part of an architecture. Pass them to `run()` and `sweep()` instead (`max_insts=...`, `sim__multithreaded=True`).

## Units and validation

Size and frequency fields carry their unit: `Cache.size_kb` is in KiB, `GpuArch.local_mem_per_cu` in bytes, `freq_ghz` in GHz. Each accepts a number in that unit or a string with any unit:

```python
from simpipe.arch import Cache, CpuArch
from simpipe.arch.units import KiB, MiB

Cache(name="l2", size_kb="1MiB")          # 1024
Cache(name="l2", size_kb=2 * MiB)         # 2048: the constants are in each field's unit
CpuArch(freq_ghz="3200MHz")               # 3.2
```

Every object checks its fields when it's made, and the message names the field at fault. Errors are `ArchError`, a subclass of `ValueError`:

```python
>>> OooCore(rob_size=0)
ArchError: OooCore.rob_size must be >= 1 (got 0)
>>> CpuArch(core=OooCore()).evolve(core__rob_size=0)
ArchError: core.rob_size must be >= 1 (got 0)
>>> Cache(name="l2", size_kb="a lot")
ArchError: Cache.size_kb must be a size: cannot read the size 'a lot' (examples: '64B', '32KiB', '1MiB', '2GiB')
```

`validate()` returns the architecture itself when the engine accepts it, and raises one `ArchError` listing every problem otherwise. `run()` validates for you.

## Building: from a preset or from scratch

**From a preset.** Most designs differ from a preset in a handful of fields. `CpuArch.from_preset(name, **fields)` starts from any CPU preset and `evolve()` changes the rest; a double underscore stands for each level of nesting, as in `sp.run` overrides:

```python
teaching = CpuArch.from_preset("inorder-scalar", name="teaching-5stage").evolve(
    mem__l1i__size_kb="8KiB", mem__l1d__size_kb="8KiB", mem__l2__size_kb="128KiB", mem__l3=None)
```

The `repr` lists only what differs from the preset the architecture started from, as the call that would build it, so printing an architecture reads like its description:

```text
CpuArch.preset('inorder-scalar', name='teaching-5stage', mem__l1i__size_kb=8, mem__l1d__size_kb=8, mem__l2__size_kb=128)
```

An architecture on the default preset (`ooo-medium`, or `edu-small` for a GPU) prints its fields that differ from the class defaults instead.

**From scratch.** Composing the objects directly is clearer when a design has its own structure, like the edge chip at the top of this page. Fields you leave out keep the class defaults (the `ooo-medium` values for CPU parts, `edu-small` for GPU parts), and `OooCore.preset(...)`, `InOrderCore.preset(...)` and `Dram.preset(...)` start a part from a preset.

`Dram.preset("lpddr5-6400", channels=2)` records the technology and the overrides. DRAM timings are counted in core clocks, so the architecture that owns it converts them with its own `freq_ghz` (or the GPU's `clock_ghz`), and again whenever `evolve()` changes the clock.

**Comparing designs.** `a.diff(b)` returns `{config path: (value in a, value in b)}`:

```python
>>> edge.diff(edge.evolve(cores=8, mem__l2__size_kb="1MiB"))
{'cores': (4, 8), 'mem.l2.size_kb': (512, 1024)}
```

## Running and sweeping

```python
st = edge.run("coremark", max_insts=2_000_000)                 # -> Stats, like sp.run
st = edge.run("par-matmul", args=["par-matmul", "4", "48"], sim__multithreaded=True)
sim = edge.simulator("coremark")                                 # -> sp.Simulator, for stepping
rows = edge.sweep("coremark", {"core.rob_size": [64, 128, 256],
                               "mem.l2.size_kb": ["256KiB", "1MiB"]}, max_insts=1_000_000)
print(sp.table(rows, ["core.rob_size", "mem.l2.size_kb", "ipc"]))
```

| Method | Does |
|---|---|
| `run(program, *, args=(), stdin=None, env=None, files=None, max_insts=None, python_components=False, **overrides)` | Run to completion and return `Stats`; `overrides` are dotted configuration paths with `__`, as for `sp.run` |
| `simulator(program, **kw)` | A `Simulator` on this architecture, for stepping and inspection |
| `sweep(program, params, metrics=None, jobs=None, **run_kw)` | The Cartesian product of `params` in parallel; parameter paths are **field paths** (`core.rob_size`, `cus`), and each row holds the parameters plus the metrics of `sp.sweep` |
| `to_config()`, `CpuArch.from_config(cfg)` | Convert to and from `Config` / `GpuConfig` (or a dictionary or a file path) |

Architectures work everywhere a configuration does: `sp.run(prog, arch)`, `sp.Simulator(prog, arch)`, `sp.sweep`, `sp.compare(prog, {"a": arch_a, "b": arch_b})`, `sp.sweep_cores(prog, config=arch)` and `gpu.Device(gpu_arch)`.

## Saving, loading and installing

An architecture saves to a small TOML or JSON file: the preset it starts from, the keys that differ, and an `[arch]` table with its name and description.

```python
edge.save("edge-quad.toml")
again = CpuArch.load("edge-quad.toml")
assert again == edge
print(edge.to_toml())
```

```toml title="edge-quad.toml (abridged)"
# simpipe architecture `edge-quad` (CPU)

preset = "ooo-medium"
name = "edge-quad"
cores = 4
freq_ghz = 2.0

[arch]
name = "edge-quad"
kind = "cpu"

[ooo]
fetch_width = 2
rename_width = 2
rob_size = 96
# ... the rest of the ooo-small core, and its functional units

[mem.l2]
hit_latency = 12
mshrs = 8

[mem.l3]
size_kb = 2048
hit_latency = 30

[mem.dram]
preset = "lpddr5-6400"
channels = 2

[mem.noc]
topology = "ring"
```

The file is an ordinary simpipe configuration: `simpipe run prog -c edge-quad.toml` reads it, `simpipe config -c edge-quad.toml` prints the complete tree (the same tree as `edge.to_config()`), and loaders ignore the `[arch]` table. The round trips are exact: `CpuArch.from_config(a.to_config()) == a` and `CpuArch.load(path) == a` after `a.save(path)`.

**Installing** copies the file into your user architectures folder, after which its name works like a preset name:

```python
edge.install()                    # -> Path of the installed file; overwrite=True to replace
```

```shell
simpipe arch install edge-quad.toml       # the same from the command line
simpipe arch list                         # the library and your architectures
simpipe arch show edge-quad               # metadata, Python modules it needs, the TOML
simpipe run coremark -c edge-quad         # a name instead of a path
simpipe arch path                         # the folder
```

| System | User architectures folder |
|---|---|
| macOS | `~/Library/Application Support/simpipe/architectures` |
| Linux | `~/.local/share/simpipe/architectures` (or `$XDG_DATA_HOME/simpipe/architectures`) |
| Windows | `%APPDATA%\simpipe\architectures` |

`$SIMPIPE_ARCH_PATH` adds more folders (separated like `PATH`), handy for a course or a lab that shares a directory of designs. `-c ARG` resolves an existing file path first, then a name; a misspelt name gets a suggestion.

In the **desktop app**, the machine picker in the toolbar lists *Presets*, *Library* and *Your architectures*, with a chip on entries that contain custom units or Python components. Its footer imports an architecture file, saves the current machine as an architecture, and opens the folder. See the [GUI tour](gui.html#machine-picker).

## The library {#library}

simpipe ships a small library of ready-made architectures next to the presets. Their names never collide with preset names.

| Name | Kind | What it is |
|---|---|---|
| `teaching-5stage` | CPU | `inorder-scalar` with small L1 caches and no L3: the classroom pipeline |
| `edge-dual` | CPU | two dual-issue in-order cores, a shared 512 KiB last-level cache (no L2), LPDDR5 |
| `smt4-barrel` | CPU | a 4-thread barrel-processor core |
| `mobile-octa` | CPU | eight `ooo-medium` cores on a ring, four L3 slices, two LPDDR5 channels |
| `server-16c-mesh` | CPU | sixteen `ooo-large` cores on a 4 x 4 mesh, sixteen L3 slices, four DDR5 channels with controllers on the edges |
| `mac-soc` | CPU | `inorder-dual` with a built-in MAC-array unit (`builtin:mac_array`) |
| `mac-soc-py` | CPU | the same with the Python `MacArray` component (needs [Python mode](python-mode.html)) |
| `edu-matrix-gpu` | GPU | `edu-small` with two matrix units per CU and two L2 slices |
| `wide-cu-gpu` | GPU | `research-medium` with four schedulers and 64-lane ALUs |
| `tile-mma-gpu` | GPU | `edu-small` with a built-in tile MMA unit (`builtin:tile_mma`) |
| `tile-mma-gpu-py` | GPU | the same with the Python `TileMma` component (needs Python mode) |

```python
from simpipe.arch import library, CpuArch

print(library.names(kind="cpu"))
print(library.describe("server-16c-mesh"))
server = CpuArch.from_library("server-16c-mesh")       # or library.load(name)
library.discover()                                      # every library and user entry, with load errors
```

## Figures

`arch.figure()` draws the architecture from its configuration: cores and their pipelines, functional-unit pools, custom units, caches, the interconnect and the DRAM channels, sized by how much compute and capacity each block has. It returns a `Figure`, which Jupyter displays inline, and `figure().save("edge.svg")` writes the SVG. [Architecture figures](architecture-figures.html) explains what is drawn and the CLI and app equivalents.

## Custom units {#custom-units}

`CustomUnit` adds a functional unit to every core, reached from programs by RISC-V custom instructions (`cx.<slot>.<func>`). The unit is either one of simpipe's built-in Rust implementations or a class you write in Python:

```python
from simpipe.arch import CpuArch, CustomUnit
from simpipe.hw.examples import MacArray

soc = CpuArch.from_preset("inorder-dual", name="mac-soc", custom_units=(
    CustomUnit.builtin("mac_array", slot=0, m=4, n=4, k=16),        # Rust, always available
))
soc_py = soc.evolve(custom_units=(CustomUnit.python(MacArray, slot=0, m=4, n=4, k=16),))
soc_py.run("examples/accel/matmul_cx.s", python_components=True)
```

| Field | Meaning |
|---|---|
| `name`, `slot` | the unit's name and its custom-0 slot, 0 to 3 |
| `impl` | `"builtin:mac_array"`, `"python:package.module:Class"`, or a component class |
| `params` | parameters for the implementation (a dictionary) |
| `path` | Python only: a folder put on `sys.path`, relative to the architecture file |
| `count`, `latency`, `pipelined`, `interval` | units per core and their static timing |
| `serialize` | the instruction serializes like a fence |
| `mem`, `mem_bytes_per_cycle` | `"cached"` (the default: the unit's memory accesses go through the core's L1D) or `"bandwidth"` |
| `energy_pj` | energy per call (0 = 50 pJ) |

Built-in units need nothing else. Python components need NumPy and an explicit opt-in; everything about them is in [Python hardware components](python-components.html). `GpuCustomUnit` is the GPU counterpart, reached by `xop` instructions.

## Three complete examples

### An in-order teaching core

A scalar in-order pipeline with small caches and no L3, ready to hand to a class:

```python
from simpipe.arch import CpuArch, BranchPredictor

teaching = CpuArch.from_preset(
    "inorder-scalar", name="teaching-5stage",
    description="Scalar in-order pipeline with small L1 caches and no L3",
).evolve(
    bpred=BranchPredictor(kind="bimodal", table_bits=10),
    mem__l1i__size_kb="8KiB", mem__l1d__size_kb="8KiB",
    mem__l2__size_kb="128KiB", mem__l3=None,
)
for program in ["dhrystone", "embench-crc32", "mem-chase"]:
    st = teaching.run(program, max_insts=1_000_000)
    print(f"{program:15} IPC {st.ipc:.3f}  L1D misses {st.level_miss_rate('l1d'):.1%}")
teaching.save("teaching-5stage.toml")     # hand it to students: simpipe run prog -c teaching-5stage.toml
```

### A 16-core server with a mesh

Sixteen out-of-order cores on a 4 x 4 mesh with four DDR5 channels, and a scaling study on it:

```python
from simpipe.arch import CpuArch, Dram, Noc

server = CpuArch.from_preset("ooo-large", name="server-16c", cores=16).evolve(
    mem__l3__size_kb="32MiB",
    mem__noc=Noc(topology="mesh", mesh_columns=4, l3_slices=16, mc_placement="edges"),
    mem__dram=Dram.preset("ddr5-4800", channels=4),
)
res = sp.sweep_cores("par-stream", cores=[1, 2, 4, 8, 16], config=server, args=["{n}", "65536"])
print(res)
print(res.amdahl())
st = server.run("par-stream", args=["par-stream", "16", "65536"], sim__multithreaded=True)
print(st.noc_summary())
server.figure().save("server-16c.svg")
```

### A GPU with wider compute units

A GPU with four SG schedulers per CU, matrix units and a sliced L2, and how its cycle count changes with the number of CUs:

```python
from simpipe import gpu
from simpipe.arch import GpuArch, Pipe, MatrixUnit, Cache

wide = GpuArch(
    name="wide-cu-gpu", cus=8, schedulers_per_cu=4,
    alu=Pipe(units=2, lanes=32, latency=4),
    matrix=MatrixUnit(units=2, macs_per_cycle=256, int8_macs_per_cycle=512, latency=8),
    l2=Cache(name="l2", size_kb="2MiB", assoc=16, line_bytes=32, hit_latency=110,
             mshrs=1024, ports=16, write_miss="validate"),  # totals over the slices
    l2_slices=4,
)
k = gpu.Kernel.from_file("examples/gpu/vector_add.simt")

def vadd(arch):
    dev = gpu.Device(arch)                # arrays belong to the device that made them
    a, b, c = dev.array([1.0] * 4096, "f32"), dev.array([2.0] * 4096, "f32"), dev.zeros(4096, "f32")
    return dev.launch(k, grid=16, block=256, args=[a, b, c, 4096])

print(vadd(wide))
for cus in (4, 8, 16):
    print(cus, vadd(wide.evolve(cus=cus)).cycles)
wide.install()                            # simpipe gpu kernel.simt -c wide-cu-gpu
```

## FAQ

**Can I still use dictionaries and `-s` overrides?** Yes. `simpipe.arch` is a layer over the same configuration tree. `Config`, `sp.run(prog, "ooo-medium", ooo__rob_size=256)` and `-s` keep working, and `CpuArch.from_config(...)` turns any of them into an architecture.

**What happens when a new simpipe version adds a key?** The new field appears in the class with the engine's default, and old architecture files keep loading: they hold only the keys they change. A test in simpipe checks that every engine key has a field.

**Why are the objects immutable?** So that a design can't change under you halfway through a notebook, and so that architectures can be dictionary keys and sweep points. Use `evolve()` for variations.

**My architecture uses a Python component. Can I share it?** Save it with the component's module in a file next to it (`impl="python:mypkg.mac:MacArray"`, `path="."`) and share both. Running it needs Python mode and, from the CLI or the app, the receiver's consent: see [Python mode](python-mode.html#trust). A component class defined in a notebook cell runs in that notebook but cannot be saved; move it to a `.py` file first.

**Why does `save()` write so few keys?** Saved files are partial on purpose: the preset plus your changes is what a reader wants to see, and it keeps the file valid when a preset gains new keys. `to_toml(partial=False)` writes the complete tree.

**How do I sweep a GPU design?** Loop over `evolve()` and launch the kernel on `gpu.Device(variant)` for each point, as notebook 03 does: a GPU experiment is a kernel launch with its own grid and buffers rather than a program run.

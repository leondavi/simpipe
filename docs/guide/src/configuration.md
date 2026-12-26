---
title: Configuration reference
wide: true
description: Every simpipe CPU and GPU parameter with its type, default, meaning and typical range, plus presets and how to override values with -s, TOML and JSON files.
lede: A simpipe machine is one tree of parameters. You start from a preset and change any field you like, from the command line, a file, Python or the GUI. This page explains how, and lists every parameter. The tables are generated from the output of `simpipe config`, so the defaults are exact.
---

## The configuration tree

Everything about the simulated machine lives in one tree: the core, the branch predictor, the caches and memory, how threads are placed, even the energy model. The top-level sections are:

```text
name, model, cores, freq_ghz        top level
ooo.*                               out-of-order core       (used when model = "ooo")
inorder.*                           in-order core           (used when model = "inorder")
bpred.*                             branch prediction       (both models)
mem.perfect, mem.l1i, mem.l1d,      memory system
mem.l2, mem.l3, mem.dram,
mem.phys_alloc
mem.coherence, mem.noc              coherence directory, interconnect, L3 slices and
                                    memory controllers
sim.*                               stop conditions, warm-up, instrumentation, sampling,
                                    multithreaded processes, thread placement, OS costs
custom.units                        custom functional units reached by custom instructions
gpu.preset, gpu.set                 a GPU driven by the program (heterogeneous mode)
energy.*                            energy and power model
vector.*                            RISC-V vector unit: VLEN and datapath width
```

Every parameter has a **dotted path**, such as `ooo.rob_size`, `mem.l1d.mshrs` or `sim.sampling.unit_insts`. Learn the path once and it works everywhere:

| Where | Syntax |
|---|---|
| Command line | `-s ooo.rob_size=256` |
| Python | `cfg["ooo.rob_size"] = 256` or `sp.run(prog, "ooo-medium", ooo__rob_size=256)` |
| TOML file | `[ooo]` then `rob_size = 256` |
| JSON file | `{"ooo": {"rob_size": 256}}` |
| GUI | the left configuration panel; search for `rob` |

To see the complete tree of a preset, with every value filled in, print it:

```shell
simpipe config ooo-medium --toml      # or without --toml for JSON
```

## Presets

A preset is a complete, consistent machine to start from. Pick the one closest to what you want to study and change only what matters for your question:

| Preset | Description |
|---|---|
| `inorder-scalar` | Scalar in-order pipeline, 4 execute stages, bimodal predictor (classic 5-stage RISC) |
| `inorder-dual` | Dual-issue in-order core with gshare (embedded application class) |
| `simpipe-mt` | Original simpipe: 4-thread fine-grained MT in-order barrel, EVENT policy, no prediction |
| `ooo-small` | 2-wide out-of-order, 64-entry ROB (efficiency core class) |
| `ooo-medium` | 4-wide out-of-order, 192-entry ROB, TAGE (mobile performance class); the default |
| `ooo-large` | 8-wide fetch, 6-wide rename, 512-entry ROB (modern big-core class) |
| `ideal` | Very wide OoO with perfect caches and predictor (limit studies) |

{{preset-table}}

:::note Unused sections
Every configuration contains both an `ooo` and an `inorder` section, but only the one selected by `model` is used. Changing `inorder.threads` on an `ooo` preset has no effect.
:::

## Overriding values

### On the command line

For one-off changes, `-s KEY=VALUE` is the quickest route. It can be repeated, and values are parsed as JSON, falling back to a plain string:

```shell
simpipe run prog -p ooo-medium -s ooo.rob_size=256 -s bpred.kind=gshare -s mem.l3=null
simpipe run prog -s mem.l1d.prefetcher='{"kind":"none"}'
```

A prefetcher's `kind` can be changed by its own path, `-s mem.l1d.prefetcher.kind=stream`. A kind change resets that prefetcher to the new kind's default parameters (setting the kind it already has keeps them). In one list of overrides (the `-s` flags of a run; the `-s` flags and `--param` values of a sweep point; the dict of Python's `Config.update` and the keyword overrides of `simpipe.run`), the overrides that set a prefetcher's `kind` or a whole prefetcher apply first, then the others in their order. So `-s mem.l1d.prefetcher.degree=8 --param mem.l1d.prefetcher.kind=next_line,stride` sweeps both kinds at degree 8, whichever comes first on the command line. A parameter the new kind does not have is an error that names the parameters it has, for example `the next_line prefetcher has no parameter table (its parameters: degree)`. The same holds in a file: a prefetcher table of another kind than the preset's replaces the preset's prefetcher, and the parameters it leaves out take the new kind's defaults. GPU configurations (`simpipe gpu -s`, a plan's `set`) follow the same rules.

Set a cache level to `null` to remove it; for example `-s mem.l3=null` gives a two-level hierarchy. A removed level cannot be indexed (`mem.l3.size_kb` then fails), so set the whole object to bring it back. TOML has no null: in a TOML file write `l3 = false` under `[mem]` (`simpipe config --toml` and Python's `cfg.save("x.toml")` write removed levels that way).

### In a file

Once a configuration grows past a few flags, or you want to keep it next to your results, put it in a file. A TOML or JSON file may name a `preset` and override any subset of fields; everything else comes from the preset. These files ship in [`examples/configs`](https://github.com/leondavi/simpipe/tree/master/examples/configs):

```toml title="examples/configs/big_core.toml"
# A wide out-of-order core with a large window and an aggressive memory
# system. Files may name a `preset` and override any subset of fields.
#   simpipe run prog.elf -c examples/configs/big_core.toml
preset = "ooo-large"
name = "big-core"

[ooo]
rob_size = 640
iq_size = 256
mem_dep = "store_sets"

[bpred]
kind = "tage"
tage_tables = 12
tage_max_history = 1000

[mem.l1d]
size_kb = 64
assoc = 16
prefetcher = { kind = "stride", degree = 4, table = 128 }

[mem.l2]
size_kb = 4096
```

```toml title="examples/configs/teaching_inorder.toml"
# A classic 5-stage-style scalar pipeline for teaching hazards:
# no forwarding, predict-not-taken, single-cycle perfect memory.
preset = "inorder-scalar"
name = "teaching-5stage"

[inorder]
execute_stages = 3
forwarding = false
branch_prediction = false
branch_resolve_stage = 2

[mem]
perfect = true
```

```json title="examples/configs/smt4_barrel.json"
{
  "preset": "simpipe-mt",
  "name": "barrel-4t-icount",
  "inorder": { "threads": 4, "thread_policy": "icount", "forwarding": true },
  "mem": { "perfect": false }
}
```

Use a file with `-c`, and combine it with `-s` for one-off changes:

```shell
simpipe run prog -c examples/configs/big_core.toml -s ooo.rob_size=512
```

Without a `preset` key, a file is merged over `ooo-medium`. The GUI's **Save configuration** writes the same format, and Python reads it with `Config.from_file`.

### Architecture files and names {#architecture-files}

A configuration file may carry an `[arch]` table with a name and a description. It is metadata only: every loader removes it before reading the configuration, so `simpipe config -c file` prints the tree without it.

```toml title="mac-soc.toml"
[arch]
name = "mac-soc"
description = "Dual-issue in-order core with a 4x4 int8 MAC array"
kind = "cpu"                   # or "gpu"; guessed from the keys when missing
author = "..."
version = "1"
tags = ["accelerator", "teaching"]

preset = "inorder-dual"

[[custom.units]]
name = "mac"
slot = 0
impl = "builtin:mac_array"
latency = 4
params = { m = 4, n = 4, k = 16 }
```

Files with a name become **architectures**: the ones in simpipe's library and the ones in your architectures folder (`simpipe arch path`) can be given to `-c` by name (`simpipe run prog -c mac-soc`), appear in the desktop app's machine picker, and load in Python with `CpuArch.from_library` or `CpuArch.load`. An existing file path always takes precedence over a name. [Custom architectures in Python](custom-architectures.html) builds and saves them from Python; `simpipe arch` lists, installs and draws them.

### Custom units {#custom-units}

`custom.units` adds custom functional units to every core. Programs reach them with the RISC-V custom-0 instructions `cx.<slot>.<func>` (or the `SIMPIPE_CX` system call). Each entry is a table:

| Key | Default | Meaning |
|---|---|---|
| `name` | | the unit's name: lowercase letters, digits and `_`, at most 16 characters, unique |
| `slot` | 0 | the custom-0 slot (`funct3`), 0 to 3, unique |
| `impl` | | `"builtin:mac_array"`, `"builtin:dot"`, or `"python:package.module:Class"` for a [Python component](python-components.html) |
| `params` | `{}` | parameters for the implementation, checked by it |
| `path` | `""` | Python only: a folder put on `sys.path`, relative to the file that sets it |
| `count` | 1 | units per core (1 to 64) |
| `latency` | 1 | cycles from issue to result (at least 1); a component may set it per call |
| `pipelined`, `interval` | `true`, 0 | as for functional-unit ops |
| `serialize` | `false` | the instruction serializes like a fence |
| `mem` | `"cached"` | `"cached"`: the unit's memory accesses go through the core's L1D, with the caches' latency and contention, but bypass the load and store queues (not ordered after older stores in flight; see [memory traffic](python-components.html)); `"bandwidth"`: only `mem_bytes_per_cycle` times them |
| `mem_bytes_per_cycle` | 0.0 | with `"cached"`, an extra cap on the unit's memory port (0 = none); with `"bandwidth"`, the only memory timing (0 = not timed) |
| `energy_pj` | 0.0 | energy per call; 0 means 50 pJ |

Each unit becomes a functional-unit pool named after it, with one op of class `custom0` to `custom3` (by slot), appended to the core's `fus`. Those classes can't appear in `ooo.fus` or `inorder.fus` themselves: their timing is set here. `sim.multithreaded` with custom units is refused in this version. The GPU has the same idea under `custom_units` (below), reached by `xop` instructions. `[[custom.units]]` entries reject unknown keys, and `simpipe config` always prints `[custom]`, with `units = []` when there are none.

### Validation

The engine checks every configuration before it runs and reports all problems at once, each with its dotted path, rather than quietly clamping a value you mistyped. Sizes and counts that the simulator allocates up front have upper limits far above any machine built today, so that a typo fails with a message instead of exhausting host memory. Unknown keys are rejected with the list of valid keys, values must have the right type, and these rules apply:

- **Machine:** `cores` is 1 to 256 and `freq_ghz` is greater than 0.
- **Out-of-order core:** every width (`fetch_width`, `rename_width`, `issue_width`, `commit_width`), queue (`iq_size`, `lq_size`, `sq_size`, `store_buffer`), `store_drain_width` and `max_taken_per_cycle` is at least 1; `fetch_buffer >= fetch_width`; `rob_size >= rename_width`; `fetch_block_bytes` is a power of two of at least 4; `int_phys_regs` and `fp_phys_regs` exceed 32 (the architectural registers must fit); `vec_phys_regs` is 0 (automatic: 32 x `ooo.threads` + 32) or at least 32 x `ooo.threads` + 2 (the architectural registers of every thread plus the two a micro-op can write); `rob_size`, `iq_size`, `lq_size`, `sq_size`, `store_buffer`, `fetch_buffer`, `int_phys_regs`, `fp_phys_regs` and `vec_phys_regs` are at most 65,536. `ooo.threads` is 1 to 8, and with several threads the integer and FP files must hold 32 registers per thread plus at least two to rename (the error gives the number needed).
- **In-order core:** `threads` is 1 to 256; `fetch_width`, `issue_width`, `execute_stages` and `store_buffer` are at least 1; `fetch_queue >= fetch_width`; `fetch_queue` and `store_buffer` are at most 65,536.
- **Functional units** (`ooo.fus`, `inorder.fus`): at least one pool, each with `count` from 1 to 1024, at least one op class, and latencies of at least 1.
- **Branch predictor:** `table_bits` 1 to 24, `history_bits` 1 to 63, `indirect_bits` 2 to 20, `tage_tables` 1 to 16, `tage_table_bits` 1 to 24, `tage_tag_bits` 4 to 16, `tage_tag_spread` 0 to 8, `btb_assoc` 1 to 64, `ras_entries` 1 to 65536, and `btb_entries >= btb_assoc`; `perceptron_tables` 1 to 32, `perceptron_table_bits` 4 to 16, `perceptron_history` 1 to 256 and between `perceptron_tables` and 16 times it; `loop_bits` 1 to 12, `sc_tables` 1 to 8, `sc_table_bits` 4 to 16; `ittage_tables` 1 to 16, `ittage_table_bits` 4 to 20, `ittage_tag_bits` 4 to 16, `ittage_max_history` 8 to 4096. `kind` and `indirect_kind` must name a registered predictor.
- **Caches** (every level present): `size_kb`, `assoc`, `mshrs` and `ports` at least 1; `line_bytes` a power of two from 4 to 4096; `size_kb` at most 1,048,576 (1 GiB) and at most 16,777,216 lines (`size_kb x 1024 / line_bytes`); `assoc` at most 65,536, `mshrs` and `ports` at most 1,048,576; the caches of all cores together (the L1s and L2 once per core, plus the L3) at most 67,108,864 lines, 4 GiB of 64-byte lines; at least one set (`size_kb x 1024 >= assoc x line_bytes`); a next-line prefetcher `degree` of 1 to 64, a stride prefetcher `degree` of 1 to 8 and `table` of at least 1, a stream prefetcher `degree` of 1 to 64, `distance` of `degree` to 1024 and `streams` of 1 to 1024, a best-offset prefetcher `degree` of 1 to 8; a `replacement` policy and prefetcher `kind` that are registered; `inclusion` = `non_inclusive` on the L1 caches.
- **DRAM:** `channels`, `banks`, `t_ccd` and `write_queue` at least 1; `channels` at most 64, `banks` at most 1024 and `write_queue` at most 65,536; `bytes_per_cycle >= 1`; `interleave_bytes` a power of two of at least 64; `row_bytes` a power of two no smaller than `interleave_bytes`; `t_refi` either 0 (no refresh) or longer than a refresh plus the longest row cycle, `t_rfc + t_rcd + max(t_ras, max(t_ccd, burst) + max(t_rtp, t_cwl + burst + t_wr)) + t_rp`, where `burst` is the transfer time of the longest cache line (`line_bytes / bytes_per_cycle`, rounded up), checked in DRAM cycles and again in core cycles after conversion (the controller fits every row cycle between two refreshes); `preset` a known name; `clock_ghz` 0 or in (0, 100]; `bank_groups` at least 1 and a divisor of `banks`; `t_ccd_l`, `t_rrd_l` and `t_wtr_l` either 0 or no smaller than `t_ccd`, `t_rrd` and `t_wtr`; and the bus must move at least 1/16 byte per core cycle (`bytes_per_cycle x clock_ghz / freq_ghz`). The GPU checks its `dram` the same way, against its `clock_ghz`.
- **Coherence and interconnect:** a `mem.noc.topology` other than `none` needs an L3, `hop_latency >= 1` and `link_bytes >= 1`; `l3_slices` and `mesh_columns` are at most 256; `mc_placement` other than `none` needs a topology. A bounded directory (`mem.coherence.directory_entries` above 0, at most 67,108,864) needs `directory_assoc` between 1 and `directory_entries`, with `directory_entries` a multiple of it.
- **Vector unit:** `vector.vlen` is a power of two from 128 to 1024, and `vector.datapath_bits` a power of two from 64 to `vlen`.
- **Sampling:** `sim.sampling.unit_insts >= 1`; `sim.max_samples` is 0 (no limit) or 2 to 1,048,576. An odd value merges like the even number below it, so the samples stay evenly spaced.
- **Multithreaded processes:** with `sim.multithreaded`, `sim.warmup_insts` and `sim.fast_forward_insts` must be 0 and `sim.roi_only` false; each `sim.os.*` cost is at most 1,000,000,000 cycles.
- **GPU** (the attached `gpu` and `simpipe gpu` configurations): at most 4096 CUs, 4096 schedulers and 65,536 SGs per CU; `l2_slices` 1 to 1024; `regs_per_sm` at most 1,048,576 and `shared_mem_per_sm` (local memory) at most 16,777,216 bytes; `l1` and `l2` follow the cache rules above, and the L1s of all CUs plus the L2 hold at most 67,108,864 lines; `dram` follows the DRAM rules.
- **Custom units:** unique names and slots, an `impl` of the form `builtin:<kind>` (a known kind) or `python:<module>:<class>`, `count` 1 to 64, `latency` at least 1, `mem` `cached` or `bandwidth`; no `custom*` op class in `ooo.fus` or `inorder.fus`; and no custom units together with `sim.multithreaded`. GPU `custom_units` follow the same naming rules.
- **Energy:** `energy.vdd` greater than 0, `energy.dynamic_scale` and `energy.static_scale` at least 0, every name in `energy.overrides` and in the `energy.table` file a parameter of the [energy table](energy.html#default-values) with a value of at least 0, and the table file readable.

## DRAM technologies and clocks

Memory is often the bottleneck you want to study, so simpipe lets you swap in a real DRAM technology with one key, and keeps memory latency honest when you change the core clock.

The DRAM timings count cycles of `mem.dram.clock_ghz`, not core cycles. The model converts each value `n` to `ceil(n x freq_ghz / clock_ghz)` core cycles, as a controller cannot issue a command before its constraint has elapsed. A DRAM access therefore keeps its time in nanoseconds when `freq_ghz` changes, and a frequency sweep shows the memory wall: at twice the clock a memory-bound program takes almost twice the cycles. The defaults count cycles of a 3 GHz reference clock, the clock of every CPU preset, so at 3 GHz they are the values of earlier versions unchanged. Set `mem.dram.clock_ghz = 0` to give the timings in core cycles that do not follow the clock (the behaviour before 0.1.4).

`mem.dram.preset` loads a DRAM technology. The presets follow the JEDEC speed bins and give their timings in clock cycles of the device (nCK), so `t_cas = 40` with `clock_ghz = 2.4` is the CL40 of DDR5-4800:

| Preset | Device | Clock | CL / tRCD / tRP (nCK) | Banks | Channels x peak |
|---|---|---|---|---|---|
| `ddr4-3200` | DDR4-3200AA, 64-bit channel of x8 8 Gb devices | 1.6 GHz | 22 / 22 / 22 | 4 groups x 4 | 1 x 25.6 GB/s |
| `ddr5-4800` | DDR5-4800B, one module of two 32-bit subchannels | 2.4 GHz | 40 / 39 / 39 | 8 groups x 4 | 2 x 19.2 GB/s |
| `ddr5-6400` | DDR5-6400B, one module of two 32-bit subchannels | 3.2 GHz | 52 / 52 / 52 | 8 groups x 4 | 2 x 25.6 GB/s |
| `lpddr5-6400` | LPDDR5-6400 bank-group mode, a 64-bit package of four 16-bit channels | 0.8 GHz (CK) | 17 / 15 / 15 | 4 groups x 4 | 4 x 12.8 GB/s |
| `hbm2e` | HBM2E 3.2 Gb/s, one stack of 16 pseudo-channels | 1.6 GHz | 23 / 23 / 23 | 4 groups x 4 | 16 x 25.6 GB/s |

A preset sets the device keys: `clock_ghz`, every `t_*` timing, `banks`, `bank_groups`, `row_bytes`, `bytes_per_cycle` and `channels`. It keeps the controller keys (`mapping`, `interleave_bytes`, `write_queue`, `scheduler`, `frfcfs_cap`, `page_policy`) and rescales `overhead` and `page_timeout` to its clock, so that they keep their time in nanoseconds. The rules, in order:

1. The configuration preset (`-p`, or `preset` in a file) gives every key.
2. Setting `mem.dram.preset` loads the DRAM technology into the device keys.
3. Keys set after it on the command line, or beside it in a file or table, override single values, in cycles of the preset's clock: `-s mem.dram.preset=ddr5-4800 -s mem.dram.t_cas=46` is DDR5-4800 with CL46. The `preset` key then stays as a label.
4. When the simulation is built, every timing is converted to core cycles with `freq_ghz` (the GPU uses its `clock_ghz`).

```shell
simpipe run prog -s mem.dram.preset=ddr5-6400
simpipe run prog -s mem.dram.preset=hbm2e -s mem.dram.channels=8
simpipe run prog -s freq_ghz=4.5                      # DRAM costs 1.5x the cycles of 3 GHz
simpipe gpu kernel.simt -s dram.preset=hbm2e -s clock_ghz=1.8
```

In Python, `cfg.set("mem.dram.preset", "ddr5-4800")` loads the preset the same way, and `simpipe.dram_presets()` lists them. In the GUI, choose the technology in the DRAM section of the configuration editor.

A row is precharged no earlier than `t_rtp` after its last read column and `t_wr` after the end of its last write's data, and write data follows its column after the write latency `t_cwl` (read data after `t_cas`); a conflict after a write therefore costs more than one after a read (60 cycles more with the DDR4-3200 defaults at 3 GHz). These three keys are new in 0.1.5 and every DRAM preset sets JEDEC values for them; with them, write-heavy runs take longer than in 0.1.4.

With `bank_groups > 1` the controller applies the same-group spacings: column commands to the same bank group are `t_ccd_l` apart, activates `t_rrd_l`, and a read waits `t_wtr_l` after write data of its own group; across groups `t_ccd`, `t_rrd` and `t_wtr` apply. Consecutive `interleave_bytes` chunks of a channel rotate through the bank groups, so a sequential stream alternates groups. With one bank group the controller is the one of earlier versions. Ranks are not modelled: a channel's banks behave as one rank.

Refresh is all-bank (REFab) per channel, staggered across the channels, with the preset's tREFI and tRFC. DDR5, LPDDR5 and HBM also define per-bank refresh, which a controller can use to hide most of it; the model does not, so a preset with many channels (`hbm2e` has 16) pays more for refresh than such a controller would: a stream that touches every channel meets a refresh in one of them every tREFI / channels. Set `t_refi = 0` to see that cost. The `timeout` page policy keeps its 160 ns: with many channels and bank groups a slow stream comes back to a row later, so it finds fewer rows still open than on single-channel DDR4.

The GPU's DRAM works the same way. Its presets count the DRAM timings in cycles of 1.4 GHz (`dram.clock_ghz = 1.4`), the GPU clock `clock_ghz` defaults to 1.4, and a GPU configuration written before 0.1.4 keeps that meaning.

## Parameter reference

Defaults in these tables are the values of the `ooo-medium` preset; the [preset table](#presets) above shows how other presets differ.

{{config-tables}}

## GPU configuration

The GPU has its own configuration tree and its own presets: `edu-tiny`, `edu-small` (the default), `research-medium` and `research-large`. Print one with `simpipe config edu-small --gpu`, override fields with `simpipe gpu ... -s KEY=VALUE`, or in Python with `gpu.Device("edu-small", scheduler="lrr", l1__size_kb=64)`. GPU cache and DRAM objects use the same fields as the CPU tables above.

{{gpu-config-tables}}

`custom_units` adds custom SG-wide units to every CU, reached by `xop.<name>` instructions ([GPU custom units](gpu-simt.html#custom-units)). Each entry has `name`, `impl` (`builtin:tile_mma`, `builtin:sg_dot` or `python:module:Class`), `params`, `path`, `units` (per CU, shared among the schedulers like the matrix units; default 1), `latency` (8), `interval` (1) and `energy_pj`. GPU files may carry the same `[arch]` table as CPU files.

The [GPU programming guide](gpu-simt.html#occupancy-and-its-limiter) explains how the occupancy limits interact: `max_warps_per_sm` caps the Sub-Groups (SGs) per Compute Unit (CU), `max_blocks_per_sm` the Work-Groups (WGs) per CU, and `regs_per_sm` and `shared_mem_per_sm` the registers and local memory per CU.

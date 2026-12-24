---
title: Configuration reference
wide: true
description: Every simpipe CPU and GPU parameter with its type, default, meaning and typical range, plus presets and how to override values with -s, TOML and JSON files.
lede: A simpipe machine is one tree of parameters. Start from a preset and change any field from the command line, a file, Python or the GUI. This page lists every parameter. The tables are generated from the output of `simpipe config`, so the defaults are exact.
---

## The configuration tree

```text
name, model, cores, freq_ghz        top level
ooo.*                               out-of-order core       (used when model = "ooo")
inorder.*                           in-order core           (used when model = "inorder")
bpred.*                             branch prediction       (both models)
mem.perfect, mem.l1i, mem.l1d,      memory system
mem.l2, mem.l3, mem.dram
sim.*                               stop conditions, warm-up, instrumentation, sampling
```

Every parameter has a **dotted path**, such as `ooo.rob_size`, `mem.l1d.mshrs` or `sim.sampling.unit_insts`. The same paths work everywhere:

| Where | Syntax |
|---|---|
| Command line | `-s ooo.rob_size=256` |
| Python | `cfg["ooo.rob_size"] = 256` or `sp.run(prog, "ooo-medium", ooo__rob_size=256)` |
| TOML file | `[ooo]` then `rob_size = 256` |
| JSON file | `{"ooo": {"rob_size": 256}}` |
| GUI | the left configuration panel; search for `rob` |

To see the complete tree of a preset, print it:

```shell
simpipe config ooo-medium --toml      # or without --toml for JSON
```

## Presets

| Preset | Description |
|---|---|
| `inorder-scalar` | Scalar in-order pipeline, 4 execute stages, bimodal predictor (classic 5-stage RISC) |
| `inorder-dual` | Dual-issue in-order core with gshare (Cortex-A55 / SiFive U74 class) |
| `simpipe-mt` | Original simpipe: 4-thread fine-grained MT in-order barrel, EVENT policy, no prediction |
| `ooo-small` | 2-wide out-of-order, 64-entry ROB (efficiency core class) |
| `ooo-medium` | 4-wide out-of-order, 192-entry ROB, TAGE (Cortex-A76 / SonicBOOM class); the default |
| `ooo-large` | 8-wide fetch, 6-wide rename, 512-entry ROB (modern big-core class) |
| `ideal` | Very wide OoO with perfect caches and predictor (limit studies) |

{{preset-table}}

:::note Unused sections
Every configuration contains both an `ooo` and an `inorder` section, but only the one selected by `model` is used. Changing `inorder.threads` on an `ooo` preset has no effect.
:::

## Overriding values

### On the command line

`-s KEY=VALUE` can be repeated. Values are parsed as JSON and fall back to a string:

```shell
simpipe run prog -p ooo-medium -s ooo.rob_size=256 -s bpred.kind=gshare -s mem.l3=null
simpipe run prog -s mem.l1d.prefetcher='{"kind":"none"}'
```

Set a cache level to `null` to remove it; for example `-s mem.l3=null` gives a two-level hierarchy. A removed level cannot be indexed (`mem.l3.size_kb` then fails), so set the whole object to bring it back. TOML has no null: in a TOML file write `l3 = false` under `[mem]` (`simpipe config --toml` and Python's `cfg.save("x.toml")` write removed levels that way).

### In a file

A TOML or JSON file may name a `preset` and override any subset of fields; everything else comes from the preset. These files ship in [`examples/configs`](https://github.com/leondavi/simpipe/tree/master/examples/configs):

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

### Validation

The engine checks every configuration before it runs and reports all problems at once, each with its dotted path. Unknown keys are rejected with the list of valid keys, values must have the right type, and these rules apply:

- **Machine:** `cores` is 1 to 256 and `freq_ghz` is greater than 0.
- **Out-of-order core:** every width (`fetch_width`, `rename_width`, `issue_width`, `commit_width`), queue (`iq_size`, `lq_size`, `sq_size`, `store_buffer`), `store_drain_width` and `max_taken_per_cycle` is at least 1; `fetch_buffer >= fetch_width`; `rob_size >= rename_width`; `fetch_block_bytes` is a power of two of at least 4; `int_phys_regs` and `fp_phys_regs` exceed 32 (the architectural registers must fit).
- **In-order core:** `threads` is 1 to 256; `fetch_width`, `issue_width`, `execute_stages` and `store_buffer` are at least 1; `fetch_queue >= fetch_width`.
- **Functional units** (`ooo.fus`, `inorder.fus`): at least one pool, each with `count >= 1`, at least one op class, and latencies of at least 1.
- **Branch predictor:** `table_bits` 1 to 24, `history_bits` 1 to 63, `indirect_bits` 2 to 20, `tage_tables` 1 to 16, `tage_table_bits` 1 to 24, `tage_tag_bits` 4 to 16, `btb_assoc` 1 to 64, `ras_entries` 1 to 65536, and `btb_entries >= btb_assoc`.
- **Caches** (every level present): `size_kb`, `assoc`, `mshrs` and `ports` at least 1; `line_bytes` a power of two of at least 4; at least one set (`size_kb x 1024 >= assoc x line_bytes`); a next-line prefetcher `degree` of at least 1, a stride prefetcher `degree` of 1 to 8 and `table` of at least 1.
- **DRAM:** `channels`, `banks`, `t_ccd` and `write_queue` at least 1; `bytes_per_cycle >= 1`; `interleave_bytes` a power of two of at least 64; `row_bytes` a power of two no smaller than `interleave_bytes`; `t_refi` either 0 (no refresh) or larger than `t_rfc + t_ras + t_rp + t_rcd`.
- **Sampling:** `sim.sampling.unit_insts >= 1`.

## Parameter reference

Defaults in these tables are the values of the `ooo-medium` preset. The [preset table](#presets) above shows how other presets differ.

{{config-tables}}

## GPU configuration

GPU presets are separate: `edu-tiny`, `edu-small` (the default), `research-medium` and `research-large`. Print one with `simpipe config edu-small --gpu`, override fields with `simpipe gpu ... -s KEY=VALUE`, or in Python with `gpu.Device("edu-small", scheduler="lrr", l1__size_kb=64)`. GPU cache and DRAM objects use the same fields as the CPU tables above.

{{gpu-config-tables}}

The [GPU programming guide](gpu-simt.html#occupancy-and-its-limiter) explains how the occupancy limits interact: `max_warps_per_sm` caps the Sub-Groups (SGs) per Compute Unit (CU), `max_blocks_per_sm` the Work-Groups (WGs) per CU, and `regs_per_sm` and `shared_mem_per_sm` the registers and local memory per CU.

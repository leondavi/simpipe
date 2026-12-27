---
title: Energy and power
description: simpipe's first-order energy and power model - how it turns activity counts into joules and watts, the default per-event energies and static powers, how to change them, and what the numbers can and cannot tell you.
lede: Every CPU run and GPU launch comes with an energy estimate: the energy it used, its average power, its energy per instruction and its energy-delay product, broken down by structure. Use it to see which structures dominate and to compare designs on an equal footing. This page shows you where to find the numbers, the model behind them, and how far to trust them.
---

## What you get

There's nothing to turn on. Every run includes the energy estimate in its statistics, and the text report ends with a one-line summary:

```output
energy 0.6313 mJ  avg power 1.300 W  0.177 nJ/inst  (first-order model; --energy for the breakdown)
```

When you want to know where the energy went, `simpipe run --energy` (or `simpipe gpu --energy`) prints the breakdown, largest component first:

```bash
simpipe run coremark --energy
```

```output
energy        : 631.315 uJ total (383.566 uJ dynamic, 247.750 uJ static) over 485.555 us
power         : 1.300 W average  0.177 nJ/inst  EDP 3.065e-7 J*s
  dram             106.369 uJ   16.8%  (dynamic 33.536 uJ, static 72.833 uJ)
  l3                89.828 uJ   14.2%  (dynamic 330.152 nJ, static 89.497 uJ)
  clock             87.400 uJ   13.8%  (dynamic 87.400 uJ, static 0.000 nJ)
  iq                78.613 uJ   12.5%  (dynamic 71.330 uJ, static 7.283 uJ)
  regfile           46.583 uJ    7.4%  (dynamic 35.658 uJ, static 10.925 uJ)
  rob               44.398 uJ    7.0%  (dynamic 35.658 uJ, static 8.740 uJ)
  rename            35.820 uJ    5.7%  (dynamic 28.537 uJ, static 7.283 uJ)
  decode            28.693 uJ    4.5%  (dynamic 21.410 uJ, static 7.283 uJ)
  ...
```

The same numbers are in the JSON statistics under `energy` (and in the Python statistics as `stats.energy`):

| Field | Meaning |
| --- | --- |
| `total_j`, `dynamic_j`, `static_j` | Energy in joules: switching activity, leakage, and their sum |
| `seconds` | Simulated time: cycles divided by the core clock (`freq_ghz`; for the GPU `clock_ghz`, over the launch and its end-of-kernel L2 write-back) |
| `avg_power_w` | `total_j / seconds` |
| `energy_per_inst_nj` | Energy per committed instruction (CPU) or per SG instruction (GPU), in nanojoules |
| `edp_js` | Energy-delay product, `total_j x seconds` |
| `components` | Per-structure `dynamic_j` and `static_j`: `fetch`, `decode`, `rename`, `rob`, `iq`, `lsq`, `regfile`, `commit`, `bpred`, `fu.<pool>`, `clock`, each cache by name, `dram`; on the GPU `cu.issue`, `cu.alu`, `cu.sfu`, `cu.ldst`, `cu.regfile`, `cu.local`, `cu.matrix` (with matrix units), `cu.clock`, `l1`, `l2`, `xbar` (with a crossbar), `dram`. With several cores, core structures carry a `.N` suffix, like the private caches. |

In Python, `stats.energy_breakdown()` returns the components, largest first, and `stats.energy_share("l1d")` returns the fraction of the total spent in one of them.

In the GUI, the Architecture tab has a **Power** colour mode next to **Utilization**. It colours every block by its share of the energy spent in the window, either live or over the whole run. The block with the most power is drawn hottest, and each block's hover card gives its average power in milliwatts and its share of the total.

### Energy per core

On a multicore machine you'll often want to know which core spent the energy, for example to see what an idle or blocked thread still costs. `simpipe run --cores-report` has an `energy` column with each core's share: its pipeline structures and its private caches (the components with its `.N` suffix). The DRAM and the shared caches belong to no core, so the column doesn't add up to the total. You get the same split in Python with `sim.cores(energy=True)` (each core's `energy_j`); see [the cores report](results.html#the-cores-report).

## The model

The energy of a run has two parts: the dynamic (switching) energy of every counted event, and the static (leakage) power of every structure over the simulated time:

```text
E = sum over events (count x energy per event) + sum over structures (static power x simulated time)
```

The counts come from the activity counters the simulator already keeps for its statistics and utilization views. Nothing is added to the cycle loop, so the estimate costs no simulation speed and never changes the timing.

| Component | Events counted | Energy parameter |
| --- | --- | --- |
| `fetch`, `decode` | micro-ops delivered by fetch (including wrong-path ones) | `fetch_pj`, `decode_pj` |
| `rename` | rename slots used (out-of-order; a macro-fused compare-and-branch pair takes one) | `rename_pj` |
| `rob` | ROB writes at rename and reads at commit (a macro-fused branch keeps its own entry) | `rob_pj` |
| `iq` | issue-queue inserts and issues (a macro-fused branch keeps its own entry; in-order: issues, the scoreboard) | `iq_pj` |
| `lsq` | loads twice (insert, store-queue search), stores once | `lsq_pj` |
| `regfile` | two reads and one write per issued micro-op | `regfile_read_pj`, `regfile_write_pj` |
| `commit` | committed micro-ops | `commit_pj` |
| `bpred` | one predictor and BTB lookup per cycle that fetches; an in-order core with `inorder.branch_prediction = false` has no predictor, and no `bpred` component (dynamic or static) | `bpred_pj` |
| `fu.<pool>` | committed operations by class, in the pool that executes the class; micro-ops that executed but did not commit (wrong-path ones with `ooo.wrong_path`, and correct-path ones squashed after they issued) as simple integer operations; squashed micro-ops that never issued cost nothing here | `op.<class>_pj` |
| `clock` | core cycles | `clock_pj` |
| each cache | lookups (demand, upper-level prefetch, victim) and line transfers (fills, prefetch fills, dirty evictions) | `<level>.access_pj`, `<level>.fill_pj` |
| `dram` | reads, writes, activates (row misses and conflicts) and refreshes (one per channel every `t_refi`) | `dram.read_pj`, `dram.write_pj`, `dram.activate_pj`, `dram.refresh_pj` |
| static | core leakage (spread over the core's structures), each cache instance, each DRAM channel | `core.static_mw`, `<level>.static_mw`, `dram.static_mw` |

On the GPU, the dynamic events are:

- SG instructions issued (`cu.issue_pj`);
- active-thread operations per pipeline (`cu.alu_pj`, `cu.sfu_pj`, `cu.ldst_pj`, `cu.ctrl_pj`);
- register-file operands per thread instruction (`cu.regfile_pj`);
- local-memory bank rounds (`cu.local_pj`, per round of bank accesses). An access takes one round, plus one per bank-conflict replay, and a vector access of `n` words per lane takes at least `n`; `local_bank_rounds` counts them;
- matrix-unit multiply-accumulates (`cu.matrix_fp16_pj` for f16 and bf16, `cu.matrix_int8_pj` for 8-bit inputs). The `tmac` instructions themselves are not also charged as ALU work;
- CU cycles (`cu.clock_pj`);
- the L1 and L2 caches, bytes through the crossbar to sliced L2s (`xbar.byte_pj`), and DRAM.

Static power is per CU (`cu.static_mw`, shared among its structures), per L1, per L2 slice and per DRAM channel. Matrix units take 5% of the CU's static power per unit, at most 30%, whether or not a kernel uses them. A sliced L2's access energy is that of one slice.

In a [CPU + GPU run](heterogeneous.html), the GPU's energy (`gpu.energy` in the results) sums its kernels without DRAM. That's because the shared DRAM's energy, GPU traffic included, is already in the CPU's report.

## Default values

The defaults are simpipe's own round-number estimates for a **generic 16 nm-class FinFET process at 0.8 V**. They were chosen to sit in the range reported for such processes in the open literature, and they are not taken from any vendor's or tool's tables. Most of them scale with the configuration:

- **Caches.** A lookup costs 18 pJ for 32 KiB, 8 ways and 64-byte lines, growing with the square root of the capacity (longer wires), with the associativity (`0.6 + 0.05 x ways`: ways read in parallel) and with the line size (`0.4 + 0.6 x line / 64`). A line transfer costs the same as a lookup. Leakage is 0.045 mW per KiB.
- **Core structures.** Each grows with the square root of its size and of its port count, relative to `ooo-medium`: for example `rob_pj = 5 x sqrt(rob_size / 192) x sqrt(rename_width / 4)` and `iq_pj = 10 x sqrt(iq_size / 96) x sqrt(issue_width / 6)`. For `ooo-medium`: fetch 4 pJ and decode 6 pJ per micro-op, rename 8 pJ, ROB 5 pJ and issue queue 10 pJ per access, load/store queue 8 pJ, register file 3 pJ per read and 4 pJ per write, commit 2 pJ, branch predictor about 7 pJ per lookup.
- **Clock and core leakage.** Proportional to an area estimate of the core (widths, window and queue sizes, physical registers): 60 pJ per cycle and 150 mW for `ooo-medium`.
- **Functional units**, per 64-bit operation, operand bypass included: integer ALU 1.5 pJ, multiply 6 pJ, divide 20 pJ, FP add 6 pJ, FP multiply 8 pJ, FMA 11 pJ, FP divide 25 pJ, square root 30 pJ, 128-bit SIMD 6 to 15 pJ, RISC-V vector operations 5 pJ (permutations) to 40 pJ (divides), address generation 1.5 pJ.
- **DRAM**: 62.5 pJ per byte read and 68.75 pJ per byte written (4.0 and 4.4 nJ for a 64-byte line), 1.8 nJ per activate, 0.5 uJ per channel refresh and 150 mW of background power per channel.

`simpipe config --energy-table` prints the complete table for a configuration, with every value after your replacements (`energy.table` and `energy.overrides`); use `simpipe config --gpu --energy-table` for a GPU. The `vdd`, `dynamic_scale` and `static_scale` factors are not folded into the listed values; they multiply the dynamic and static totals instead. Here is the table for `ooo-medium`:

```output
# energy parameters (generic 16 nm-class FinFET, 0.8 V)
fetch_pj                    4.000 pJ  fetch of one micro-op (fetch buffer, alignment; the L1I access is counted at l1i)
decode_pj                   6.000 pJ  decode of one fetched micro-op
rename_pj                   8.000 pJ  rename of one micro-op (map table, free list)
rob_pj                      5.000 pJ  ROB access (write at rename, read at commit)
iq_pj                      10.000 pJ  issue-queue or scoreboard access (insert, wake-up and select)
lsq_pj                      8.000 pJ  load/store queue or store buffer access (insert, search)
regfile_read_pj             3.000 pJ  register-file read (two per issued micro-op)
regfile_write_pj            4.000 pJ  register-file write (one per issued micro-op)
commit_pj                   2.000 pJ  retirement of one micro-op
bpred_pj                    7.410 pJ  branch predictor and BTB lookup (one per fetch cycle)
op.nop_pj                   0.300 pJ  functional unit, one nop operation
op.int_alu_pj               1.500 pJ  functional unit, one int_alu operation
op.int_mul_pj               6.000 pJ  functional unit, one int_mul operation
op.int_div_pj              20.000 pJ  functional unit, one int_div operation
op.fp_add_pj                6.000 pJ  functional unit, one fp_add operation
op.fp_mul_pj                8.000 pJ  functional unit, one fp_mul operation
op.fp_fma_pj               11.000 pJ  functional unit, one fp_fma operation
op.fp_div_pj               25.000 pJ  functional unit, one fp_div operation
op.fp_sqrt_pj              30.000 pJ  functional unit, one fp_sqrt operation
op.fp_cvt_pj                4.000 pJ  functional unit, one fp_cvt operation
op.fp_misc_pj               2.500 pJ  functional unit, one fp_misc operation
op.simd_alu_pj              6.000 pJ  functional unit, one simd_alu operation
op.simd_mul_pj             15.000 pJ  functional unit, one simd_mul operation
op.load_pj                  1.500 pJ  functional unit, one load operation
op.store_pj                 1.500 pJ  functional unit, one store operation
op.atomic_pj                3.000 pJ  functional unit, one atomic operation
op.branch_pj                1.500 pJ  functional unit, one branch operation
op.jump_pj                  1.500 pJ  functional unit, one jump operation
op.system_pj                1.500 pJ  functional unit, one system operation
op.fence_pj                 1.000 pJ  functional unit, one fence operation
op.vec_alu_pj               6.000 pJ  functional unit, one vec_alu operation
op.vec_mul_pj              15.000 pJ  functional unit, one vec_mul operation
op.vec_fp_pj               16.000 pJ  functional unit, one vec_fp operation
op.vec_div_pj              40.000 pJ  functional unit, one vec_div operation
op.vec_perm_pj              5.000 pJ  functional unit, one vec_perm operation
op.prefetch_pj              1.500 pJ  functional unit, one prefetch operation
clock_pj                   60.000 pJ  clock tree and pipeline latches, per core cycle
core.static_mw            150.000 mW  core leakage (shared among its structures), per core
l1i.access_pj              18.000 pJ  l1i tag and data lookup (demand, upper-level prefetch, victim)
l1i.fill_pj                18.000 pJ  l1i line written in (fill) or read out (dirty eviction)
l1i.static_mw               1.440 mW  l1i leakage, per instance
l1d.access_pj              18.000 pJ  l1d tag and data lookup (demand, upper-level prefetch, victim)
l1d.fill_pj                18.000 pJ  l1d line written in (fill) or read out (dirty eviction)
l1d.static_mw               1.440 mW  l1d leakage, per instance
l2.access_pj               72.000 pJ  l2 tag and data lookup (demand, upper-level prefetch, victim)
l2.fill_pj                 72.000 pJ  l2 line written in (fill) or read out (dirty eviction)
l2.static_mw               23.040 mW  l2 leakage, per instance
l3.access_pj              285.105 pJ  l3 tag and data lookup (demand, upper-level prefetch, victim)
l3.fill_pj                285.105 pJ  l3 line written in (fill) or read out (dirty eviction)
l3.static_mw              184.320 mW  l3 leakage, per instance
dram.read_pj             4000.000 pJ  DRAM read of one 64-byte request (62.5 pJ/byte)
dram.write_pj            4400.000 pJ  DRAM write of one 64-byte request (68.75 pJ/byte)
dram.activate_pj         1800.000 pJ  DRAM row activate and precharge
dram.refresh_pj        500000.000 pJ  refresh of one channel (all banks)
dram.static_mw            150.000 mW  DRAM background power per channel
```

## Changing the parameters

To replace a value, name it in `energy.overrides`. To replace many, put them in a file and point `energy.table` at it (TOML or JSON, a flat table of `name = value`). Where both set a value, `energy.overrides` wins over the file:

```toml
[energy]
vdd = 0.9
overrides = { "l2.access_pj" = 60.0, "core.static_mw" = 45.0 }
table = "my-process.toml"
```

```bash
simpipe run coremark -s 'energy.overrides={"dram.static_mw": 80}' --energy
```

`energy.vdd` scales every dynamic energy by `(vdd / 0.8)^2` and every static power by `vdd / 0.8`, and `energy.dynamic_scale` and `energy.static_scale` multiply them further. Unknown names and negative values are configuration errors, reported with the closest valid name.

## What the numbers mean, and what they do not

This is a **first-order model**: a simple, transparent estimate, not a calibrated one. It's good at showing, for example, that on CoreMark the DRAM's background power and the L3's leakage take about a quarter of the energy, even though the program barely touches either. Use it to compare configurations, programs and code changes on one simulator, and to see which structures dominate. Don't read its absolute values as the power of a real chip.

- The per-event energies are generic estimates, not calibrated against a circuit model, a process design kit or silicon. Expect absolute errors of a factor of two or more; ratios between similar configurations are much more reliable than absolute values.
- Every event of a kind costs the same: data-dependent switching, partial-line accesses, bank and way prediction, and clock gating beyond "idle structures leak but do not switch" are not modelled. The clock tree is charged every cycle.
- There is no wire, network-on-chip or I/O model beyond what is folded into the per-access energies of the caches and DRAM, and no temperature dependence of leakage.
- Wrong-path and squashed work is charged for fetch, decode, rename and the window, and the micro-ops among it that issued are charged as simple integer operations; their exact operation classes are not known. With `ooo.wrong_path`, the wrong path's loads, prefetches and instruction fetches are also counted in the caches' accesses.
- The DRAM energy is per request; it does not follow the detailed command timing (power-down modes, the read/write turnaround or the exact refresh schedule).
- The supply-voltage scaling is the classic first-order rule. It does not change the timing: a different voltage would normally come with a different clock, which you set separately with `freq_ghz`.

---
title: CLI reference
description: Every simpipe subcommand and option - run, sweep, exec, checkpoint, simpoint, trace, asm, disasm, gpu, opencl, presets and config - with examples.
lede: The `simpipe` command-line tool runs CPU simulations, parameter sweeps and GPU kernel launches. Every subcommand and option is listed here. `simpipe <command> --help` prints the same information in the terminal.
---

## Overview

```text
simpipe — fast, flexible CPU/GPU micro-architecture simulator

Usage: simpipe <COMMAND>

Commands:
  run          Simulate a program (ELF, x86-64 .o, RISC-V assembly, gem5 CSV trace or checkpoint) on a CPU model
  trace        Replay legacy simpipe gem5 traces (a CSV file or a directory of histtab_tid_*.csv)
  exec         Run a program purely functionally (no timing) and report speed
  sweep        Simulate several programs and/or configurations in parallel; writes CSV (and JSON with --json). Every program runs at every point of the cartesian product of the --param axes (with no --param, each program runs once: a batch run)
  checkpoint   Save a program's architectural state, run functionally to an instruction count or its region-of-interest marker, into a checkpoint that `simpipe run CHECKPOINT` continues under any configuration
  simpoint     Simulate the points of a `simpipe checkpoint --simpoints` directory and combine their CPI with the SimPoint weights. Each point is warmed up and simulated for one interval, as its plan says
  asm          Assemble RISC-V source and print a listing
  disasm       Disassemble instructions of a program starting at its entry (or --addr)
  gpu          Run a GPU kernel: SIMT assembly (.simt), OpenCL C (.cl) or SPIR-V (.spv), or a launch plan of copies, launches and events on streams (--plan)
  opencl       Compile an OpenCL C kernel (or translate SPIR-V) to SIMT assembly
  presets      List CPU and GPU presets
  config       Print a complete configuration (JSON by default): a preset, or the result of a --config file and --set overrides
  completions  Print a shell completion script to standard output
  manpage      Print the manual page (roff) to standard output
  help         Print this message or the help of the given subcommand(s)

Options:
  -h, --help     Print help
  -V, --version  Print version
```

`simpipe --version` prints the version, followed by the short source revision when simpipe was built from a git checkout other than a release tag: `simpipe 0.1.4` for the release, `simpipe 0.1.4 (414d517)` for a later revision, with `-dirty` for uncommitted changes.

Every option that names an output file (`--json`, `--kanata`, `--csv`, `opencl -o`) also accepts `-`, meaning standard output. The result then has standard output to itself: program output, `--quiet` summaries and GPU summaries move to standard error, so `simpipe run prog --json - | jq .ipc` works. At most one output can be `-`.

When simpipe itself fails (a bad option, a missing file, an invalid configuration, a simulation error) it prints `simpipe: <error>` on stderr and exits with code **2**. Otherwise `run` and `exec` exit with the simulated program's exit status, truncated to 0-255 as on Linux (a program calling `exit(-1)` makes simpipe exit with 255), and the other commands with 0. Output piped into a command that stops reading early (`| head`) is simply cut short, for every command.

## Configuration options

`run`, `trace` and `sweep` share these options for choosing and changing the machine:

| Option | Default | Meaning |
|---|---|---|
| `-p, --preset NAME` | `ooo-medium` (`simpipe-mt` for `trace`) | Start from a preset (see `simpipe presets`) |
| `-c, --config FILE` | | Load a TOML or JSON file that overrides any subset of fields. It applies over the `preset` it names, else over `--preset`, else over the default |
| `-s, --set KEY=VALUE` | | Override one value by dotted path. Repeatable |
| `--max-insts N` | 0 (no limit) | Stop after N committed instructions per thread |
| `--max-cycles N` | 0 (no limit) | Stop after N cycles |
| `--warmup N` | 0 | Functionally warm caches and predictors for N instructions before timing |
| `--fast-forward N` | 0 | Skip N instructions functionally, without warming |
| `--multithreaded` | off | Run the program as one multithreaded process whose threads share its memory and run on every core (`sim.multithreaded`); see [Multithreaded programs](multicore.html) |
| `--gpu-preset NAME` | | Attach a GPU that the program drives (see [CPU + GPU simulation](heterogeneous.html)); the same as `-s gpu.preset=NAME` |
| `--gpu-set KEY=VALUE` | | Override a parameter of the attached GPU, for example `--gpu-set l2_slices=4`. Repeatable |

`-s` values are parsed as JSON, falling back to a plain string, so all of these work:

```shell
-s ooo.rob_size=256                       # number
-s bpred.kind=gshare                      # string (no quotes needed)
-s inorder.forwarding=false               # boolean
-s mem.l3=null                            # remove a cache level
-s mem.l1d.prefetcher='{"kind":"stride","degree":4,"table":64}'   # object: quote it for the shell
-s ooo.fus.1.count=2                      # list element by index
```

A misspelled key is rejected with the list of valid keys at that level:

```output
simpipe: config error: unknown config key `rob` in `ooo.rob` (valid: commit_width, decode_redirect_penalty, fetch_block_bytes, fetch_buffer, fetch_width, fp_phys_regs, frontend_latency, fus, int_phys_regs, iq_size, issue_width, lq_size, macro_fusion, max_taken_per_cycle, mem_dep, mispredict_penalty, rename_width, rob_size, sq_size, store_buffer, store_drain_width, store_forward_latency, wrong_path)
```

Options are applied in order: preset or file first, then each `-s`, then the stop and warm-up options. The [configuration reference](configuration.html) lists every key.

## simpipe run

Simulate a program on a CPU model and print a report.

```text
simpipe run [OPTIONS] <PROGRAM> [-- <ARGS>...]
simpipe run [OPTIONS] --restore <CHECKPOINT>
```

`PROGRAM` may also be a checkpoint file written by [`simpipe checkpoint`](#simpipe-checkpoint): the run then continues the saved program (`--restore FILE` says the same explicitly).

| Option | Meaning |
|---|---|
| *configuration options* | `-p`, `-c`, `-s`, `--max-insts`, `--max-cycles`, `--warmup`, `--fast-forward` (above) |
| `--json FILE` | Write the full statistics as JSON, with a [`meta` block](results.html#reproducing-a-result) describing the run. With `--sample`, the sampled estimate instead, its detailed statistics under `detailed`. `-` writes to standard output (not with `--echo`) |
| `--kanata FILE` | Record the last micro-ops and write a Kanata pipeline log (open it with Konata); `-` for standard output |
| `--pipeview N` | Window size for `--kanata`, in micro-ops (default 20000) |
| `--profile N` | Print the N hottest PCs: commit count, cycles spent stalling retirement and their main cause, cache misses, mispredictions and load latency (see [per-instruction profile](results.html#per-instruction-profile)) |
| `--profile-sort COLUMN` | Order of the `--profile` table: `cycles` (commits + stall cycles, the default), `count`, `stall`, `misses` (L1D), `l2_misses`, `l3_misses`, `mispredicts`, `load_latency` (total) or `bad_spec` |
| `--restore FILE` | Continue a program from a checkpoint (instead of `PROGRAM`). The program keeps its saved arguments, environment, standard input and files, so `--stdin`, `--env`, `--file` and `--mount` cannot be given; `--echo` streams only the output produced after the restore, and the printed output includes everything the program wrote |
| `--echo` | Stream the program's output while simulating |
| `-q, --quiet` | Print one summary line instead of the report (program output is hidden unless `--echo` is given) |
| `--energy` | Print the energy and power estimate with its per-structure breakdown (see [Energy and power](energy.html)) |
| `--sample UNIT:INTERVAL` | SMARTS statistical sampling, for example `10000:1000000` (not with `--kanata` or `--profile`) |
| `--stdin FILE` | Bytes the program reads from standard input (default: none, reads return end of file) |
| `--env KEY=VALUE` | Add or replace a guest environment entry. Repeatable. The default environment is `PATH=/usr/bin:/bin HOME=/ LANG=C` on every host |
| `--file GUEST=HOST` | Let the program open the host file `HOST` at the path `GUEST`. Repeatable. The contents are read once, before the run; the program may change them in memory, never on the host (see [guest files](running-programs.html#guest-files)) |
| `--mount GUEST=HOST` | Let the program open every file under the host directory `HOST`, recursively, under the guest directory `GUEST`. Repeatable |
| `--out-dir DIR` | After the run, write the files the program created or changed under `DIR`, at their guest paths (thread 0 of core 0, or the multithreaded process; see [writing files](running-programs.html#writing-files)) |
| `-- ARGS...` | Arguments passed to the program |

The program sees its file name, without directories, as `argv[0]`, so results do not depend on where the program lives or which directory simpipe runs from.

```shell
simpipe run examples/bin/riscv/coremark                          # ooo-medium, full report
simpipe run prog -p inorder-dual -s bpred.kind=tage -q           # one line
simpipe run prog -c examples/configs/big_core.toml --json stats.json
simpipe run prog --warmup 1000000 --max-insts 10000000
simpipe run examples/riscv/build/kernels -- crc 2                # program arguments
```

The programs in `examples/riscv/build/` are the bundled C examples; build them first with `examples/riscv/build.sh` (it uses `zig cc`, see [compiling C with zig](running-programs.html#compiling-c-with-zig)).

### Profiling hot spots

```shell
simpipe run examples/riscv/dep_chain.s --profile 4 -q
```

```output
ooo-medium: cycles=22198 insts=40005 ipc=1.8022 kips=12377
--- hottest PCs by cycles (stall = head-of-window stall cycles, top cause in brackets)
          pc      count      stall L1D-miss  L2-miss  L3-miss  mispred  ld-lat  function                     instruction
     0x10004       2000          1        0        0        0        0       -  chain+0x0                    addi a0, a0, 1  [core 100%]
     0x10008       2000          0        0        0        0        0       -  chain+0x4                    addi a0, a0, 1
     0x1000c       2000          0        0        0        0        0       -  chain+0x8                    addi a0, a0, 1
     0x10010       2000          0        0        0        0        0       -  chain+0xc                    addi a0, a0, 1
```

Each line shows the PC, how often it committed, the cycles it spent at the head of the ROB blocking retirement, how many of its loads and stores missed in the L1D, L2 and L3, how often it was a mispredicted branch, the mean latency of its loads, the nearest symbol and the disassembly, and in brackets the main reason for its stall cycles. Stripped binaries (such as the bundled benchmarks) show no symbol names.

`--profile-sort` picks the column to rank by. The loads that miss the most:

```shell
simpipe run examples/riscv/pointer_chase.s --profile 3 --profile-sort misses -q
```

```output
ooo-medium: cycles=2380217 insts=100972 ipc=0.0424 kips=2946
--- hottest PCs by misses (stall = head-of-window stall cycles, top cause in brackets)
          pc      count      stall L1D-miss  L2-miss  L3-miss  mispred  ld-lat  function                     instruction
     0x10038      20000    2146741    19973    11998    11998        0   108.4  walk+0x0                     ld a0, 0(a0)  [DRAM 93%]
     0x10018       8192     197330     8192        9        9        0       -  build+0x4                    sd t2, 0(t0)  [store buffer 100%]
     0x10028          1        284        1        1        1        0       -  build+0x14                   sd s0, 0(t0)  [store buffer 100%]
```

The [per-instruction profile](results.html#per-instruction-profile) section explains every column.

### Pipeline logs for Konata

```shell
simpipe run examples/riscv/dep_chain.s --kanata dep.kanata --pipeview 2000 -q
```

```output
ooo-medium: cycles=22198 insts=40005 ipc=1.8022 kips=10705
pipeline log written to dep.kanata (open with Konata)
```

Open the file in [Konata](https://github.com/shioyadan/Konata), an open-source pipeline viewer. The GUI's Pipeline tab shows the same information live.

### Statistical sampling

`--sample UNIT:INTERVAL` measures `UNIT` instructions in detail out of every `INTERVAL`, warming caches and predictors functionally in between, and reports CPI with a 95% confidence interval. Each unit is preceded by a detailed, unmeasured warm-up that refills the pipeline and the speculative state that functional warming does not cover, set with `-s sim.sampling.detail_warmup_insts=N` (default 5000).

:::note Detailed warm-up and bias
The confidence interval covers the variation between units, not systematic bias. Without detailed warm-up, every unit starts with an empty pipeline and the estimate is biased low: on CoreMark and five Embench programs, IPC came out 1-2% low on the in-order presets and 5% low on `ooo-medium` with `detail_warmup_insts=0`, while the reported interval looked tight. With the default 5000 the mean error is about 0.5%. simpipe prints a warning when the detailed warm-up is below 2000 instructions.
:::

```shell
simpipe run examples/riscv/build/kernels --sample 10000:200000
```

```output title="report (stderr)"
sampled simulation: 177 units of 10000 insts (after 5000 detailed warm-up insts) every 200000 insts
  estimated IPC 1.2871 (CPI 0.7770 ± 0.1212 at 95%, ±15.59%)
  estimated cycles 27406072 for 35273087 instructions (1758633 measured), host 1.29s
```

On the bundled kernel suite (35 million instructions), sampling estimates an IPC of 1.2871 against 1.2896 for the full detailed run, in about a third of the host time; the gain grows with program length. The [Python guide](python.html#statistical-sampling) shows how to read every field.

## simpipe sweep

Run one or more programs at every combination of parameter values (the cartesian product of the `--param` axes) in parallel and write one CSV row per run. Without `--param`, each program runs once with the base configuration: a batch run.

```text
simpipe sweep [OPTIONS] <PROGRAMS>... [-- <ARGS>...]
```

| Option | Meaning |
|---|---|
| *configuration options* | The base configuration for every point |
| `--param KEY=V1,V2,...` | Optional. A parameter and its values. Repeat for more dimensions. Commas inside a JSON value (`{...}`, `[...]`, `"..."`) do not separate values |
| `--csv FILE` | Write the CSV to a file (standard output if omitted or `-`, unless `--json -` takes it) |
| `--json FILE` | Also write the results as JSON (`-`: standard output): a list with one entry per run holding `program`, `params` (the parameter values, as JSON where they parse) and the full `stats`, or `error` |
| `-j, --jobs N` | Parallel jobs (default: number of CPUs). Results do not depend on it |
| `--stdin`, `--env`, `--file`, `--mount` | Program inputs, as for `run`, given to every run |
| `--out-dir DIR` | Write the files each run created or changed under `DIR/<row>`, where `<row>` numbers the CSV rows from 0 |
| `-- ARGS...` | Program arguments, given to every program at every point |

```shell
simpipe sweep examples/riscv/mlp.s --param ooo.rob_size=64,256 --param mem.l1d.mshrs=1,4,16 --csv mlp.csv
```

```output title="mlp.csv"
ooo.rob_size,mem.l1d.mshrs,cycles,insts,ipc,branch_mpki,l1d_miss_rate,l2_miss_rate,kips,error
64,1,3856857,180026,0.04668,0.050,0.99940,0.99465,5372,
64,4,1084079,180026,0.16606,0.050,0.99940,0.99465,5447,
64,16,713998,180026,0.25214,0.050,0.99940,0.99465,5431,
256,1,3856857,180026,0.04668,0.083,0.99940,0.99465,4192,
256,4,1084079,180026,0.16606,0.083,0.99940,0.99465,3827,
256,16,492745,180026,0.36535,0.083,0.99940,0.99465,4932,
```

The columns are the swept parameters followed by cycles, instructions, IPC, branch MPKI, L1D and L2 miss rates, host speed in KIPS and an error message (empty when the run succeeded). Instructions and miss rates are computed over all cores. With a single L1D MSHR every miss is serialized; 16 MSHRs let the core overlap misses and run 5.4 times faster with a 64-entry ROB and 7.8 times faster with a 256-entry ROB.

With more than one program, every program runs at every point and the CSV starts with a `program` column (the path as given):

```shell
simpipe sweep examples/riscv/dep_chain.s examples/riscv/branchy.s --param bpred.kind=gshare,tage
```

```output
program,bpred.kind,cycles,insts,ipc,branch_mpki,l1d_miss_rate,l2_miss_rate,kips,error
examples/riscv/dep_chain.s,gshare,22371,40005,1.78825,0.825,0.00000,1.00000,11145,
examples/riscv/dep_chain.s,tage,22198,40005,1.80219,0.250,0.00000,1.00000,10735,
examples/riscv/branchy.s,gshare,84394,90510,1.07247,30.649,0.00000,1.00000,11802,
examples/riscv/branchy.s,tage,81656,90510,1.10843,27.610,0.00000,1.00000,10685,
```

With `--json`, every run keeps its complete statistics (the same document `run --json` writes), ready for pandas or the [A/B comparison in the GUI](gui.html):

```shell
simpipe sweep examples/riscv/mlp.s --param ooo.rob_size=64,256 --json - | jq '.[] | [.params."ooo.rob_size", .stats.ipc]'
```

A value can be a whole JSON object, such as a prefetcher, so whole sub-configurations can be swept. Quote the argument for the shell:

```shell
simpipe sweep prog --param 'mem.l1d.prefetcher={"kind":"none"},{"kind":"stride","degree":4,"table":64}' -- 1000
```

## simpipe exec

Run a program functionally, with no timing model, and report the host speed. Useful to check that a binary runs at all, and to measure its instruction count.

```text
simpipe exec [--max-insts N] [--multithreaded] [--bbv FILE --bbv-interval N] [--stdin FILE] [--env KEY=VALUE] [--file GUEST=HOST] [--mount GUEST=HOST] [--out-dir DIR] <PROGRAM> [-- <ARGS>...]
```

`--multithreaded` runs a pthreads program: its threads take turns on one functional context, switching every 10,000 instructions or when one blocks.

```shell
simpipe exec examples/bin/riscv/coremark > /dev/null
```

```output
[simpipe exec] 3564196 instructions in 0.025s (144.9 MIPS), exit code 0
```

`--bbv FILE --bbv-interval N` also writes the program's basic-block vectors for [SimPoint](running-programs.html#checkpoints-and-simpoint): one line per N instructions, in the `.bb` text format the SimPoint tool reads. Each line starts with `T` and lists `:block:instructions` pairs, for example `T:1:4032 :2:1500 :7:4468`. Blocks are numbered from 1 in the order they first run, so the file is the same on every host.

## simpipe checkpoint

Run a program functionally and save its architectural state at one or more instruction counts, or at its region-of-interest marker (`simpipe_roi(1)`, RISC-V). [`simpipe run`](#simpipe-run) continues from the file under any configuration.

```text
simpipe checkpoint [OPTIONS] --at <N|roi>... -o <PATH> <PROGRAM> [-- <ARGS>...]
simpipe checkpoint [OPTIONS] --simpoints FILE --weights FILE --interval N [--warmup N] -o <DIR> <PROGRAM> [-- <ARGS>...]
```

| Option | Meaning |
|---|---|
| `--at N\|roi` | Where to save: after N instructions, or right after the first region-of-interest begin marker. Repeatable or comma-separated (`--at 1000000,5000000`) |
| `-o, --output PATH` | Output file (not `-`: checkpoints are binary). With several positions it must contain `{at}`, replaced by each position (`-o ckpt-{at}.ckpt`). With `--simpoints`, a directory |
| `--simpoints FILE` | SimPoint's simulation points (`<interval> <cluster>` lines): save one checkpoint per point in the output directory, named `simpoint-<cluster>.ckpt`, plus the plan `simpoints.json` for `simpipe simpoint` |
| `--weights FILE` | SimPoint's weights (`<weight> <cluster>` lines) |
| `--interval N` | Instructions per interval: the `--bbv-interval` of the vectors |
| `--warmup N` | Take each checkpoint N instructions before its interval, so that `simpipe simpoint` warms caches and predictors for N instructions first (default 0) |
| `--vlen BITS` | RISC-V vector length (default 128). A checkpoint keeps the vector registers, so it must be restored with the same `vector.vlen`; another one is refused with a message naming both |
| `--line-bytes BYTES` | RISC-V cache-block size of the Zicbo instructions (default 64), which a program may have read. Restore with the same `mem.l1d.line_bytes`; another one is refused |
| `--out-dir` | Not accepted: the files a program wrote stay in the checkpoint; give `--out-dir` to the run that restores it |
| `--stdin`, `--env`, `--file`, `--mount` | The program's inputs, as for `simpipe run`; they are saved in the checkpoint |
| `-- ARGS...` | Arguments passed to the program |

```shell
simpipe checkpoint examples/bin/riscv/coremark --at 2000000 -o coremark-2M.ckpt
simpipe checkpoint prog --at roi -o prog-roi.ckpt
```

```output
checkpoint at instruction 2000000 written to coremark-2M.ckpt
```

A checkpoint holds the registers, every memory page the program touched and the operating-system state the program can observe. Caches and predictors are not saved. The file starts with the magic `SIMPCKPT`, a format version and a JSON header (simpipe version, ISA, instruction count, the program's name and SHA-256, its arguments) and ends with a SHA-256 of the whole file, so a damaged file is rejected.

## simpipe simpoint

Simulate every point of a directory written by `simpipe checkpoint --simpoints` and combine their CPI with the SimPoint weights: CPI = sum(weight x CPI) / sum(weight), IPC = 1 / CPI. Each point is restored, warmed up functionally for its warm-up instructions, and simulated in detail for one interval.

```text
simpipe simpoint [OPTIONS] <DIR>
```

| Option | Meaning |
|---|---|
| *configuration options* | `-p`, `-c`, `-s` choose the machine. `--warmup` and `--max-insts` are set by the plan |
| `--json FILE` | Write the per-point results and the weighted CPI and IPC as JSON (`-` for standard output; the table then goes to standard error) |
| `-j, --jobs N` | Parallel jobs (default: number of CPUs). Results do not depend on it |

```shell
simpipe simpoint points -p ooo-large --json ooo-large.json
```

## simpipe trace

Replay legacy simpipe v1 gem5 traces: one CSV file, or a directory of `histtab_tid_*.csv` files (one per hardware thread). The default preset is `simpipe-mt` (a `-c` file without a `preset` of its own also applies over it).

```text
simpipe trace [OPTIONS] <PATH>
```

Takes the configuration options and `--json FILE` (`-` for standard output).

```shell
simpipe trace data/histtab_tid_0_ctr_0.csv -s inorder.forwarding=true
```

## simpipe asm

Assemble a RISC-V source file with the built-in assembler and print a listing with addresses, encodings and disassembly.

```shell
simpipe asm examples/riscv/hello.s
```

## simpipe disasm

Disassemble a program from its entry point, or from `--addr`, which accepts a hex address (`0x10030`), a symbol name or a decimal address.

```text
simpipe disasm [--addr ADDR] [-n N] <PROGRAM>
```

| Option | Default | Meaning |
|---|---|---|
| `--addr ADDR` | entry point | Start address or symbol |
| `-n, --n N` | 40 | Number of instructions |

```shell
simpipe disasm examples/riscv/dep_chain.s --addr indep -n 4
```

```output
indep:
  0x00010030:  addi a1, a1, 1
  0x00010034:  addi a2, a2, 1
  0x00010038:  addi a3, a3, 1
  0x0001003c:  addi a4, a4, 1
```

## simpipe gpu

Launch one kernel on the GPU model and print its statistics. The kernel can be SIMT assembly (`.simt`), OpenCL C (`.cl`) or SPIR-V (`.spv`). A launch is a grid of **Work-Groups (WGs)**; each WG runs on one **Compute Unit (CU)**, in **Sub-Groups (SGs)** of `warp_size` threads.

```text
simpipe gpu [OPTIONS] <KERNEL>
simpipe gpu [OPTIONS] --plan <FILE>
```

| Option | Default | Meaning |
|---|---|---|
| `--kernel NAME` | the first kernel | Which kernel to run when the file defines several |
| `-p, --preset NAME` | `edu-small` | GPU preset |
| `-c, --config FILE` | | A TOML or JSON file overriding any subset of GPU parameters. It applies over the `preset` it names, else over `--preset`. Unknown keys are errors |
| `-s, --set KEY=VALUE` | | Override a GPU parameter, for example `-s scheduler=lrr` or `-s l1.size_kb=64` |
| `--grid X[,Y[,Z]]` | `1` | Grid size in WGs; `4,4` and `4x4` both work |
| `--block X[,Y[,Z]]`, `--wg` | `32` | WG size in threads |
| `--buffer TYPE:COUNT:INIT` | | Allocate a buffer and pass its address. `TYPE` is `f32`, `u32` or `i32`; `INIT` is `zero`, `ones`, `iota`, `rand` or a number. Repeatable |
| `--scalar VALUE` | | A scalar parameter: a `u32`, or an `f32` if it contains a decimal point. Repeatable |
| `--show N` | 8 | Print the first N elements of each buffer after the launch |
| `--listing` | | Print the kernel listing with reconvergence points first |
| `--json FILE` | | Write the launch statistics as JSON (with `--model all`, a list with one entry per execution model); `-` writes to standard output and moves the summary to standard error |
| `-t, --threads N` | 0 | Host threads simulating the CUs: 0 chooses automatically, 1 is sequential. Results do not depend on it |
| `-m, --model MODEL` | the preset's (`simt`) | Execution model: `simt`, `its` or `mimd`. `all` runs the kernel under each model and prints a side-by-side comparison table |
| `--copy-timing` | | Also time the host-device copies: upload every buffer over the host link, launch, download every buffer, on one stream |
| `--plan FILE` | | Run a launch plan instead of one kernel: buffers, kernels and upload, launch, download, record and wait commands on streams (see [streams and launch plans](gpu-simt.html#streams-timed-copies-and-launch-plans)). The plan's `preset` applies unless `-p` is given |
| `--energy` | | Print the launch's energy and power estimate with its breakdown. Not with `--model all` |
| `--profile [N]` | 20 | Print the kernel profile: operations by precision, bytes per memory level, the roofline, and the N instructions that took the most issue slots (0 = all). Not with `--model all` |

:::warning Parameter order
Kernel parameters are numbered in this order: **all buffers first** (in the order given), **then all scalars**. Write kernels whose parameter list matches, or use the [Python API](python.html#gpu-device-kernel-and-buffer) to pass arguments in any order.
:::

```shell
simpipe gpu examples/gpu/vector_add.simt --grid 4 --block 256 \
    --buffer f32:1024:iota --buffer f32:1024:ones --buffer f32:1024:zero --scalar 1024
```

```output
kernel vector_add  grid [4, 1, 1] WG [256, 1, 1]
cycles 998  SG-insts 608  IPC 0.609  SIMD eff 100.0%
occupancy achieved 22.4% / theoretical 100.0% (limited by SGs, 4 WGs/CU)
global ld/st 64/32  transactions 256/128  coalescing 100.0%  local bank conflicts 0
L1 hit 0.0%  L2 hit 0.0%  DRAM reads 256 writes 0
issue slots: issued 7.6% scoreboard 2.6% memory 60.1% pipeline 3.9% mem_throttle 0.0% barrier 0.0% idle 20.9% drained 4.8%

buffer 0 (f32[1024]): [0, 1, 2, 3, 4, 5, 6, 7, ...]
buffer 1 (f32[1024]): [1, 1, 1, 1, 1, 1, 1, 1, ...]
buffer 2 (f32[1024]): [1, 2, 3, 4, 5, 6, 7, 8, ...]
```

Errors inside a kernel stop the launch with the kernel line, WG and thread, for example an out-of-bounds store when the third buffer above has only 512 elements:

```output
simpipe: kernel `vector_add` line 36 (pc 17): out-of-bounds global access at 0x10002a00 [WG (2,0,0) thread 0]
```

The [GPU programming guide](gpu-simt.html) explains every number in the summary.

## simpipe opencl

Compile an OpenCL C kernel (or translate a SPIR-V binary) to SIMT assembly, so you can read or edit what the GPU will execute. See [OpenCL kernels](opencl.html) for setup.

```text
simpipe opencl [OPTIONS] <FILE>
```

| Option | Meaning |
|---|---|
| `--kernel NAME` | Kernel to translate (default: the first) |
| `-o, --output FILE` | Write the SIMT assembly to a file instead of standard output (`-`) |
| `--listing` | Print the assembled listing with reconvergence points instead |

```shell
simpipe opencl examples/gpu/opencl/vector_add.cl -o vector_add.simt
```

## simpipe presets

List the CPU and GPU presets.

```output
CPU presets:
  inorder-scalar   Scalar in-order pipeline, 4 execute stages, bimodal predictor (classic 5-stage RISC)
  inorder-dual     Dual-issue in-order core with gshare (embedded application class)
  simpipe-mt       Original simpipe: 4-thread fine-grained MT in-order barrel, EVENT policy, no prediction
  ooo-small        2-wide out-of-order, 64-entry ROB (efficiency core class)
  ooo-medium       4-wide out-of-order, 192-entry ROB, TAGE (mobile performance class)
  ooo-large        8-wide fetch, 6-wide rename, 512-entry ROB (modern big-core class)
  ideal            Very wide OoO with perfect caches and predictor (limit studies)

GPU presets:
  edu-tiny         1 CUs, SG 8, 32 SGs/CU, 1 schedulers/CU (Lrr)
  edu-small        4 CUs, SG 32, 32 SGs/CU, 2 schedulers/CU (Gto)
  research-medium  16 CUs, SG 32, 64 SGs/CU, 4 schedulers/CU (Gto)
  research-large   80 CUs, SG 32, 64 SGs/CU, 4 schedulers/CU (Gto)
```

## simpipe config

Print a complete configuration, every parameter with its value: a preset, or what a configuration file and `-s` overrides resolve to.

```text
simpipe config [PRESET] [-c FILE] [-s KEY=VALUE]... [--toml] [--gpu] [--energy-table]
```

| Option | Meaning |
|---|---|
| `PRESET`, `-p, --preset NAME` | Preset name (default `ooo-medium`, or `edu-small` with `--gpu`) |
| `-c, --config FILE` | Resolve a TOML or JSON file, as `run -c` (or, with `--gpu`, `gpu -c`) would |
| `-s, --set KEY=VALUE` | Override a value by dotted path. Repeatable |
| `--toml` | Print TOML instead of JSON |
| `--gpu` | A GPU configuration instead of a CPU one |
| `--energy-table` | Print the energy model's parameters instead: every per-event energy and static power, with its unit and meaning, after the configuration's `energy.table` and `energy.overrides` replacements (the `vdd` and scale factors multiply the totals and are not folded in) |

The output is a valid configuration file, so a good way to write your own is to start from a dump:

```shell
simpipe config ooo-medium --toml > my-core.toml   # edit, then:
simpipe run prog -c my-core.toml
simpipe config -c my-core.toml -s cores=4        # check what a run would use
```

A GPU configuration file works the same way:

```shell
simpipe config --gpu edu-small --toml > my-gpu.toml   # edit, then:
simpipe gpu vector_add.simt -c my-gpu.toml --grid 4 --block 256 \
    --buffer f32:1024:iota --buffer f32:1024:ones --buffer f32:1024:zero --scalar 1024
```

## Shell completions and the manual page

`simpipe completions SHELL` prints a completion script for `bash`, `zsh`, `fish`, `powershell` or `elvish`, and `simpipe manpage` prints the manual page. The Debian/Ubuntu package and the Linux tarball install both; elsewhere, install them yourself:

```shell
# bash
mkdir -p ~/.local/share/bash-completion/completions
simpipe completions bash > ~/.local/share/bash-completion/completions/simpipe
# zsh (with ~/.zfunc in fpath, before compinit, in ~/.zshrc)
mkdir -p ~/.zfunc && simpipe completions zsh > ~/.zfunc/_simpipe
# fish
simpipe completions fish > ~/.config/fish/completions/simpipe.fish
# PowerShell: add this line to $PROFILE
simpipe completions powershell | Out-String | Invoke-Expression
# manual page (macOS and Linux)
mkdir -p ~/.local/share/man/man1 && simpipe manpage > ~/.local/share/man/man1/simpipe.1
```

On macOS with Homebrew, zsh also reads completions from `$(brew --prefix)/share/zsh/site-functions/_simpipe`.

## The Python command line

The Python package installs a second, smaller front end, `simpipe-py` (also `python -m simpipe`), with `run`, `exec` and related subcommands that accept the same `-p`, `-c` and `-s` options. It is convenient where only the Python package is installed; the Rust `simpipe` binary has every feature described on this page.

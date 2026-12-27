---
title: CLI reference
description: Every simpipe subcommand and option, with examples: run, sweep, exec, checkpoint, simpoint, trace, legacy, asm, disasm, gpu, opencl, presets and config.
lede: The `simpipe` command runs CPU simulations, parameter sweeps, checkpoints, simpipe v1 experiments and GPU kernel launches from your terminal or your scripts. This page lists every subcommand and option, each with a working example. In the terminal, `simpipe <command> --help` prints the same options.
---

## Overview

Most of the time you will use `simpipe run` to simulate one program and `simpipe sweep` to compare configurations. The other commands support them: `exec` checks that a binary runs, `checkpoint` and `simpoint` shorten long programs, `gpu` and `opencl` work with kernels, and `config` and `presets` show you the machine.

```text
simpipe — fast, flexible CPU/GPU micro-architecture simulator

Usage: simpipe <COMMAND>

Commands:
  run          Simulate a program (ELF, x86-64 .o, RISC-V assembly, gem5 CSV trace or checkpoint) on a CPU model
  trace        Replay legacy simpipe gem5 traces (a CSV file or a directory of histtab_tid_*.csv)
  legacy       Original simpipe (v1) parameters and regression on gem5 traces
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
  arch         Architectures: list the built-in library and your own, show one, install a file (so `-c NAME` finds it), draw a figure
  completions  Print a shell completion script to standard output
  python       Turn Python mode on or off: a private Python environment for architectures with custom hardware components written in Python
  manpage      Print the manual page (roff) to standard output
  help         Print this message or the help of the given subcommand(s)

Options:
  -h, --help     Print help
  -V, --version  Print version
```

`simpipe --version` prints the version, followed by the short source revision when simpipe was built from a git checkout other than a release tag: `simpipe 0.1.9` for the release, `simpipe 0.1.9 (414d517)` for a later revision, with `-dirty` for uncommitted changes.

**Output files.** Every option that names a text output file (`--json`, `--kanata`, `--csv`, `opencl -o`, `arch figure -o`) also accepts `-`, meaning standard output. The result then has standard output to itself: program output, `--quiet` summaries and GPU summaries move to standard error, so `simpipe run prog --json - | jq .ipc` works. At most one output can be `-`.

simpipe checks every output file and directory before it simulates anything: a folder that does not exist, a folder you cannot write to or a directory given as a file stops the command at once (exit code 2), so a typo cannot throw away a long run or sweep. If a write still fails after the run (a full disk, say), simpipe writes every other output first, then names each output it could not write and exits with code 2.

**Exit codes.** When simpipe itself fails (a bad option, a missing file, an invalid configuration, a simulation error) it prints `simpipe: <error>` on stderr and exits with code **2**. Otherwise, `run` and `exec` exit with the simulated program's exit status, truncated to 0-255 as on Linux (a program calling `exit(-1)` makes simpipe exit with 255), and the other commands with 0. Output piped into a command that stops reading early (`| head`) is simply cut short, for every command. Any other failure to write standard output (a full disk, a file size limit) leaves the output incomplete: simpipe says `simpipe: error writing standard output: ...` once, finishes the run (its files are still written) and exits with code 2.

## Configuration options

`run`, `trace`, `sweep` and `simpoint` share these options for choosing and changing the machine. You start from a preset and change what you need, so a configuration is never more than a few flags away:

| Option | Default | Meaning |
|---|---|---|
| `-p, --preset NAME` | `ooo-medium` (`simpipe-mt` for `trace`) | Start from a preset (see `simpipe presets`) |
| `-c, --config FILE\|NAME` | | Load a TOML or JSON file that overrides any subset of fields. It applies over the `preset` it names, else over `--preset`, else over the default. A name instead of a path selects an [architecture](#simpipe-arch) from the library or your architectures folder (an existing file always wins) |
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

A misspelled key never passes silently: simpipe rejects it and lists the valid keys at that level:

```output
simpipe: config error: unknown config key `rob` in `ooo.rob` (valid: commit_width, decode_redirect_penalty, fetch_block_bytes, fetch_buffer, fetch_width, fp_phys_regs, frontend_latency, fus, int_phys_regs, iq_size, issue_width, lq_size, macro_fusion, max_taken_per_cycle, mem_dep, mispredict_penalty, rename_width, rob_size, smt, sq_size, store_buffer, store_drain_width, store_forward_latency, threads, vec_phys_regs, wrong_path)
```

Options are applied in order: preset or file first, then each `-s`, then the stop and warm-up options. The [configuration reference](configuration.html) lists every key.

## simpipe run

Simulate a program on a CPU model and print a report. This is the command you will use most.

```text
simpipe run [OPTIONS] <PROGRAM> [-- <ARGS>...]
simpipe run [OPTIONS] --restore <CHECKPOINT>
```

`PROGRAM` may also be a checkpoint file written by [`simpipe checkpoint`](#simpipe-checkpoint): the run then continues the saved program (`--restore FILE` says the same explicitly).

| Option | Meaning |
|---|---|
| *configuration options* | `-p`, `-c`, `-s`, `--max-insts`, `--max-cycles`, `--warmup`, `--fast-forward`, `--multithreaded`, `--gpu-preset`, `--gpu-set` (above) |
| `--json FILE` | Write the full statistics as JSON, with a [`meta` block](results.html#reproducing-a-result) describing the run. With `--sample`, the sampled estimate instead, its detailed statistics under `detailed`. `-` writes to standard output (not with `--echo`) |
| `--kanata FILE` | Record the last micro-ops and write a Kanata pipeline log (open it with Konata); `-` for standard output |
| `--pipeview N` | Window size for `--kanata`, in micro-ops (default 20000) |
| `--profile N` | Print the N hottest PCs (0 = all): commit count, cycles spent stalling retirement and their main cause, cache misses, mispredictions and load latency (see [per-instruction profile](results.html#per-instruction-profile)) |
| `--profile-sort COLUMN` | Order of the `--profile` table: `cycles` (commits + stall cycles, the default), `count`, `stall`, `misses` (L1D), `l2_misses`, `l3_misses`, `mispredicts`, `load_latency` (total) or `bad_spec` |
| `--restore FILE` | Continue a program from a checkpoint (instead of `PROGRAM`). The program keeps its saved arguments, environment, standard input and files, so `--stdin`, `--env`, `--file` and `--mount` cannot be given; `--echo` streams only the output produced after the restore, and the printed output includes everything the program wrote |
| `--echo` | Stream the program's output while simulating |
| `-q, --quiet` | Print one summary line instead of the report (program output is hidden unless `--echo` is given) |
| `--energy` | Print the energy and power estimate with its per-structure breakdown (see [Energy and power](energy.html)) |
| `--cores-report` | Report every core and thread: the multicore section of a multithreaded run in full (by default, runs with more than eight cores or threads show the busiest eight and a summary, and sum the private caches per level; see [Multithreaded programs](multicore.html#running-a-multithreaded-program)), then the state of each core and thread at the end: per core its instructions, IPC, branch MPKI, L1D miss rate, energy and stall; per thread of a multithreaded process its state, last core, instructions and PC (the data of the GUI's [Cores tab](gui.html#cores-and-threads)). With `-q`, only these follow the summary line. Not with `--sample`. `--threads-report` is another name for it |
| `--sample UNIT:INTERVAL` | SMARTS statistical sampling, for example `10000:1000000` (not with `--kanata` or `--profile`). `--max-insts` still bounds each thread's instructions, detailed and warmed |
| `--stdin FILE` | Bytes the program reads from standard input (default: none, reads return end of file) |
| `--env KEY=VALUE` | Add or replace a guest environment entry. Repeatable. The default environment is `PATH=/usr/bin:/bin HOME=/ LANG=C` on every host |
| `--file GUEST=HOST` | Let the program open the host file `HOST` at the path `GUEST`. Repeatable. The contents are read once, before the run; the program may change them in memory, never on the host (see [guest files](running-programs.html#guest-files)) |
| `--mount GUEST=HOST` | Let the program open every file under the host directory `HOST`, recursively, under the guest directory `GUEST`. Repeatable |
| `--out-dir DIR` | After the run, write the files the program created or changed under `DIR`, at their guest paths (thread 0 of core 0, or the multithreaded process; see [writing files](running-programs.html#writing-files)) |
| `--allow-python` | Let this run's architecture run its Python components without installing it first (see [Python mode](#python-mode)) |
| `-- ARGS...` | Arguments passed to the program |

The program sees its file name, without directories, as `argv[0]`, so results do not depend on where the program lives or which directory simpipe runs from.

```shell
simpipe run examples/bin/riscv/coremark                          # ooo-medium, full report
simpipe run prog -p inorder-dual -s bpred.kind=tage -q           # one line
simpipe run prog -c examples/configs/big_core.toml --json stats.json
simpipe run prog --warmup 1000000 --max-insts 10000000
simpipe run examples/riscv/build/kernels -- crc 2                # program arguments
```

The programs in `examples/riscv/build/` are the bundled C examples; build them first with `examples/riscv/build.sh` (it uses `zig cc`, see [compiling C with zig](running-programs.html#compiling-c-with-zig)). For multithreaded programs and `--cores-report`, see [Multithreaded programs](multicore.html#every-core-and-every-thread).

### Profiling hot spots

When a program is slower than you expect, `--profile` tells you which instructions are responsible and why:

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
ooo-medium: cycles=2376590 insts=100972 ipc=0.0425 kips=3627
--- hottest PCs by misses (stall = head-of-window stall cycles, top cause in brackets)
          pc      count      stall L1D-miss  L2-miss  L3-miss  mispred  ld-lat  function                     instruction
     0x10038      20000    2142431    19980    19980    19980        0   108.2  walk+0x0                     ld a0, 0(a0)  [DRAM 100%]
     0x10018       8192     198976     8189     8187     8187        0       -  build+0x4                    sd t2, 0(t0)  [store buffer 100%]
     0x10028          1          7        1        1        1        0       -  build+0x14                   sd s0, 0(t0)  [store buffer 100%]
```

The [per-instruction profile](results.html#per-instruction-profile) section explains every column.

### Pipeline logs for Konata

To see the pipeline micro-op by micro-op, record a log with `--kanata`:

```shell
simpipe run examples/riscv/dep_chain.s --kanata dep.kanata --pipeview 2000 -q
```

```output
ooo-medium: cycles=22198 insts=40005 ipc=1.8022 kips=10705
pipeline log written to dep.kanata (open with Konata)
```

Open the file in [Konata](https://github.com/shioyadan/Konata), an open-source pipeline viewer, to see every micro-op move through the stages. The GUI's Pipeline tab shows the same information live.

### Statistical sampling

For long programs, simulating every instruction in detail takes a while. `--sample UNIT:INTERVAL` measures `UNIT` instructions in detail out of every `INTERVAL`, warming caches and predictors functionally in between, and reports CPI with a 95% confidence interval.

Each unit is preceded by a detailed, unmeasured warm-up that refills the pipeline and the speculative state that functional warming does not cover, set with `-s sim.sampling.detail_warmup_insts=N` (default 5000).

There is one unit per interval. The warm-up and the unit each end at the exact cycle their last instruction is counted (it commits on out-of-order cores and issues on in-order cores), so every unit measures `UNIT` instructions (less at most one cycle's), however short, and the pipeline drain after it is not measured. The last interval, cut short by the program's end or by `--max-insts`, counts only if it gets through the warm-up and at least half a unit: `--sample 100:5100 --max-insts 200000` reports 39 units, one for each whole interval, and the last 1,100 instructions measure nothing. A unit is at least 100 instructions and an interval at least the unit plus the warm-up: a shorter one is raised to that minimum with a warning (`--sample 100:1000` runs as `100:5100`), and the JSON keeps the values asked for as `requested_unit_insts` and `requested_interval_insts` (see [sampled runs](results.html#sampled-runs)).

:::note Detailed warm-up and bias
The confidence interval covers the variation between units, not systematic bias. Without detailed warm-up, every unit starts with an empty pipeline and the estimate is biased low. On CoreMark and five Embench programs, IPC came out 1-2% low on the in-order presets and 5% low on `ooo-medium` with `detail_warmup_insts=0`, while the reported interval looked tight.

With the default 5000 the bias is smaller but not gone. With `--sample 5000:50000` on `ooo-medium`, CoreMark came out 4.7% high, viterbi 1.8% and picojpeg 1.4% low and crc32 0.3% high (mean 2.0%), all but crc32 inside the reported interval (its units vary so little that the interval, plus or minus 0.03%, is narrower than the bias). Longer runs with more units do better: 0.03% on the kernel suite below.

simpipe prints a warning when the detailed warm-up is below 2000 instructions.
:::

```shell
simpipe run examples/riscv/build/kernels --sample 10000:200000
```

```output title="report (stderr)"
sampled simulation: 177 units of 10000 insts (after 5000 detailed warm-up insts) every 200000 insts
  estimated IPC 1.2908 (CPI 0.7747 ± 0.1209 at 95%, ±15.61%)
  estimated cycles 27327579 for 35273135 instructions (1769815 measured), host 1.38s
```

On the kernel suite (35 million instructions), sampling estimates an IPC of 1.2908 against 1.2911 for the full detailed run (0.03% low; the test allows 0.2%), in about a third of the host time; the gain grows with program length. The [Python guide](python.html#statistical-sampling) shows how to read every field.

## simpipe sweep

Design-space exploration usually means running the same program on many configurations. `simpipe sweep` runs one or more programs at every combination of parameter values (the cartesian product of the `--param` axes), in parallel on all your host's cores, and writes one CSV row per run. Without `--param`, each program runs once with the base configuration: a batch run.

```text
simpipe sweep [OPTIONS] <PROGRAMS>... [-- <ARGS>...]
```

| Option | Meaning |
|---|---|
| *configuration options* | The base configuration for every point (above) |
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

The columns are the swept parameters followed by cycles, instructions, IPC, branch MPKI, L1D and L2 miss rates, host speed in KIPS and an error message (empty when the run succeeded).

Every parameter name and value is checked before anything runs (an unknown key, an empty value or a value of the wrong type stops the sweep with exit code 2); a combination that turns out invalid, or a run that fails, gets its error in its row. Once every row is written, `sweep` exits with code 2 and says how many runs failed. Instructions and miss rates are computed over all cores.

In this example, the MSHRs (miss status holding registers) set how many misses the L1D can have in flight. With a single L1D MSHR every miss is serialized; 16 MSHRs let the core overlap misses and run 5.4 times faster with a 64-entry ROB and 7.8 times faster with a 256-entry ROB.

With more than one program, every program runs at every point and the CSV starts with a `program` column (the path as given):

```shell
simpipe sweep examples/riscv/dep_chain.s examples/riscv/branchy.s --param bpred.kind=gshare,tage
```

```output
program,bpred.kind,cycles,insts,ipc,branch_mpki,l1d_miss_rate,l2_miss_rate,kips,error
examples/riscv/dep_chain.s,gshare,22371,40005,1.78825,0.825,0.00000,1.00000,11145,
examples/riscv/dep_chain.s,tage,22198,40005,1.80219,0.250,0.00000,1.00000,10735,
examples/riscv/branchy.s,gshare,84394,90510,1.07247,30.649,0.00000,1.00000,11802,
examples/riscv/branchy.s,tage,82101,90510,1.10242,28.041,0.00000,1.00000,10685,
```

With `--json`, every run keeps its complete statistics (the same document `run --json` writes) under `stats`, next to `program`, `params` and `schema_version`, ready for pandas or the [A/B comparison in the GUI](gui.html). Python's `simpipe.sweep()` returns flat rows instead (see [sweep rows](results.html#sweep-rows)):

```shell
simpipe sweep examples/riscv/mlp.s --param ooo.rob_size=64,256 --json - | jq '.[] | [.params."ooo.rob_size", .stats.ipc]'
```

A value can be a whole JSON object, such as a prefetcher, so whole sub-configurations can be swept. Quote the argument for the shell:

```shell
simpipe sweep prog --param 'mem.l1d.prefetcher={"kind":"none"},{"kind":"stride","degree":4,"table":64}' -- 1000
```

## simpipe exec

Run a program functionally, with no timing model, and report the host speed. It's the quickest way to check that a binary runs at all and to measure its instruction count, and it writes the basic-block vectors SimPoint needs.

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

Run a program functionally and save its architectural state at one or more instruction counts, or at its region-of-interest marker (`simpipe_roi(1)`). [`simpipe run`](#simpipe-run) continues from the file under any configuration, so you pay for the start of a long program once. [Checkpoints and SimPoint](running-programs.html#checkpoints-and-simpoint) walks through the workflow.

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
| `--out-dir` | Listed by `--help` but refused: the files a program wrote stay in the checkpoint; give `--out-dir` to the run that restores it |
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
| *configuration options* | Choose the machine, as for `run`. The plan sets the warm-up and the instruction count of each point, so `--warmup` and `--max-insts` are overridden |
| `--json FILE` | Write the per-point results and the weighted CPI and IPC as JSON (`-` for standard output; the table then goes to standard error) |
| `-j, --jobs N` | Parallel jobs (default: number of CPUs). Results do not depend on it |

```shell
simpipe simpoint points -p ooo-large --json ooo-large.json
```

## simpipe trace

Replay the gem5 traces of the original simpipe (v1): one CSV file, or a directory of `histtab_tid_<tid>_ctr_<n>.csv` files.

- A single file is replayed by every hardware thread.
- In a directory, each thread id is one thread's trace. Its `ctr_<n>` files are consecutive parts, joined in ascending `<n>`. The hardware threads take the traces in ascending tid: thread 0 the lowest tid, thread 1 the next, and so on. With fewer traces than hardware threads, the traces are reused in the same order. More traces than hardware threads is an error, so raise `inorder.threads` (or `cores`) to replay them all.
- `--max-insts` limits each thread's trace.

The default preset is `simpipe-mt` (a `-c` file without a `preset` of its own also applies over it).

```text
simpipe trace [OPTIONS] <PATH>
```

Takes the configuration options and `--json FILE` (`-` for standard output).

```shell
simpipe trace examples/legacy/traces/histtab_tid_0_ctr_0.csv -s inorder.forwarding=true
```

```output title="output (start)"
==================== simpipe report ====================
config        : simpipe-mt (trace)
stop reason   : program exited
exit code     : 0
cycles        : 206
instructions  : 196
IPC           : 0.9515
```

## simpipe legacy

Run experiments of the original simpipe (v1), whose Python sources are at [leondavi/legacy_simpipe](https://github.com/leondavi/legacy_simpipe), with its own parameter names (`NUM_THREADS`, `ISSUE_POLICY`, `NUM_STAGES`, ...). The parameters map onto the `simpipe-mt` in-order core; [Legacy simpipe (v1)](running-programs.html#legacy-simpipe-v1) has the table and the mapping. Parameter names are case-insensitive.

```text
simpipe legacy run [OPTIONS] <TRACE>
simpipe legacy regression [OPTIONS] <TRACE>
simpipe legacy config [-P NAME=VALUE]... [--toml]
simpipe legacy params
```

`TRACE` is a gem5 CSV file or a directory of `histtab_tid_*.csv` files, as for `simpipe trace`.

**`legacy run`** replays the trace once and prints the report (to standard error with `--json -`).

| Option | Meaning |
|---|---|
| `-P, --param NAME=VALUE` | Set a v1 parameter (repeatable) |
| `--max-insts N` | Stop each thread after `N` instructions (default: the whole trace) |
| `--json FILE` | Write the full statistics as JSON (`-`: standard output) |

**`legacy regression`** runs every point of the cartesian product of the axes in parallel and writes one CSV row per point: the parameters, then `IPC` (3 decimals), `TICKS`, `COMMITTED_INSTS` and `MISPREDICTS` (core 0). The rows come in a fixed order, the first axis varying slowest.

| Option | Meaning |
|---|---|
| `-P, --param NAME=V1,V2,...` | A parameter axis (repeatable). One value fixes the parameter for every point. Without any, the original permutations (324 points) |
| `--rgr` | Start from the original permutations: an axis replaces the values of the same parameter, other axes are added after them |
| `--max-insts N` | Stop each thread after `N` instructions |
| `--csv FILE` | Write the CSV to a file (standard output if omitted or `-`, unless `--json -` takes it) |
| `--json FILE` | Also write the rows as JSON (`-`: standard output): a list of objects with the CSV's columns and `schema_version` |
| `-j, --jobs N` | Parallel jobs (default: number of CPUs). Results do not depend on it |

```shell
simpipe legacy regression examples/legacy/traces/histtab_tid_0_ctr_0.csv \
    -P NUM_THREADS=1,2,4 -P ISSUE_POLICY=RR,EVENT,COARSE --csv threads.csv
simpipe legacy regression examples/legacy/traces/histtab_tid_0_ctr_0.csv --rgr -P BP_EN=true --json - \
    | jq '[.[] | select(.NUM_THREADS == 4)] | max_by(.IPC)'
```

The first command prints `simulating 9 points on 9 threads` and `results written to threads.csv`. The second runs the 324 original points with branch prediction on, and `jq` picks the fastest one with four threads:

```output
{
  "NUM_THREADS": 4,
  "ISSUE_POLICY": "COARSE",
  "SPECULATIVE": true,
  "NUM_STAGES": 3,
  "PREFETCH_DELAY": 2,
  "FORWARD_EN": false,
  "BP_EN": true,
  "IPC": 0.97,
  "TICKS": 202,
  "COMMITTED_INSTS": 196,
  "MISPREDICTS": 16,
  "schema_version": 1
}
```

**`legacy config`** prints the configuration that the `-P` parameters translate to, as JSON or, with `--toml`, TOML; save it to use the same machine with `simpipe trace -c` or `simpipe run -c`. **`legacy params`** lists the parameters with their defaults, accepted values, the keys they set and their meaning, and the original permutations.

An unknown parameter or an invalid value stops the command with exit code 2 before anything runs; misspelled names get a suggestion:

```output
simpipe: config error: unknown legacy parameter `NUM_THRADS`, did you mean `NUM_THREADS`? (known: NUM_THREADS, NUM_STAGES, SPECULATIVE, ISSUE_POLICY, PREFETCH_DELAY, FETCH_SIZE, IQ_SIZE, FORWARD_EN, BP_EN, BTB_TABLE_SIZE)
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
| `-n, --n N` | 40 | Number of instructions (at most 1048576) |

The listing streams as it is decoded and stops at the end of the code section it starts in, with a note on standard error (`note: the code ends at 0x10064, after 25 instructions`), so a large `-n` lists the whole code and nothing past it.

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

Launch one kernel on the GPU model and print its statistics, or run a whole launch plan of copies and kernels on streams. The kernel can be SIMT assembly (`.simt`), OpenCL C (`.cl`) or SPIR-V (`.spv`). A launch is a grid of **Work-Groups (WGs)**; each WG runs on one **Compute Unit (CU)**, in **Sub-Groups (SGs)** of `warp_size` threads.

```text
simpipe gpu [OPTIONS] <KERNEL>
simpipe gpu [OPTIONS] --plan <FILE>
```

| Option | Default | Meaning |
|---|---|---|
| `--kernel NAME` | the first kernel | Which kernel to run when the file defines several |
| `-p, --preset NAME` | `edu-small` | GPU preset |
| `-c, --config FILE\|NAME` | | A TOML or JSON file overriding any subset of GPU parameters. It applies over the `preset` it names, else over `--preset`. Unknown keys are errors. A name selects a GPU [architecture](#simpipe-arch) |
| `-s, --set KEY=VALUE` | | Override a GPU parameter, for example `-s scheduler=lrr` or `-s l1.size_kb=64` |
| `--grid X[,Y[,Z]]` | `1` | Grid size in WGs; `4,4` and `4x4` both work |
| `--block X[,Y[,Z]]`, `--wg` | `32` | WG size in threads |
| `--buffer TYPE:COUNT:INIT` | | Allocate a buffer and pass its address. `TYPE` is `f32`, `u32` or `i32`; `INIT` is `zero`, `ones`, `iota`, `rand` or a number (an integer, negative or `0x` hex, for `u32` and `i32`). `rand` draws from one xorshift32 stream that starts at `0x12345678` and goes on from buffer to buffer in order (`f32` values in [0, 1), integers in 0..999); the app's GPU launches draw the same values, so a launch gives the same inputs in both. Repeatable |
| `--scalar VALUE` | | A scalar parameter: an integer (`42`, `-1`, `0x10`), or an `f32` when it has a decimal point, an exponent or an `f` suffix (`2.5`, `1e-3`, `2.0f`), as in the app. Repeatable |
| `--show N` | 8 | Print the first N elements of each buffer after the launch |
| `--listing` | | Print the kernel listing with reconvergence points first |
| `--json FILE` | | Write the launch statistics as JSON (with `--model all`, a list with one entry per execution model); `-` writes to standard output and moves the summary to standard error |
| `-t, --threads N` | 0 | Host threads simulating the CUs: 0 chooses automatically, 1 is sequential. Results do not depend on it |
| `-m, --model MODEL` | the preset's (`simt`) | Execution model: `simt`, `its` or `mimd`. `all` runs the kernel under each model and prints a side-by-side comparison table |
| `--copy-timing` | | Also time the host-device copies: upload every buffer over the host link, launch, download every buffer, on one stream |
| `--cooperative` | | Launch cooperatively: every WG of the grid is resident at once, so the kernel may synchronize the whole grid with `grid.sync`. A grid larger than the device holds at once is rejected |
| `--plan FILE` | | Run a launch plan instead of one kernel: buffers, kernels and upload, launch, download, record and wait commands on streams (see [streams and launch plans](gpu-simt.html#streams-timed-copies-and-launch-plans)). The plan's `preset` applies unless `-p` is given. The plan names its own kernels, grids, WGs and buffers, so `KERNEL`, `--kernel`, `--grid`, `--block`, `--buffer`, `--scalar`, `--listing`, `--profile` and `--energy` cannot be combined with it. A bundled plan can be named from any folder (`--plan gpu/plans/tp-md.toml`, `--plan overlap.toml`), as kernels can (`simpipe gpu gpu/saxpy.simt`) |
| `--energy` | | Print the launch's energy and power estimate with its breakdown. Not with `--model all` |
| `--profile [N]` | 20 | Print the kernel profile: operations by precision, bytes per memory level, the roofline, and the N instructions that took the most issue slots (0 = all). Not with `--model all` |
| `--allow-python` | | Let this launch's GPU architecture run its Python components without installing it first (see [Python mode](#python-mode)) |

:::note Parameter order
`--buffer` and `--scalar` values bind by kind: the buffers go to the kernel's buffer (pointer) parameters and the scalars to its other parameters, each in the order given, whatever order the kernel declares them in. A SIMT kernel without a `.params` list of kinds takes its buffers first, then its scalars. The [Python API](python.html#gpu-device-kernel-and-buffer) passes arguments in the kernel's own order.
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
L1 hit 0.0%  L2 hit 0.0%  DRAM reads 256 writes 128
L2 write-back at end: 128 lines in 222 cycles (not in the cycle count)
issue slots: issued 7.6% scoreboard 2.6% memory 61.0% pipeline 3.9% mem_throttle 0.0% barrier 0.0% idle 20.9% drained 4.0%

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

### Setting up the compiler {#opencl-setup}

OpenCL C needs a clang with the SPIR-V backend. `simpipe opencl` also sets one up (the open-source `ziglang` package, in a private environment), shows which one simpipe uses, and removes it:

```text
simpipe opencl enable  [--python PATH] [--yes] [--upgrade] [--find-links DIR|URL]... [--no-index]
simpipe opencl enable  --use PATH
simpipe opencl status  [--json]
simpipe opencl disable [--remove] [--yes]
```

`enable` says which Python, folder and size it will use (about 100 MB to download, 400 MB on disk) and asks first (`--yes` skips the question and is required without a terminal). It installs `ziglang` 0.17.1, compiles a test kernel, and exits with 0 on success and 2 on failure, leaving nothing half-installed; Ctrl-C cancels cleanly. `--upgrade` rebuilds the environment (a repair). `enable --use PATH` installs nothing: it records a compiler you already have, a virtual environment folder with `ziglang`, a Python with `ziglang`, or a clang, once it compiles a test kernel. `status` names the compiler in use and where it came from (`SIMPIPE_CLANG`, OpenCL support, or found automatically). `disable` turns it off; `--remove` also deletes the environment.

A `.cl` kernel given to `simpipe gpu` or `simpipe opencl` without a compiler stops with a message that explains why a compiler is needed and gives both ways to get one: `simpipe opencl enable`, or the commands to install `ziglang` yourself and point simpipe at it.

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
  edu-tiny         1 CU, SG 8, 32 SGs/CU, 1 scheduler/CU (lrr scheduling)
  edu-small        4 CUs, SG 32, 32 SGs/CU, 2 schedulers/CU (gto scheduling)
  research-medium  16 CUs, SG 32, 64 SGs/CU, 4 schedulers/CU (gto scheduling)
  research-large   80 CUs, SG 32, 64 SGs/CU, 4 schedulers/CU (gto scheduling)
```

## simpipe config

Print a complete configuration, every parameter with its value: a preset, or what a configuration file and `-s` overrides resolve to. Use it to see what a run will actually simulate, and as the starting point for your own configuration files.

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

## simpipe arch {#simpipe-arch}

Architectures are configuration files with a name and a description: the library that ships with simpipe, and the ones you save from Python (`arch.install()`), the desktop app or with `arch install`. Their names work wherever `-c` takes a file. See [Custom architectures in Python](custom-architectures.html).

```text
simpipe arch list [--json] [--kind cpu|gpu]
simpipe arch show NAME|FILE
simpipe arch install FILE [--name N] [--force] [--yes]
simpipe arch path
simpipe arch figure [NAME | -c FILE | -p PRESET | --gpu-preset P] [-s KEY=VALUE]...
                    [--theme light|dark] [--detail auto|chip|core] [--width PX] [-o FILE]
```

| Command | Does |
|---|---|
| `list` | Every library architecture and user architecture, with its kind, source and description (`simpipe presets` lists the presets). A user architecture with the name of a library one replaces it, and the list says so; a file that does not load is listed with its error |
| `show` | An architecture's metadata, the Python modules and folders it would import (if any), a summary, and its TOML |
| `install` | Copy a file into your architectures folder (`--name` renames it, `--force` replaces an existing one). If its Python components live in a local folder, the folder is copied too (at most 10 MB and 200 files). The command lists the Python code the architecture will run and asks first; `--yes` skips the question |
| `path` | Print the architectures folder (more folders can be added with `SIMPIPE_ARCH_PATH`) |
| `figure` | Draw the architecture as SVG; see [Architecture figures](architecture-figures.html) |

```shell
simpipe arch list --kind cpu
simpipe arch install edge-quad.toml
simpipe run coremark -c edge-quad
simpipe arch figure server-16c-mesh --theme dark -o server.svg
```

## simpipe python {#python-mode}

Python mode lets the command line and the desktop app run architectures with [hardware components written in Python](python-components.html), in a private Python environment that simpipe sets up. It is off until you turn it on; see [Python mode](python-mode.html).

```text
simpipe python enable  [--torch] [--python PATH] [--yes] [--upgrade]
                       [--wheel FILE] [--find-links DIR|URL]... [--no-index]
simpipe python status  [--json]
simpipe python disable [--remove] [--yes]
```

`enable` says which interpreter, folder, source and size it will use and asks first (`--yes` skips the question and is required without a terminal). It exits with 0 on success and 2 on failure, leaving nothing half-installed. `disable` turns the mode off; `--remove` also deletes the environment.

With Python mode on, `run` and `gpu` hand architectures with Python components to that environment and print the usual results. Files from elsewhere need `--allow-python` or installing first ([the trust rule](python-mode.html#trust)). `--pipeview`, `--kanata`, `--cores-report`, `--profile` and `--sample` of `run`, and `--plan`, `--model all` and `--copy-timing` of `gpu`, need the live engine and are not available for them. `sweep`, `trace` and `simpoint` simulate in simpipe's own process and do not support Python components at all: run each configuration with `simpipe run` instead, or use the Python API.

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

The Python package also installs a second, smaller front end, `simpipe-py` (also `python -m simpipe`), with `run`, `exec` and related subcommands that accept the same `-p`, `-c` and `-s` options: `-c` reads the same JSON and TOML files and the same architecture names as `simpipe -c`, `sweep --param` splits values as `simpipe sweep` does, and `run --json -` writes the statistics to standard output. It is convenient where only the Python package is installed; the Rust `simpipe` binary has every feature described on this page.

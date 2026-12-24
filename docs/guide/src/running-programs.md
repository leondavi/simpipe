---
title: Running programs
description: Run the bundled benchmarks, RISC-V assembly and your own C programs compiled with zig for RISC-V and x86-64, with region-of-interest markers, arguments and exit codes.
lede: simpipe runs unmodified, statically linked Linux programs. This page covers every kind of input, how to build your own binaries with a single pip-installable compiler, and how to time only the part of a program you care about.
---

## What simpipe can run

| Input | Example | Notes |
|---|---|---|
| Static Linux ELF, RISC-V | `examples/bin/riscv/coremark` | RV64GC plus Zba, Zbb and Zicond. Static and static-PIE executables |
| Static Linux ELF, x86-64 | `examples/bin/x86/coremark` | Integer, SSE and SSE2, and the x87 FPU. No AVX |
| RISC-V assembly | `examples/riscv/dep_chain.s` | Assembled by the built-in assembler; no toolchain needed |
| x86-64 object file | `crc.o` | Self-contained relocatable objects; entry at `_start` or `main` |
| gem5 CSV trace | `data/histtab_tid_0_ctr_0.csv` | Legacy simpipe v1 traces, replayed on the in-order core |
| SIMT kernel | `examples/gpu/saxpy.simt` | GPU only: see `simpipe gpu` and the [GPU guide](gpu-simt.html) |
| OpenCL C or SPIR-V | `kernel.cl`, `kernel.spv` | GPU only: see [OpenCL kernels](opencl.html) |

simpipe detects the format from the file's contents, so file extensions only matter for assembly (`.s`) and kernels.

## Bundled benchmarks

These programs work immediately, with no compiler. Every one checks its own result.

| Program | What it exercises |
|---|---|
| `coremark` | EEMBC CoreMark: linked lists, matrix operations, a state machine and CRC (10 iterations) |
| `dhrystone` | Dhrystone 2.1, the classic integer benchmark |
| `embench-*` | 17 Embench-IoT programs: `aha-mont64`, `crc32`, `edn`, `huffbench`, `matmult-int`, `md5sum`, `nettle-aes`, `nettle-sha256`, `nsichneu`, `picojpeg`, `qrduino`, `sglib-combined`, `slre`, `statemate`, `tarfind`, `ud`, `wikisort` |

Each is built for both ISAs, in `examples/bin/riscv/` and `examples/bin/x86/`, and `simpipe` finds them by name: `dhrystone` is the RISC-V build and `x86/dhrystone` the x86-64 one. (Installed, the examples are in `/usr/share/simpipe/examples` on Linux and `/Applications/simpipe.app/Contents/Resources/examples` on macOS.)

```shell
simpipe run dhrystone -p ooo-medium -q
simpipe run x86/embench-crc32 -p inorder-dual -q
```

```output
ooo-medium: cycles=90511 insts=214154 ipc=2.3661 kips=10079
inorder-dual: cycles=4038691 insts=2806705 ipc=0.6950 kips=10796
```

For Dhrystone and Embench, **exit code 0 means the program computed the right answer**. CoreMark prints CRCs instead; the [quick start](quick-start.html#3-run-your-first-benchmark) shows the expected values. Sources, licenses and the build script are in [`examples/third_party`](https://github.com/leondavi/simpipe/blob/master/examples/third_party/README.md).

:::tip Run a whole suite
A shell loop runs every Embench program and prints one summary line each:

```shell
for p in aha-mont64 crc32 edn huffbench matmult-int md5sum nettle-aes nettle-sha256 nsichneu \
         picojpeg qrduino sglib-combined slre statemate tarfind ud wikisort; do
    simpipe run "embench-$p" -p ooo-medium -q
done
```
:::

## RISC-V assembly

The built-in assembler makes small, focused experiments easy: no cross compiler, no linker, no libc. A program starts at `_start` and talks to the "operating system" with `ecall`, using Linux system-call numbers in `a7` (`64` is `write`, `93` is `exit`).

```asm title="sum.s"
# sum.s -- add 1..100 and return the result as the exit code
    .text
_start:
    li   t0, 100          # counter
    li   a0, 0            # sum
loop:
    add  a0, a0, t0
    addi t0, t0, -1
    bnez t0, loop
    andi a0, a0, 255      # exit codes are 0..255
    li   a7, 93           # exit(a0)
    ecall
```

```shell
simpipe run sum.s -q; echo "exit code $?"
```

The exit code is 5050 mod 256 = 186. To see what the assembler produced, use `simpipe asm`:

```shell
simpipe asm examples/riscv/hello.s
```

```output
section @ 0x10000 (36 bytes, code)
_start:       0x00010000: 00100513  li a0, 1
              0x00010004: 00001597  auipc a1, 0x1
              0x00010008: ffc58593  addi a1, a1, -4
              0x0001000c: 01400613  li a2, 20
              0x00010010: 04000893  li a7, 64
              0x00010014: 00000073  ecall
              0x00010018: 00000513  li a0, 0
              0x0001001c: 05d00893  li a7, 93
              0x00010020: 00000073  ecall
section @ 0x11000 (21 bytes)
entry: 0x10000
```

The teaching demos in [`examples/riscv`](https://github.com/leondavi/simpipe/tree/master/examples/riscv) are good templates: `dep_chain.s` (ILP), `branchy.s` (branch prediction), `pointer_chase.s` (memory latency), `mlp.s` (memory-level parallelism), `store_forward.s` (memory disambiguation).

## Compiling C with zig

Any toolchain that produces **static** RV64GC or x86-64 Linux executables works. The easiest on every host, including macOS on Apple silicon, is [zig](https://ziglang.org): it bundles clang, a linker and the musl C library for every target, and installs with pip.

{.steps}
1. **Install zig.**

   ```shell
   pip install ziglang
   ```
2. **Compile for RISC-V or x86-64.** Note `-static`: simpipe has no dynamic loader.

   ```shell
   python3 -m ziglang cc -target riscv64-linux-musl -static -O2 -o prog-rv prog.c -lm
   python3 -m ziglang cc -target x86_64-linux-musl  -static -O2 -o prog-x86 prog.c -lm
   ```
3. **Run it.**

   ```shell
   simpipe run prog-rv -p ooo-medium
   ```

Here is a complete program to try. It uses ordinary libc functions (`printf`, `malloc`, `qsort`):

```c title="prog.c"
#include <stdio.h>
#include <stdlib.h>

static int cmp(const void *a, const void *b) {
    return (*(const int *)a > *(const int *)b) - (*(const int *)a < *(const int *)b);
}

int main(void) {
    enum { N = 20000 };
    int *v = malloc(N * sizeof *v);
    unsigned x = 12345;
    for (int i = 0; i < N; i++) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; v[i] = x % 100000; }
    qsort(v, N, sizeof *v, cmp);
    long sum = 0;
    for (int i = 0; i < N; i += 1000) sum += v[i];
    printf("sorted %d values, sample sum %ld\n", N, sum);
    return 0;
}
```

The repository's build scripts compile the bundled C examples the same way: `CC="python3 -m ziglang cc" examples/riscv/build.sh` and `CC="python3 -m ziglang cc" examples/x86/build.sh`.

:::warning macOS clang cannot target RISC-V
Apple's `clang` has no RISC-V backend and cannot link Linux executables. Use zig as shown above. On Linux, a distribution `riscv64-linux-gnu-gcc` works too, as long as you pass `-static`.
:::

:::note x86-64 floating point
x86-64 programs may use SSE and SSE2, with every MXCSR mode (rounding control, flush-to-zero, denormals-are-zero, exception flags and masks), so `fenv.h` works. The x87 FPU is modelled exactly, with 80-bit `long double` arithmetic, rounding and precision control and every exception flag, so musl's `printf("%f")`, `strtod` and `strtold`, C++ stream formatting and `long double` code run unchanged. The x87 transcendental instructions (`fsin`, `fyl2x`, `f2xm1` and others), MMX and AVX are not supported: a program that reaches one stops with an unsupported-instruction error. musl's `long double` math functions such as `expl`, `logl` and `powl` use those transcendentals.
:::

:::note Compiler choices change the instruction stream
`-O0`, `-O2` and `-O3`, `-march` extensions and the C library all change which instructions run. When you compare machines, compile once and reuse the same binary.
:::

## Region of interest

Most programs spend time on setup (allocating, initializing data) before the part you want to measure. Mark the interesting region with the simpipe ROI system call and simulate only that region in detail. Copy [`examples/third_party/simpipe_roi.h`](https://github.com/leondavi/simpipe/blob/master/examples/third_party/simpipe_roi.h) next to your program:

```c title="roi.c"
#include "simpipe_roi.h"

int main(void) {
    setup();            /* not timed */
    simpipe_roi(1);     /* start of the region of interest */
    kernel();
    simpipe_roi(0);     /* end of the region of interest */
    report();           /* not timed */
    return 0;
}
```

```shell
simpipe run roi-prog -s sim.roi_only=true
```

Only the region is timed: the statistics cover the instructions from `simpipe_roi(1)` to `simpipe_roi(0)`. Before and after it the program still executes, functionally and untimed, to its end, so its output (including what it prints after the region) and its exit code are those of a full run. Only the first region is timed. Outside simpipe the marker system call fails harmlessly, so the same binary runs natively too. If the program ends without reaching `simpipe_roi(1)`, the run stops with an error instead of reporting an empty region. The bundled Embench binaries mark their benchmark loop; CoreMark and Dhrystone do not.

With `--warmup N`, the warm-up starts at the region's first instruction: the first N instructions of the region warm the caches and predictors and are not timed. `--fast-forward N` is applied before the search for the region starts.

:::note ROI markers are RISC-V only
The header emits the marker (`ecall` with `a7 = 0x5150`) on RISC-V. On x86-64 `simpipe_roi()` compiles to nothing; use `--fast-forward` and `--max-insts` to select a region instead.
:::

## Warm-up, fast-forward and instruction limits

Three options select which part of a long program is simulated in detail:

| Option | Effect |
|---|---|
| `--fast-forward N` | Execute the first N instructions purely functionally, as fast as possible. Caches and predictors stay cold |
| `--warmup N` | Execute N instructions functionally while *warming* caches and branch predictors, then start timing |
| `--max-insts N` | Stop after N committed instructions (per thread) |
| `--max-cycles N` | Stop after N cycles |

For example, skip 1 million instructions, warm up for 2 million, then measure 5 million of the bundled C kernel suite (the programs in `examples/riscv/build/` are built with `examples/riscv/build.sh`, as shown in [compiling C with zig](#compiling-c-with-zig)):

```shell
simpipe run examples/riscv/build/kernels --fast-forward 1000000 --warmup 2000000 --max-insts 5000000 -q
```

For very long programs, statistical sampling (`--sample`) is usually better: see the [CLI reference](cli.html#statistical-sampling) and [Python guide](python.html#statistical-sampling).

## Program arguments

Everything after `--` is passed to the program. `argv[0]` is the program's file name without its directories, so a program's results do not depend on where it is stored.

```shell
simpipe run examples/riscv/build/hello -- one two
```

```output
Hello from simpipe! argc=3 argv[0]=hello
```

The bundled kernel suite takes the kernel name and a scale as arguments, which is handy for quick experiments:

```shell
simpipe run examples/riscv/build/kernels -q --echo -- crc
```

In Python, pass the complete argument vector, including `argv[0]`: `sp.run(prog, "ooo-medium", args=["kernels", "crc"])`.

## Guest files

A program can read files from the host, read-only, when you list them on the command line. `--file GUEST=HOST` makes one host file appear at a guest path; `--mount GUEST=HOST` makes every file under a host directory, recursively, appear under a guest directory. Both can be repeated, and both work with `simpipe run` and `simpipe exec`. simpipe reads the files once, before the run starts, so a run does not depend on later changes on the host and stays deterministic.

For example, a program that counts the lines of the files named on its command line (`wc.c`, compiled with zig as above to `wc-rv`):

```shell
simpipe run wc-rv -q --echo --file /input.txt=data/input.txt -- /input.txt
simpipe run wc-rv -q --echo --mount /data=data -- /data/input.txt /data/more.txt
```

```output
/input.txt: 3 lines, 12 bytes
ooo-medium: cycles=20089 insts=5809 ipc=0.2892 kips=5330
/data/input.txt: 3 lines, 12 bytes
/data/more.txt: 1 lines, 2 bytes
ooo-medium: cycles=22414 insts=9597 ipc=0.4282 kips=6234
```

Without `--file` or `--mount`, opening `/input.txt` fails with `No such file or directory`, as it would on Linux. Every program can also open `/dev/null`, `/dev/zero` and `/dev/urandom`, whose bytes are deterministic so that runs are reproducible. Standard input comes from `--stdin FILE` and is empty by default. In Python, pass `files={"/input.txt": "data/input.txt"}` to `sp.run` or `Simulator`; a value can be a host path or the file's contents as `bytes`.

## Output and exit codes

- The program's **output** goes to stdout. It is printed after the run, before the report; add `--echo` to stream it while simulating.
- simpipe's **report** goes to stderr, so `> out.txt` captures only the program output and `2> report.txt` only the report. With both on one stream (`2>&1`) the program output still comes first.
- Piping into a command that stops reading early, such as `| head`, is fine: the rest of the output is dropped and the run still finishes (and writes its `--json` file).
- `-q` prints a one-line summary instead of the report and hides the program output unless you also pass `--echo`.
- The **exit code** of `simpipe run` is the program's exit code (clamped to 0..255). If simpipe itself fails (bad option, unknown preset, a file it cannot load, an unsupported instruction), it prints `simpipe: <error>` and exits with code 2.

```shell
simpipe run examples/bin/riscv/embench-crc32 -q; echo "exit code: $?"
```

```output
ooo-medium: cycles=2110429 insts=5433531 ipc=2.5746 kips=10638
exit code: 0
```

## Memory protection

A program's memory is created as it is used, so a load from an address the program never wrote, even a null pointer, reads zero, and a store anywhere creates the page. That keeps hand-written assembly simple (the bundled `pointer_chase.s` uses fixed addresses), but it also lets a bug go unnoticed. Two options catch such programs:

- `-s sim.strict_memory=true` stops the run at the first load or store to a page the program never mapped: outside its ELF segments, its stack, its heap (`brk`) and its `mmap` regions. The error names the instruction and the address:

  ```output
  simpipe: memory fault: access to unmapped address 0x8 at pc 0x10004 (thread 0, after 1 instructions)
  ```

  It is off by default because programs with fixed addresses rely on the permissive behaviour. Every bundled benchmark also runs with it on, and the check costs nothing measurable.
- `sim.max_guest_mem_mb` (default 8192) stops a runaway program with an error once the memory it has written exceeds that many MiB, instead of exhausting the host's memory. Each hardware thread's copy of the program has its own limit; `0` removes it. `simpipe exec` applies the default limit too. A program that grows its heap forever, run with a 64 MiB limit:

  ```output
  simpipe: guest memory limit of 64 MiB exceeded at pc 0x10028; raise it with -s sim.max_guest_mem_mb=N (0 = no limit) (thread 0, after 49597 instructions)
  ```

## Several cores

`-s cores=N` gives each of N cores its own copy of the program, with private L1 and L2 caches and a shared L3 and DRAM. This is a multi-programmed workload: the copies do not share memory. The report sums instructions over all cores:

```shell
simpipe run examples/riscv/dep_chain.s -s cores=2 -q
```

```output
ooo-medium: cycles=22214 insts=80010 ipc=3.6018 kips=10921
```

The in-order core can also run several hardware threads on one core (`inorder.threads`, or the `simpipe-mt` preset); each thread runs its own copy of the program. See the [multithreading lab](teaching.html#lab-7-multithreading).

## Legacy gem5 traces

The original simpipe (v1) replayed instruction traces recorded with gem5. They still work and replay on the in-order core with the `simpipe-mt` preset by default:

```shell
simpipe trace data/histtab_tid_0_ctr_0.csv
simpipe trace path/to/trace-directory/      # histtab_tid_*.csv, one file per thread
```

From Python, `simpipe.legacy` maps the v1 parameter names onto the new engine; see the [Python guide](python.html#legacy-v1-api).

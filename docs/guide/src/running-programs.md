---
title: Running programs
description: Run the bundled benchmarks, RISC-V assembly and your own C programs compiled with zig for RISC-V and x86-64, with region-of-interest markers, arguments and exit codes.
lede: simpipe runs unmodified, statically linked Linux programs. This page covers every kind of input, how to build your own binaries with a single pip-installable compiler, and how to time only the part of a program you care about.
---

## What simpipe can run

| Input | Example | Notes |
|---|---|---|
| Static Linux ELF, RISC-V | `examples/bin/riscv/coremark` | RV64GCV with the extensions listed [below](#risc-v-extensions-and-vectors). Static and static-PIE executables |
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
| `mt-*` | Six pthreads programs (parallel sum, mutex counter, barrier stencil, producer/consumer, false sharing, ping-pong) for `--multithreaded` runs: see [Multithreaded programs](multicore.html#bundled-examples) |
| `mem-*` | Memory benchmarks: `mem-stream` (bandwidth: copy, scale, add, triad), `mem-chase` (latency: a pointer chase with any footprint), `mem-spmv` (sparse matrix-vector multiply), `mem-bfs` (breadth-first search on a random graph) |
| `loop-*` | Dense loop kernels over static arrays: `loop-matmul`, `loop-stencil2d` (2D Jacobi), `loop-lu` (LU without pivoting), `loop-trisolv` (triangular solve) |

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

### Memory and loop-kernel benchmarks

The `mem-*` and `loop-*` programs are written for simpipe. Each takes an input size, `small` (the default, under 4 million instructions) or `medium` (about 20 to 30 times larger), prints one line ending in a checksum that is the same on both ISAs, and exits with 0 when its self-check passed. `mem-chase` also takes a footprint in KiB and a number of laps, for latency-versus-footprint curves. Every one marks its kernel as the region of interest (RISC-V builds; see [Region of interest](#region-of-interest)):

```shell
simpipe run mem-stream -- medium
simpipe run mem-chase -q -s sim.roi_only=true -- 4096 2
```

What each one measures, its inputs and its self-check are described in [`examples/benchmarks`](https://github.com/leondavi/simpipe/blob/master/examples/benchmarks/README.md).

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

The teaching demos in [`examples/riscv`](https://github.com/leondavi/simpipe/tree/master/examples/riscv) are good templates: `dep_chain.s` (ILP), `branchy.s` (branch prediction), `pointer_chase.s` (memory latency), `mlp.s` (memory-level parallelism), `store_forward.s` (memory disambiguation), `vadd.s` (a vector loop).

## RISC-V extensions and vectors

The RISC-V frontend implements RV64GC (IMAFDC, with Zicsr, Zifencei and the `cycle`, `time` and `instret` counters) and these extensions, in the functional model and the disassembler, and (except the compressed C and Zcb forms) in the assembler:

| Extension | Instructions |
|---|---|
| V 1.0 | The vector extension with ELEN 64: `vsetvli`/`vsetivli`/`vsetvl`, every SEW and LMUL including fractional LMUL, unit-stride, strided, indexed, segment, fault-only-first, whole-register and mask loads and stores, integer, fixed-point (`vxrm`, `vxsat`) and floating-point arithmetic, widening and narrowing, compares, reductions, slides, gathers, compress and mask operations |
| Zvfh | Half-precision vector floating point |
| Zba, Zbb, Zbs | Address generation, basic bit manipulation and single-bit operations (together: B) |
| Zbc | Carry-less multiplication: `clmul`, `clmulh`, `clmulr` |
| Zicond | `czero.eqz`, `czero.nez` |
| Zfh, Zfhmin | Half-precision scalar floating point |
| Zicbom, Zicboz, Zicbop | `cbo.clean`, `cbo.flush`, `cbo.inval`, `cbo.zero` and `prefetch.r`/`.w`/`.i` |
| Zihintpause | `pause` |
| Zcb | Compressed byte and halfword loads and stores, `c.zext.*`, `c.sext.*`, `c.not`, `c.mul` (decoded and disassembled; the built-in assembler emits only 32-bit encodings, so write compressed instructions with `.half`) |

Programs see exactly this set: `misa` reports RV64 IMAFDCV plus B, the `AT_HWCAP` auxiliary vector entry reports IMAFDCV (as Linux does), and the `riscv_hwprobe` system call (258) reports the rest, so C libraries that choose routines at load time pick the right ones. The cache-block size of the Zicbo instructions is the L1D line size (`mem.l1d.line_bytes`, 64 bytes by default): `cbo.zero` zeroes that many bytes and hwprobe reports it. In the timing models `cbo.zero` is a store of the block, `prefetch.r` and `prefetch.w` start an L1D fill that nothing waits for, and `cbo.clean`, `cbo.flush`, `cbo.inval` and `prefetch.i` only compute their address (the functional memory is coherent, so they change nothing). Floating-point arithmetic, scalar and vector, is exact in all five rounding modes with exact exception flags. The only vector instructions not implemented are the estimate instructions `vfrec7.v` and `vfrsqrt7.v`; a program that reaches one stops with `unsupported vector instruction vfrec7.v`.

The vector register length VLEN is a configuration parameter, `vector.vlen` (128, the default, to 1024 bits). Vector code reads it through the `vl` that `vsetvli` returns, so the same binary runs at every VLEN with identical output. The example [`examples/riscv/vadd.s`](https://github.com/leondavi/simpipe/blob/master/examples/riscv/vadd.s) is a strip-mined loop; its core is:

```asm title="examples/riscv/vadd.s (loop)"
loop:
    vsetvli t0, a0, e32, m4, ta, ma    # t0 = elements this pass
    vle32.v  v8, (a1)
    vle32.v  v16, (a2)
    vsll.vi  v24, v16, 1               # 2 * b
    vadd.vv  v16, v16, v24             # 3 * b
    vadd.vv  v8, v8, v16
    vse32.v  v8, (a1)
    slli t1, t0, 2
    add  a1, a1, t1
    add  a2, a2, t1
    sub  a0, a0, t0
    bnez a0, loop
```

```shell
simpipe run examples/riscv/vadd.s -q
simpipe run examples/riscv/vadd.s -q -s vector.vlen=512
simpipe run examples/riscv/vadd.s -q -s vector.vlen=512 -s vector.datapath_bits=256
```

All three exit with code 52 (the sum of the results); the longer vectors need fewer instructions, and the wider datapath fewer cycles.

To compile C for the vector unit, pass `-march=rv64gcv` (add `_zvfh` for `_Float16` vectors) to a clang that targets RISC-V and link statically; clang auto-vectorizes loops at `-O2` and `-O3` and provides the `riscv_vector.h` intrinsics. `simpipe exec`, the functional-only command, always uses VLEN 128; `simpipe run` and the Python API use `vector.vlen`.

### How vector instructions are timed

The vector unit is a *beat* model. A beat is `vector.datapath_bits` (128 by default) of one register, so the unit does `datapath_bits / SEW` elements per cycle: with the defaults, 16 bytes, 8 halfwords, 4 words or 2 doublewords. An instruction over `vl` elements takes the beats its active elements need in each register of its group (an LMUL 4 instruction over a full group at VLEN 256 takes 8 beats). Each beat is one micro-op of class `vec_alu`, `vec_mul`, `vec_fp`, `vec_div` or `vec_perm`, served by the `vec` and `vecdiv` functional-unit pools of the core model, so their count, latency and interval set the throughput and the chime: independent instructions stream at one beat per cycle per vector pipe, and a dependent instruction waits for the register it reads. Only the last beat that writes a register writes it, so each destination register takes one physical register (`ooo.vec_phys_regs`) and a consumer waits for the whole register. Ordered floating-point reductions take one dependent step per element.

Vector loads and stores become one load or store micro-op per cache line and pair of registers they touch, and go through the load/store queues and caches like scalar accesses. A unit-stride access of a register group reads each line once per two registers it holds; a segment access interleaves its fields (one register group each) within a line, so it takes one micro-op per line per pair of fields: `vlseg8e8.v` over 128 bytes at VLEN 128 is 8 micro-ops where `vle8.v` with LMUL 8 is 4. Elements of a strided or indexed access that fall into the same line and register pair share a micro-op. Masked-off elements cause no access. Under the undisturbed policies (`tu`, and `mu` for masked instructions) a result register also waits for its old value.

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

Only the region is timed: the statistics cover the instructions from `simpipe_roi(1)` to `simpipe_roi(0)`. Before and after it the program still executes, functionally and untimed, to its end, so its output (including what it prints after the region) and its exit code are those of a full run. Only the first region is timed. Outside simpipe the marker system call fails harmlessly, so the same binary runs natively too. If the program ends without reaching `simpipe_roi(1)`, the run stops with an error instead of reporting an empty region. The bundled Embench binaries mark their benchmark loop and the `mem-*` and `loop-*` programs their kernel; CoreMark and Dhrystone do not.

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

## Checkpoints and SimPoint

A checkpoint saves a program's whole architectural state: registers, memory, the heap and `mmap` layout, open files, signal state, standard input, the output so far and the program's clock. `simpipe checkpoint` runs the program functionally to an instruction count, or to its region-of-interest marker, and writes the state to a file. Any configuration can then continue from it, as often as you like, without executing the start of the program again:

```shell
simpipe checkpoint examples/bin/riscv/coremark --at 2000000 -o coremark-2M.ckpt
simpipe run coremark-2M.ckpt -p inorder-scalar --warmup 100000 --max-insts 500000 -q
simpipe run --restore coremark-2M.ckpt -p ooo-large --warmup 100000 --max-insts 500000 -q
```

Caches and predictors are not part of the state: they start cold after a restore, so warm them with `--warmup`. A restored run continues exactly where the checkpoint was taken: run to the end, it prints the same output, exits with the same code and executes the same total number of instructions as a run that was never interrupted. `--at` takes several positions (`--at 1000000,roi` with `-o ckpt-{at}.ckpt`), and the restored program keeps its own arguments, environment, standard input and files. RISC-V vector registers are saved too, so restore with the vector length the checkpoint was taken with (`simpipe checkpoint --vlen BITS`, default 128, and `-s vector.vlen=BITS`); another one is refused. The same holds for the cache-block size of the Zicbo instructions (`--line-bytes`, default 64, and `mem.l1d.line_bytes`). Program arguments cannot be given to a restored program either. A checkpoint holds one single-threaded process without a GPU: a multithreaded process, or one with an attached GPU (`--gpu-preset`), cannot be saved. The format is described in [`checkpoint/mod.rs`](https://github.com/leondavi/simpipe/blob/master/src_rs/simpipe-core/src/checkpoint/mod.rs); a file from another format version is rejected with a clear message.

[SimPoint](https://cseweb.ucsd.edu/~calder/simpoint/) picks a few representative intervals of a long program and weights them, so that simulating them in detail estimates the whole program's CPI. simpipe covers every step except the clustering, which the SimPoint tool does:

```shell
# 1. Basic-block vectors, one line per 10 million instructions (.bb format)
simpipe exec prog --bbv prog.bb --bbv-interval 10000000
# 2. Clustering with the SimPoint tool
simpoint -loadFVFile prog.bb -maxK 10 -saveSimpoints prog.simpoints -saveSimpointWeights prog.weights
# 3. One checkpoint per simulation point, 1 million instructions before it for warm-up
simpipe checkpoint prog --simpoints prog.simpoints --weights prog.weights --interval 10000000 --warmup 1000000 -o points
# 4. Simulate the points under any configuration and combine them
simpipe simpoint points -p ooo-large
```

Step 4 restores each checkpoint, warms caches and predictors for the warm-up instructions, simulates one interval in detail and prints each point's CPI and the weighted CPI and IPC (`--json FILE` saves them; the points run in parallel, with identical results). Repeat it for every configuration you compare.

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

A program can read files from the host when you list them on the command line. `--file GUEST=HOST` makes one host file appear at a guest path; `--mount GUEST=HOST` makes every file under a host directory, recursively, appear under a guest directory. Both can be repeated, and both work with `simpipe run`, `simpipe exec` and `simpipe sweep`. simpipe reads the files once, before the run starts, so a run does not depend on later changes on the host and stays deterministic.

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

### Writing files

Programs can also create, write, append to, truncate, rename and delete files, and make and remove directories, anywhere except `/dev`. All of it happens in memory, in a file system that starts with the `--file` and `--mount` files: the host is never touched during the run. A changed input file gets its own copy; the host file stays as it was, and so does the input's SHA-256 recorded in the results. Errors follow Linux (`ENOENT`, `EEXIST`, `EISDIR`, `ENOTDIR`, `ENOTEMPTY`, `EACCES`, `EXDEV` for a rename into or out of `/dev`, `EBADF` for writing a descriptor opened read-only, ...); a file deleted while open stays usable through its descriptors; duplicated descriptors share their file offset. Like everything else this is deterministic: timestamps are fixed, directories list in name order, and inode numbers depend only on the paths and the order of operations.

To keep what the program wrote, give `--out-dir DIR`. After the run, every file the program created or changed is written under `DIR` at its guest path (`/out/result.txt` becomes `DIR/out/result.txt`); deleted files and unchanged inputs are not written. The report mentions how many files were written.

```shell
simpipe run prog --file /in/data.txt=data.txt --out-dir results -- /in/data.txt /out/result.txt
```

Each hardware thread runs its own copy of the program, with its own file system; `--out-dir` writes the files of thread 0 of core 0. The threads of a multithreaded process (`--multithreaded`, `sim.multithreaded`) share one file system and their open file descriptions (offsets), and `--out-dir` writes the process's files. With `simpipe sweep`, each run writes to its own subdirectory, `DIR/0`, `DIR/1`, ..., numbered like the CSV rows. simpipe refuses to write a file whose path would leave `DIR` (for example through a symbolic link inside it).

In Python, `sim.written_files()` returns `{guest path: bytes}` after a run, `sim.write_files(dir)` writes them like `--out-dir`, and `sp.run`, `sp.execute` and `sp.sweep` take `out_dir=`.

A file mapping (`mmap`) is a private copy of the file at the time of the call; a shared writable mapping of a file fails with `ENODEV`, so write files with `write`. Hard and symbolic links are not supported.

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

## Time

Programs see the simulated time of the configuration they run on: cycle counters (`rdcycle`, `rdtsc`) count core cycles, and `clock_gettime`, `gettimeofday` and the RISC-V `time` counter count simulated nanoseconds at `freq_ghz`. CoreMark run on `inorder-scalar` and on `ooo-large` reports two different scores, each matching the simulated cycles. A purely functional run (`simpipe exec`) counts one nanosecond per instruction. The [determinism notes](accuracy.html#determinism) give the exact rules.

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

To run one **multithreaded** program instead, whose threads share its memory, add `--multithreaded`: `simpipe run mt-psum -s cores=4 --multithreaded`. The cores' caches are then kept coherent. See [Multithreaded programs](multicore.html).

## Legacy gem5 traces

The original simpipe (v1) replayed instruction traces recorded with gem5. They still work and replay on the in-order core with the `simpipe-mt` preset by default:

```shell
simpipe trace data/histtab_tid_0_ctr_0.csv
simpipe trace path/to/trace-directory/      # histtab_tid_*.csv, one file per thread
```

From Python, `simpipe.legacy` maps the v1 parameter names onto the new engine; see the [Python guide](python.html#legacy-v1-api).

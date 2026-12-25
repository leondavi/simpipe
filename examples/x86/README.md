# x86-64 example programs

These small C programs exercise and validate simpipe's x86-64 frontend
(`src_rs/simpipe-core/src/isa/x86`). Each one stresses a different part of
the ISA and prints a known answer, so a wrong instruction shows up at once.
They are also a good template if you want to write your own freestanding
x86-64 tests.

| Program    | What it stresses                                     | Expected output                          |
|------------|------------------------------------------------------|------------------------------------------|
| `fib.c`    | deep recursion: call/ret, push/pop, the RAS          | `fib(25)=75025`                          |
| `sort.c`   | quicksort: data-dependent branches and loads         | `sorted ok checksum=76820064`            |
| `matmul.c` | double-precision SSE2 arithmetic, strided loads      | `matmul trace=3875.500000`               |
| `crc.c`    | table-driven CRC-32: byte loads, shifts, xor chains  | `crc32=9f2ba2f0`                         |
| `hello.c`  | regular hosted program, static musl libc + `printf`  | `Hello from x86-64 on simpipe! 42 0x2a`  |

`fib`, `sort`, `matmul` and `crc` are freestanding: they need no libc. They
include `sp_sys.h`, a tiny runtime that provides `_start`, `memset` and
`memcpy` and makes raw Linux system calls for output. `hello.c` is a normal
C program linked statically against musl.

For larger x86-64 programs, the prebuilt benchmarks in
[`../bin/x86`](../bin/x86) (CoreMark, Dhrystone, Embench, the `mem-*`,
`loop-*`, `mt-*`, `omp-*` and `par-*` programs) run by name, for example
`simpipe run x86/coremark`.

## Building

You need a C compiler that can target `x86_64-linux` and produce static ELF
files. [Zig](https://ziglang.org) is the easiest option on any host,
including macOS on Apple silicon: it ships clang, lld and musl for every
target. One way to get it is `pip install ziglang`, which provides
`python -m ziglang cc`.

```sh
./build.sh                        # uses `zig cc`
CC="python -m ziglang cc" ./build.sh
```

The programs land in `build/`; run one with
`simpipe run examples/x86/build/sort`. On an x86-64 Linux host with a musl
toolchain, use the equivalent `musl-gcc -static ...` or
`clang --target=x86_64-linux-musl -static ...` command lines from
`build.sh`.

To get reference output, compile the freestanding programs natively with
`-DHOST`. The runtime header then switches to stdio:

```sh
cc -O2 -DHOST -o /tmp/sort_host sort.c && /tmp/sort_host
```

## Running the frontend tests against them

```sh
SIMPIPE_X86_ELF_DIR=examples/x86/build \
  cargo test -p simpipe-core --release x86 -- --include-ignored --nocapture
```

`compiled_examples` runs every program functionally and checks its output
and exit code. `sweep_unsupported` decodes the binaries' text in a linear
sweep and lists any encodings the decoder does not support yet, which is
useful when you add new programs.

## Notes

* Relocatable objects (`clang -c --target=x86_64-linux`) load directly,
  with no linker, as long as they are self-contained. Their entry point is
  `_start` or `main`; when it is `main`, returning from it exits the program
  with `main`'s return value.
* The frontend covers the 64-bit integer ISA, SSE/SSE2 (with every MXCSR
  mode), the x87 FPU and string instructions. musl's `printf("%f")`,
  `strtod` and C++ stream formatting use x87 `long double` arithmetic and
  run exactly. The x87 transcendentals (`fsin`, `fyl2x`, `f2xm1`...), MMX,
  AVX and system instructions are reported as `Unsupported`; musl's
  `long double` math functions `expl`, `logl`, `powl` and the like use
  those transcendentals.

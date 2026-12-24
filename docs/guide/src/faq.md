---
title: FAQ and troubleshooting
description: Answers to common simpipe questions and fixes for common errors - dynamically linked binaries, unsupported instructions, macOS clang, GUI build dependencies on Linux, building the Python package with maturin, slow runs and more.
lede: Short answers to the questions that come up most often, and fixes for the errors you are most likely to meet. If your problem is not here, please open an issue on GitHub with the command you ran and its output.
---

## Programs that will not run

### My binary fails to load or crashes immediately

simpipe runs **statically linked** Linux executables only: there is no dynamic loader. A binary built with a default `gcc` or `clang` command line is dynamically linked against the system C library and fails at load time or within its first instructions. Rebuild it with `-static`:

```shell
python3 -m ziglang cc -target riscv64-linux-musl -static -O2 -o prog prog.c -lm
python3 -m ziglang cc -target x86_64-linux-musl  -static -O2 -o prog prog.c -lm
```

You can check a binary with `file prog`: it should say *statically linked* (or *static-pie linked*). Executables for macOS or Windows cannot run at all: simpipe emulates Linux.

### "load error: ... unrecognized binary format"

The file is not an ELF executable, RISC-V assembly, an x86-64 object or a gem5 trace. A common cause is a binary compiled for the host (a macOS Mach-O file, for example). Cross-compile for `riscv64-linux-musl` or `x86_64-linux-musl` as shown above.

### "relocatable RISC-V objects are not supported"

Link the object into a static executable first. x86-64 relocatable objects (`.o`) can be loaded directly if they are self-contained.

### "unsupported ... at pc 0x..." or "illegal instruction 0x... at pc 0x..."

The program uses an instruction simpipe does not implement.

- **x86-64:** AVX/VEX, SSE3 and later, MMX and the x87 transcendental instructions (`fsin`, `fyl2x`, `f2xm1` and others) are not supported; the rest of the x87 FPU, including `long double` arithmetic, works. Compile for the baseline x86-64 ISA, for example `-march=x86-64 -mno-avx`, and avoid `long double` math functions such as `expl`, `logl` and `powl`.
- **RISC-V:** simpipe implements RV64GC with the vector extension (V 1.0, VLEN set by `vector.vlen`) and Zba, Zbb, Zbs, Zbc, Zicond, Zfh, Zvfh, Zicbom, Zicboz, Zicbop, Zihintpause and Zcb (see [RISC-V extensions and vectors](running-programs.html#risc-v-extensions-and-vectors)). Other extensions (for example the scalar and vector cryptography extensions) are not supported; zig's default `riscv64-linux-musl` target produces compatible code.

`simpipe disasm prog --addr 0x...` shows the instructions around the reported PC.

### My program reads garbage or runs out of memory, but no error is reported

By default a load from memory the program never mapped, such as through a null pointer, reads zero instead of crashing. Run with `-s sim.strict_memory=true` to stop at the first such access, with its pc and address (`memory fault: access to unmapped address 0x8 at pc 0x10004`), and look up the pc with `simpipe disasm prog --addr 0x10004`. A program that allocates without bound is stopped once it has written 8 GiB (`guest memory limit of 8192 MiB exceeded`); raise the limit with `-s sim.max_guest_mem_mb=N`. See [memory protection](running-programs.html#memory-protection).

### "deadlock: no instruction committed for 1000000 cycles"

The timing model stopped making progress, which should not happen with a valid configuration. Check for extreme parameter values first (for example a functional-unit pool with `count = 0`). If it happens with a preset, please report it with the command line. `sim.deadlock_cycles` sets the threshold.

### The program's output is missing

`-q` hides the program output. Add `--echo` (`simpipe run prog -q --echo`), or drop `-q`. Program output goes to stdout and the report to stderr, so redirecting one does not hide the other.

### Can my program read files?

Yes, the files you list. `--file GUEST=HOST` makes one host file visible at a guest path and `--mount GUEST=HOST` a whole directory (Python: `files=`). simpipe reads them once, before the run, so every run stays bit-for-bit reproducible; the time a program reads is simulated (see [determinism](accuracy.html#determinism)). `/dev/null`, `/dev/zero` and a deterministic `/dev/urandom` are always available, and `--stdin FILE` supplies standard input. Programs can also create, change and delete files, in memory only; `--out-dir DIR` (Python: `sim.written_files()`, `out_dir=`) saves what they wrote after the run. See [guest files](running-programs.html#guest-files).

### Does simpipe run multithreaded (pthreads) programs?

Yes. Add `--multithreaded` (`sim.multithreaded`): a statically linked pthreads program then runs as one process whose `clone` threads share its memory and run on every core and hardware thread, with coherent caches (MESI or MOESI) and an optional on-chip interconnect, for example `simpipe run mt-psum -s cores=4 --multithreaded`. Creating processes (`fork`) is not supported. Without the switch, each core and each hardware thread runs its own copy of the program and nothing is shared, which suits multi-programmed workloads. See [Multithreaded programs](multicore.html).

## Toolchains

### macOS clang cannot compile for RISC-V or produce SPIR-V

Apple's `clang` has neither a RISC-V backend that can link Linux executables nor a SPIR-V target. Install zig, which bundles a complete clang for every target:

```shell
pip install ziglang
python3 -m ziglang cc -target riscv64-linux-musl -static -O2 -o prog prog.c
```

For OpenCL kernels simpipe uses `python3 -m ziglang clang` automatically. See [OpenCL setup](opencl.html#setup).

### "no compiler for OpenCL C to SPIR-V was found"

Install one with `pip install ziglang`, or point `SIMPIPE_CLANG` at a clang that has the SPIR-V target: `export SIMPIPE_CLANG=/path/to/clang`. Precompiled `.spv` files need no compiler.

## Building simpipe

### The GUI does not build on Linux

The desktop app needs the X11/Wayland keyboard and GTK development packages. On Debian or Ubuntu:

```shell
sudo apt-get install -y libxkbcommon-dev libgtk-3-dev
cargo build --release -p simpipe-ui
```

Fedora uses `libxkbcommon-devel gtk3-devel`. The CLI and the Python package do not need these libraries.

### Building the Python package with maturin

```shell
python3 -m venv .venv && source .venv/bin/activate
pip install maturin
maturin develop
```

- `maturin develop` installs into the **active virtual environment**; it refuses to run without one (or a conda environment). Activate one first.
- Rust must be installed (`rustup`), because maturin compiles the engine.
- Plain `maturin develop` (and `maturin build`) already builds the engine optimized, with the `release-py` profile set in `pyproject.toml`; `--release` is not needed. Only an explicit debug build (`--profile dev`) simulates many times slower.
- `ImportError: ... mis-aligned LINKEDIT string pool` on macOS means the extension was stripped, which corrupts it with some toolchains. simpipe 0.1.1 and older did this with `maturin develop --release`; build with plain `maturin develop`, or update simpipe.
- After pulling new changes, run `maturin develop` again.
- `ModuleNotFoundError: No module named 'simpipe._core'` means the extension was not built into the Python you are running: check `which python` inside the venv.

### "error: rustc 1.xx is not supported"

simpipe needs Rust 1.87 or newer, and the desktop app 1.96 or newer: `rustup update`.

## Results

### Why does CoreMark print "ERROR! Must execute for at least 10 secs"?

CoreMark refuses to report an official score for short runs. The bundled build runs 10 iterations to keep detailed simulation fast. The run is correct when the CRCs match the reference values; see the [quick start](quick-start.html#3-run-your-first-benchmark).

### Why does my simulation take so long?

Detailed simulation of programs that miss in the caches most of the time is much slower than compute-bound code, because every miss is modelled cycle by cycle. Options:

- `--max-insts N` to stop early, `--fast-forward` and `--warmup` to pick a region;
- region-of-interest markers with `-s sim.roi_only=true`;
- `--sample UNIT:INTERVAL` for statistical sampling of long runs;
- `simpipe exec` to check functional behaviour first (tens of MIPS or more).

### Why is the L2 or L3 miss rate so high when performance is fine?

Lower cache levels only see the misses of the levels above them. Look at MPKI (misses per thousand instructions) first. See [miss rate and MPKI](results.html#miss-rate-and-mpki).

### Are simpipe's numbers the same as on real hardware?

The presets resemble classes of real cores (for example `ooo-medium` is a 4-wide out-of-order machine of the mobile performance class), but they are not models of specific products, and a few effects are simplified (see the [limitations](accuracy.html#limitations)). simpipe is designed for *relative* comparisons: change one parameter and measure the effect. For absolute calibration against a particular chip, tune the configuration against measurements.

### Why do two configurations commit exactly the same number of instructions?

Because simpipe is functional-first: the program executes exactly, independent of the timing model. This is a feature: every difference in cycles is caused by the machine.

## GPU

### "out-of-bounds global access at 0x... [WG (x,y,z) thread t]"

A thread accessed memory outside every allocated buffer. Buffers are separated by unmapped guard bytes, so running just past the end of one buffer is reported here too instead of silently writing into the next. Check the bounds test against `n` and the buffer sizes on the command line. The message names the kernel line, the Work-Group (WG) and the thread. An access past the end of the WG's local memory (the kernel's `.shared` size) is reported the same way, as an `out-of-bounds local-memory access`.

### My kernel parameters arrive in the wrong order

On the command line, all `--buffer` parameters come first, then all `--scalar` parameters. Order your kernel's parameters the same way, or launch from Python, where arguments are passed in any order.

### A float scalar arrives as an integer

`--scalar 2` is a `u32`; write `--scalar 2.0` for an `f32`.

## Everything else

### Which platforms are supported?

Linux, macOS and Windows: anywhere a current Rust runs (1.87 or newer; 1.96 for the desktop app), and CI tests every change on all three. Each release has installers for macOS (`.dmg`, `.pkg`), Debian and Ubuntu (`.deb`) and Windows on x86-64 (a `.zip`, which `install.ps1` installs), and Python wheels for Linux, macOS and Windows. On other systems, build from source. The prebuilt benchmark binaries are Linux executables, which simpipe runs on any host.

### Which version am I running?

`simpipe --version` prints the version, followed by the source revision when simpipe was built from a git checkout other than a release tag: `simpipe 0.1.4` is the release, `simpipe 0.1.4 (414d517)` a later revision, and `-dirty` marks uncommitted changes. Results record the full revision in `meta.git_hash`. In Python, `simpipe.__version__` is the package version.

### How do I cite simpipe?

See [citing and credits](cite.html).

### How can I contribute?

Issues and pull requests are welcome: new predictors, prefetchers, ISA extensions, GPU features, validation tests and teaching material. Please run `cargo fmt`, `cargo clippy --workspace -- -D warnings` and the test suites before submitting. Every page of these docs has an "Edit this page on GitHub" link at the bottom.

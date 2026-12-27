---
title: FAQ and troubleshooting
description: Answers to common simpipe questions and fixes for common errors - installing and updating, dynamically linked binaries, unsupported instructions, multithreaded and OpenMP programs, GPU barriers, macOS clang, building from source, slow runs and more.
lede: Short answers to the questions that come up most often, and fixes for the errors you're most likely to meet. If your problem isn't here, please open an issue on GitHub with the command you ran and its output.
---

Skim the headings, or search the page for the exact error message you saw. Most answers take a sentence or two and link to the page that goes deeper.

## Installing and updating

### How do I install simpipe?

One command. On macOS or Linux:

```shell
curl -fsSL https://github.com/leondavi/simpipe/releases/latest/download/install.sh | sh
```

On Windows (x86-64), in PowerShell:

```powershell
irm https://github.com/leondavi/simpipe/releases/latest/download/install.ps1 | iex
```

The script picks the right package for your system: `simpipe.app` and the `simpipe` command on macOS, the `.deb` through apt on Debian and Ubuntu, the portable tarball on other Linux distributions, and a per-user install with a Start menu entry on Windows (no administrator rights needed). When it's done, check it with `simpipe --version`.

On Windows you can also download the setup program from the [latest release](https://github.com/leondavi/simpipe/releases/latest) and double-click it; the [quick start](quick-start.html#the-windows-setup-program) walks you through its few pages. The [quick start](quick-start.html#1-install-simpipe) also lists what goes where. The scripts are short enough to read before you run them: [install.sh](https://github.com/leondavi/simpipe/blob/master/scripts/install.sh) and [install.ps1](https://github.com/leondavi/simpipe/blob/master/scripts/install.ps1).

### Do I need Python?

No. The command line and the desktop app are self-contained programs, and the bundled benchmarks are prebuilt, so `simpipe run coremark` works on a machine without Python. You need Python only for:

- the Python package (`pip install simpipe`, see the [Python guide](python.html#installing));
- running [hardware components written in Python](python-components.html) from the command line or the app ([Python mode](python-mode.html), which stays off unless you turn it on);
- if you want it, the easiest way to get a cross compiler (`pip install ziglang`, see [Toolchains](#toolchains)).

### Can I install a particular version, or into another folder?

Yes, with environment variables read by the script. Set them for `sh` (or in the PowerShell session), not for `curl`:

```shell
curl -fsSL https://github.com/leondavi/simpipe/releases/latest/download/install.sh | SIMPIPE_VERSION=0.1.4 sh
curl -fsSL https://github.com/leondavi/simpipe/releases/latest/download/install.sh | SIMPIPE_PREFIX=$HOME/tools sh
```

| Variable | Where | Effect |
|---|---|---|
| `SIMPIPE_VERSION` | all | Install this version instead of the latest |
| `SIMPIPE_PREFIX` | Linux | Unpack the portable tarball into this folder (also on Debian and Ubuntu, instead of the `.deb`) |
| `SIMPIPE_APP_DIR`, `SIMPIPE_BIN_DIR` | macOS | Where to put `simpipe.app`, and where to link the `simpipe` command |
| `SIMPIPE_INSTALL_DIR` | Windows | Install here instead of `%LOCALAPPDATA%\simpipe` (or, with the setup program, `%LOCALAPPDATA%\Programs\simpipe`) |
| `SIMPIPE_NO_MODIFY_PATH` | Windows | Set to 1 to leave your user PATH alone |
| `SIMPIPE_WITH_PYTHON` | all | Set to 1 to set up [Python mode](python-mode.html) after installing (the same as `--with-python`, or `-WithPython` in PowerShell) |
| `SIMPIPE_WITH_TORCH` | all | Set to 1 to add PyTorch to Python mode (`--torch`, `-Torch`) |
| `SIMPIPE_WITH_OPENCL` | all | Set to 1 to set up [OpenCL support](opencl.html#setup) after installing, the compiler for OpenCL C kernels (`--with-opencl`, `-WithOpenCL`) |
| `SIMPIPE_USE_SETUP` | Windows | Set to 1 to install with the setup program, so that simpipe is listed in Settings › Apps. Once simpipe is installed with the setup program, the script keeps using it |

In PowerShell, set them before the command, for example `$env:SIMPIPE_USE_SETUP=1; irm https://github.com/leondavi/simpipe/releases/latest/download/install.ps1 | iex`.

With the setup program, `SIMPIPE_INSTALL_DIR` becomes its `/DIR` option and `SIMPIPE_NO_MODIFY_PATH` turns off its PATH task. A script install in `%LOCALAPPDATA%\simpipe` is removed first, so only one simpipe stays on your PATH.

### "simpipe: command not found" after installing

The command went into a folder that isn't on your PATH yet, usually `~/.local/bin` (Linux without root, or macOS when `/usr/local/bin` wasn't writable and no password was given). When this happens, the installer prints the exact line to add to your shell's startup file; run it, or open a new terminal. On Windows, the installer adds its folder to your user PATH and to the PowerShell window it ran in; terminals that were already open elsewhere need to be reopened.

### How do I update or uninstall simpipe?

To update, run the same one-line command again: it installs the latest release over the old one. If you used the setup program, run the newer setup program (or the one-line command, which then updates through the setup program). It replaces the old version in place and keeps your folder and choices.

To uninstall:

- **Debian and Ubuntu:** `sudo apt remove simpipe`.
- **Other Linux:** the installer prints the `rm` command for its prefix at the end of the install, or run it again with `--uninstall` (`curl -fsSL .../install.sh | sh -s -- --uninstall`), which also works on macOS and removes the Python environment of Python mode.
- **macOS:** delete `simpipe.app` from Applications and the `simpipe` link (`/usr/local/bin/simpipe` or `~/.local/bin/simpipe`).
- **Windows, installed with the setup program:** Settings › Apps › Installed apps › simpipe › **Uninstall**. That removes the files, the shortcuts and the PATH entry, and nothing else. From a script: `& "$env:LOCALAPPDATA\Programs\simpipe\unins000.exe" /VERYSILENT` (or `C:\Program Files\simpipe\unins000.exe` for an all-users install, from an administrator prompt).
- **Windows, installed with the script:** run `uninstall.ps1` in the install folder: `powershell -ExecutionPolicy Bypass -File "$env:LOCALAPPDATA\simpipe\uninstall.ps1"`.

### How do I remove Python mode?

Run `simpipe python disable --remove`, or turn off the *Python components* switch in the app's Settings and choose to remove the environment. `install.sh --uninstall` and the Windows `uninstall.ps1` remove it along with simpipe. Your saved architectures stay where they are (`simpipe arch path`).

## Programs that will not run

### My binary fails to load or crashes immediately

simpipe runs **statically linked** Linux executables only, because there's no dynamic loader. A binary built with a default `gcc` or `clang` command line is dynamically linked against the system C library and fails at load time or within its first instructions. Rebuild it with `-static`:

```shell
python3 -m ziglang cc -target riscv64-linux-musl -static -O2 -o prog prog.c -lm
python3 -m ziglang cc -target x86_64-linux-musl  -static -O2 -o prog prog.c -lm
```

You can check a binary with `file prog`: it should say *statically linked* (or *static-pie linked*). Executables for macOS or Windows can't run at all, because simpipe emulates Linux.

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

By default, a load from memory the program never mapped, such as through a null pointer, reads zero instead of crashing. Run with `-s sim.strict_memory=true` to stop at the first such access, with its PC and address (`memory fault: access to unmapped address 0x8 at pc 0x10004`). Then look up the PC with `simpipe disasm prog --addr 0x10004`.

A program that allocates without bound is stopped once it has written 8 GiB (`guest memory limit of 8192 MiB exceeded`); raise the limit with `-s sim.max_guest_mem_mb=N`. See [memory protection](running-programs.html#memory-protection).

### "deadlock: no instruction committed for 1000000 cycles"

The timing model stopped making progress, which shouldn't happen with a valid configuration. Check for extreme parameter values first (for example a functional-unit pool with `count = 0`). If it happens with a preset, please report it with the command line. `sim.deadlock_cycles` sets the threshold.

### The program's output is missing

`-q` hides the program output. Add `--echo` (`simpipe run prog -q --echo`), or drop `-q`. Program output goes to stdout and the report to stderr, so redirecting one doesn't hide the other.

### Can my program read files?

Yes, the files you list. `--file GUEST=HOST` makes one host file visible at a guest path, and `--mount GUEST=HOST` a whole directory (Python: `files=`). simpipe reads them once, before the run, so every run stays bit-for-bit reproducible; the time a program reads is simulated too (see [determinism](accuracy.html#determinism)).

`/dev/null`, `/dev/zero` and a deterministic `/dev/urandom` are always available, and `--stdin FILE` supplies standard input. Programs can also create, change and delete files, in memory only. `--out-dir DIR` (Python: `sim.written_files()`, `out_dir=`) saves what they wrote after the run. See [guest files](running-programs.html#guest-files).

### Where does the app keep the programs I imported, and how do I remove one?

Programs saved with **Save to Your programs** in the import wizard are JSON files (`<name>.simpipe.json`) in the `programs` folder of the simpipe home, with a copy of each program file up to 64 MiB. That folder is:

- `~/Library/Application Support/simpipe/programs` on macOS;
- `~/.local/share/simpipe/programs` on Linux;
- `%APPDATA%\simpipe\programs` on Windows.

They appear under **Your programs** in the **Program** menu; right-click one to edit its description or remove it. Removing it deletes the JSON file and the copy, never the file you imported. See [Describe and save your program](gui.html#your-programs).

## Multithreaded programs

### Does simpipe run multithreaded (pthreads) programs?

Yes. Add `--multithreaded` (`sim.multithreaded`) and a statically linked pthreads program runs as one process: its threads share memory and run on every core and hardware thread, with coherent caches (MESI or MOESI) and an optional on-chip interconnect.

```shell
simpipe run mt-psum -s cores=4 --multithreaded
```

Without the switch, each core and each hardware thread runs its own copy of the program and nothing is shared, which suits multi-programmed workloads. Creating processes (`fork`) isn't supported. See [Multithreaded programs](multicore.html).

### And OpenMP?

Yes, with either runtime, GCC's libgomp or LLVM's libomp, as long as the program is statically linked. The team size follows the number of simulated hardware contexts, and `--env OMP_NUM_THREADS=N` (or `OMP_PROC_BIND`, `OMP_PLACES`) works as usual.

simpipe doesn't bundle OpenMP programs: a static OpenMP program carries its runtime and C library (libgomp, GPL with the runtime library exception, or libomp, Apache-2.0, plus glibc, LGPL), and every bundled program links only the MIT-licensed musl. Instead, `examples/multicore/build_openmp.sh` (Docker) builds the example kernels `omp-kernels` (libgomp) and `omp-kernels-llvm` (libomp) into `examples/multicore/build/`:

```shell
examples/multicore/build_openmp.sh
simpipe run examples/multicore/build/riscv/omp-kernels -s cores=4 --multithreaded -- parfor
```

```output
parfor     threads 4 elements 32768 team 4 workers 4 ok
```

Both runtimes spin for a while before they put a waiting thread to sleep, and those spins count as simulated instructions. See [OpenMP](multicore.html#openmp).

### My program sleeps or uses timed waits, and now takes many more cycles

That is the simulated clock doing its job. Timed waits (`pthread_cond_timedwait`, `pthread_mutex_timedlock`, `sem_timedwait`, futex timeouts) and sleeps (`nanosleep`, `usleep`) last as long as they would on a real machine: a 1 ms sleep at 3 GHz is 3,000,000 cycles, during which the other threads keep running. Earlier versions let a timed wait expire only when every thread was blocked, so such programs looked faster than they were. If a sleep is not part of what you want to measure, shorten it in the program, or measure a [region of interest](running-programs.html#region-of-interest).

### "deadlock: every live thread is blocked"

Every thread of the process is waiting and none of them can ever wake up: no other thread is left to wake it, and no timeout is pending. The message lists each thread and what it waits for, a futex address or the thread it joins:

```output
simpipe: deadlock: every live thread is blocked (thread 1000 on futex 0x11000) (thread 0, after 6 instructions, pc 0x0)
```

This is almost always a bug in the program (a lost wake-up, a lock taken twice). On a real machine the same program would hang; simpipe stops at once instead.

### How do I see what each core and thread did?

`--cores-report` lists every core and every thread in the report's multicore section, even on large machines, and then prints a table of the cores and threads at the end of the run (the same data as the GUI's **Cores** tab):

```shell
simpipe run mt-psum -s cores=2 --multithreaded -q --cores-report
```

```output
ooo-medium: cycles=1181567 insts=4203390 ipc=3.5575 kips=3317
--- multicore: 2 cores x 1 hardware thread, 3 software threads (2 created) on 2 contexts
  scheduling: switches 5  preemptions 2  migrations 2  futex waits 1  wakeups 1
  core     IPC         insts   share  L1D miss  coh. misses
     0   1.779       2101580   50.0%    60.94%            5
     1   1.779       2101810   50.0%    61.11%            8
  2 busy cores: IPC min 1.779 mean 1.779 max 1.779  load imbalance (max/mean insts) 1.00
  thread         insts   share     IPC  cores         disp   migr   waits     run   ready   preem   futex    join   sleep      os
    1000          7475    0.2%   0.333  0,1              2      1       1    1.9%    0.0%    0.0%   98.1%    0.0%    0.0%    0.0%
    1001       2097527   49.9%   1.806  1,0              2      1       0  100.0%    0.0%    0.0%    0.0%    0.0%    0.0%    0.0%
    1002       2098388   49.9%   1.810  0                2      0       0   99.9%    0.1%    0.0%    0.0%    0.0%    0.0%    0.0%
Cores at cycle 1181567 (riscv ooo, 2 cores, multithreaded)
  core         insts     ipc   br mpki   l1d mr     energy  stall            hardware threads
     0       2101580   1.779      0.08   60.94%   0.295 mJ  Done             exited
     1       2101810   1.779      0.10   61.11%   0.295 mJ  Done             exited
Threads: 3 (0 running, 0 ready, 0 blocked, 3 exited); 5 context switches, 2 migrations, 1 futex waits
  tid   1000  exited    last core 1           7475 insts  pc 0x1004376
  tid   1001  exited    last core 0        2097527 insts  pc 0x0
  tid   1002  exited    last core 0        2098388 insts  pc 0x0
```

To watch it live, open the program in the desktop app and use the [Cores tab](gui.html#cores-and-threads). From Python, `Simulator.cores()` and `Simulator.thread_snapshot()` read the same state between steps, and `Stats.threads_table()` gives the per-thread statistics afterwards.

## Toolchains

### macOS clang cannot compile for RISC-V or produce SPIR-V

Apple's `clang` has neither a RISC-V backend that can link Linux executables nor a SPIR-V target. Install zig, which bundles a complete clang for every target:

```shell
pip install ziglang
python3 -m ziglang cc -target riscv64-linux-musl -static -O2 -o prog prog.c
```

For OpenCL kernels simpipe uses `python3 -m ziglang clang` automatically, or sets up its own with `simpipe opencl enable`. See [OpenCL setup](opencl.html#setup).

### "no compiler for OpenCL C to SPIR-V was found"

Run `simpipe opencl enable` (or, in the app, choose **Install OpenCL support** on the sheet, or turn on **Settings > OpenCL support**): simpipe sets up the open-source `ziglang` compiler in a private environment after asking. To do it yourself, install `ziglang==0.17.1` in a virtual environment and run `simpipe opencl enable --use` with its folder, or point `SIMPIPE_CLANG` at a clang that has the SPIR-V target: `export SIMPIPE_CLANG=/path/to/clang`. Precompiled `.spv` files need no compiler. [OpenCL setup](opencl.html#setup) has the details.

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

CoreMark refuses to report an official score for short runs, and the bundled build runs only 10 iterations to keep detailed simulation fast. The message is expected: the run is correct when the CRCs match the reference values. See the [quick start](quick-start.html#3-run-your-first-benchmark).

### Why does my simulation take so long?

Programs that miss in the caches most of the time simulate much more slowly than compute-bound code, because every miss is modelled cycle by cycle. A machine with many cores also costs host time for every core it simulates. Here are a few ways to spend less time:

- `--max-insts N` stops early, and `--fast-forward` with `--warmup` picks a region;
- region-of-interest markers with `-s sim.roi_only=true` simulate only the part you care about (single-process runs; in a multithreaded run the markers still measure the region, but the whole program is simulated);
- `--sample UNIT:INTERVAL` estimates long runs by statistical sampling;
- `simpipe exec` checks functional behaviour first, at tens of MIPS or more.

The [speed figures](accuracy.html#speed) tell you what to expect.

### Why is the L2 or L3 miss rate so high when performance is fine?

Lower cache levels only see the misses of the levels above them, so their miss rate is naturally high. Look at MPKI (misses per thousand instructions) first. See [miss rate and MPKI](results.html#miss-rate-and-mpki).

### Are simpipe's numbers the same as on real hardware?

Not exactly, and they aren't meant to be. The presets resemble classes of cores (for example, `ooo-medium` is a 4-wide out-of-order machine of the mobile performance class), but they don't model specific products, and a few effects are simplified (see the [limitations](accuracy.html#limitations)). simpipe is built for *relative* comparisons: change one parameter and measure the effect. For absolute numbers on a particular chip, tune the configuration against measurements of it.

### Why do two configurations commit exactly the same number of instructions?

Because simpipe is functional-first: the program executes exactly, independent of the timing model. That's a feature, since every difference in cycles is then caused by the machine.

The exceptions are programs whose control flow depends on timing. One example is a program that reads the time and loops until some has passed. Another is a multithreaded program on several cores, where the timing decides how the threads interleave, and so how long a spin loop or a lock attempt runs.

## GPU

### "out-of-bounds global access at 0x... [WG (x,y,z) thread t]"

A thread accessed memory outside every allocated buffer. Buffers are separated by unmapped guard bytes, so running just past the end of one buffer is reported here too, instead of silently writing into the next. Check the bounds test against `n` and the buffer sizes on the command line. The message names the kernel line, the Work-Group (WG) and the thread to help you find it. An access past the end of the WG's local memory (the kernel's `.local` size) is reported the same way, as an `out-of-bounds local-memory access`.

### My kernel parameters arrive in the wrong order

On the command line, all `--buffer` parameters come first, then all `--scalar` parameters. Order your kernel's parameters the same way, or launch from Python, where you can pass arguments in any order.

### A float scalar arrives as an integer

`--scalar 2` is a `u32`; write `--scalar 2.0` for an `f32`.

### "kernel ... deadlocked: SGs wait at synchronization points that can never complete"

Some SGs (Sub-Groups) of a WG wait at a barrier that the others never reach, typically because the barrier sits inside a branch that not every SG takes. The message names the WG, each barrier with its line, how many SGs it waits for and which ones arrived, so you can see which path skipped it. Move the barrier to where every SG passes. [When a barrier never completes](gpu-simt.html#when-a-barrier-never-completes) walks through an example.

### "`barrier.wait` cannot be guarded"

A barrier with a predicate (`@p0 barrier.wait 0`) would be ambiguous: every SG that reaches a barrier takes part in it, whatever its predicate. The assembler rejects it:

```output
simpipe: assembler error: line 4: `barrier.wait` cannot be guarded: every SG that reaches a barrier takes part in it whatever its predicate; branch around the barrier instead
```

Branch around the barrier instead (`@p0 bra SKIP`), and make sure the SGs that skip it don't leave the others waiting.

### "uses grid.sync ... launch it cooperatively"

`grid.sync` waits for every WG of the grid, which only works if they are all resident at once. Launch the kernel cooperatively: `simpipe gpu --cooperative` on the command line, or `Device.launch(..., cooperative=True)` in Python. If the grid is larger than the device can hold, simpipe tells you how many WGs fit:

```output
simpipe: config error: a cooperative launch needs every WG resident at once, but the grid has 100000 WGs and at most 4 fit (1 per CU on 4 CUs, limited by SGs); use fewer WGs (or smaller ones) and loop over the work
```

See [Synchronizing the whole grid](gpu-simt.html#synchronizing-the-whole-grid).

## Windows

### Windows protected your PC: the app or installer will not start

The message comes from Microsoft Defender SmartScreen, which warns about programs that are new to it and not signed with a code-signing certificate. simpipe's setup program and `.zip` aren't signed yet, so you'll see it the first time.

Click **More info**, check that the app is `simpipe-<version>-windows-x86_64-setup.exe` (publisher: unknown), then click **Run anyway**. Edge or Chrome may also hold the download back at first; choose **Keep** in the downloads list. Files that `install.ps1` downloads don't get the warning, because the browser marks downloads and PowerShell doesn't.

If you want to check the download, every file's SHA-256 is in `SHA256SUMS-packages` on the release page: `Get-FileHash simpipe-<version>-windows-x86_64-setup.exe`.

### `simpipe` is not recognized as a command

The installer adds its folder to your user PATH, but terminals that were already open keep their old PATH. Open a new terminal, or check where Windows looks with `Get-Command simpipe` (PowerShell) or `where simpipe` (cmd.exe).

If you unzipped the release archive yourself, either add its folder to PATH (Settings › System › About › Advanced system settings › Environment Variables) or run `.\simpipe.exe` from that folder. The bundled programs are found from wherever `simpipe.exe` lives, so `simpipe run coremark` works in any directory.

### How do I get tab completion in PowerShell?

Add one line to your PowerShell profile (`notepad $PROFILE`, creating the file if asked):

```powershell
simpipe completions powershell | Out-String | Invoke-Expression
```

New PowerShell windows then complete subcommands, options and preset names with Tab. There is no `man` on Windows; `simpipe help run` (or `simpipe run --help`) shows the same text as the manual page.

### Do paths with backslashes, spaces or accented letters work?

Yes. Both `\` and `/` work as separators, also for bundled programs (`simpipe run x86\coremark`). Paths may contain spaces and any letters, as in `C:\Users\José Müller\Documents`; quote such paths in the shell as usual. Configuration files, assembly, kernels and traces may have Windows (CR LF) or Unix line endings. The files simpipe writes (JSON results, configurations, Kanata logs) use Unix line endings on every system, so they compare equal across machines.

### Some files from `--out-dir` have odd names

The simulated program runs in a Linux environment, where a file can be called `CON`, `a:b` or `notes.`. Windows doesn't allow those names, so `--out-dir` writes them under valid ones:

- the forbidden characters `<>:"\|?*` and a trailing dot or space become `%XX` codes (`a:b` becomes `a%3Ab`);
- a reserved device name gets an underscore (`CON` becomes `CON_`, `nul.txt` becomes `nul_.txt`).

Two names that differ only in case, such as `Data.txt` and `data.txt`, would overwrite each other on Windows (and on a default macOS disk), so the second one is written as `data~2.txt`. simpipe prints a note for every renamed file, and the Python package raises a `UserWarning`. Nothing changes inside the simulation: the program sees its own names.

### The desktop app shows a blank window or says it could not start its graphics

The app draws with Direct3D 12 by default, or Vulkan or OpenGL when Direct3D is missing. Without a working graphics driver (some virtual machines, remote desktops, old GPUs), it uses Windows' built-in software renderer. If none of these can start, it tries again with its separate OpenGL renderer. You can also choose yourself with environment variables, set in PowerShell before starting `simpipe-ui`:

| Variable | Effect |
|---|---|
| `$env:SIMPIPE_UI_SOFTWARE = "1"` | Draw in software (Windows' Basic Render Driver; llvmpipe or lavapipe on Linux), even when a GPU is present |
| `$env:SIMPIPE_UI_RENDERER = "glow"` | Use the OpenGL renderer only; `wgpu` uses the default renderer only |
| `$env:WGPU_BACKEND = "vulkan"` | The graphics API of the default renderer: `dx12`, `vulkan` or `gl` (`metal` on macOS) |
| `$env:WGPU_POWER_PREF = "high"` | On a laptop with two GPUs, prefer the discrete one (`low` for the integrated one) |

The app follows the scale of the monitor it's on, also when you drag it to a monitor with another scale, and the interface scale in **Settings** applies on top of that. The command line tool needs no graphics at all.

### Characters look wrong when I pipe simpipe's output in PowerShell

simpipe writes UTF-8. In a console window everything shows correctly, but when PowerShell captures the output of a program (a pipe, `Select-String`, a variable), it decodes it with the console's legacy code page. Run `[Console]::OutputEncoding = [Text.Encoding]::UTF8` first (or add it to your profile), or turn on **Beta: Use Unicode UTF-8 for worldwide language support** in Windows' region settings. simpipe's own reports are plain ASCII; this matters for programs that print accented letters.

### Does Ctrl-C work?

Yes. Ctrl-C stops `simpipe` at once in cmd.exe, PowerShell and Windows Terminal, and in the Python package it raises `KeyboardInterrupt` between steps of a run. Parallel sweeps in Python use threads, not processes, so they need no `if __name__ == "__main__":` guard; your own `multiprocessing` code can send configurations and statistics to worker processes, because both pickle.

### How do I build simpipe on Windows?

Install Rust with [rustup](https://rustup.rs), choosing the default MSVC toolchain; its installer offers the Visual Studio Build Tools (the "Desktop development with C++" workload) if they are missing. Then, in a new terminal:

```powershell
git clone https://github.com/leondavi/simpipe
cd simpipe
cargo build --release -p simpipe-cli -p simpipe-ui   # target\release\simpipe.exe and simpipe-ui.exe
```

For the Python package, install Python 3.9 or newer from python.org or the Microsoft Store, then run `py -m venv .venv`, `.venv\Scripts\Activate.ps1`, `pip install maturin` and `maturin develop`. Nothing else is needed: no MSYS2, no extra C libraries.

If Git converts line endings on checkout (the default of Git for Windows), simpipe still reads every file, but the test suite expects the files exactly as committed. So if you contribute, set `git config --global core.autocrlf false` before cloning. [CONTRIBUTING.md](https://github.com/leondavi/simpipe/blob/master/CONTRIBUTING.md#building-on-windows) has the details.

## Custom architectures and Python components

### How do I create my own CPU or memory hierarchy?

In Python, with `simpipe.arch`. Start from a preset with `CpuArch.from_preset("ooo-medium").evolve(...)`, or compose `OooCore`, `Cache`, `Dram` and `Noc` objects, then `run()`, `sweep()`, `figure()` and `install()` it. Installed architectures work by name in `simpipe run -c NAME` and in the app's machine picker. Without Python, write a configuration file over a preset (see [Configuration](configuration.html#in-a-file)) and install it with `simpipe arch install FILE`. [Custom architectures in Python](custom-architectures.html) covers both, and the notebooks in `docs/notebooks` walk through complete studies.

### Do I need Python mode to build architectures?

No. Building, running, saving and drawing architectures from Python needs only `pip install simpipe`, and architectures made of simpipe's Rust models (including the built-in custom units) run everywhere. Python mode is only for running architectures with [Python components](python-components.html) from the command line or the app.

### "... needs Python components: run it from Python with python_components=True, or enable Python mode"

The architecture has a component written in Python, which simpipe runs only when asked. In Python, pass `python_components=True` (or call `simpipe.hw.enable()`); from the command line or the app, turn on [Python mode](python-mode.html).

### "this architecture would run Python code from ..."

Python mode is on, but the file comes from somewhere simpipe has no reason to trust. Check the module it names, then run with `--allow-python`, or install it with `simpipe arch install FILE`, which asks once. See [the trust rule](python-mode.html#trust).

### My simulation got much slower after adding a Python component

Every call crosses into Python, which takes about 2 µs for a small NumPy kernel. To speed things up, keep calls a hundred instructions or more apart, make each call do more work, or batch independent calls with queued ops. The [cost table](python-components.html#when-to-use-them) gives numbers, and the component's `PythonComponentPerformanceWarning` tells you its share of the run's time.

### Can simpipe draw my architecture?

Yes: `arch.figure()` in Python, `simpipe arch figure NAME -o arch.svg` on the command line, or *Export figure* in the app's Architecture tab. See [Architecture figures](architecture-figures.html).

## Everything else

### Which platforms are supported?

Linux, macOS and Windows, and CI tests every change on all three.

Each release has packages for macOS (`.dmg`, `.pkg`), Debian and Ubuntu (`.deb`), other Linux distributions (a portable `.tar.gz`) and Windows on x86-64 (a setup program and a portable `.zip`), which the [one-line installers](#how-do-i-install-simpipe) pick for you, plus Python wheels for Linux, macOS and Windows. Anywhere else a current Rust runs (1.87 or newer; 1.96 for the desktop app), you can [build from source](quick-start.html#build-from-source). The prebuilt benchmark binaries are Linux executables, which simpipe runs on any host.

### Which version am I running?

`simpipe --version` prints the version, followed by the source revision when simpipe was built from a git checkout other than a release tag: `simpipe 0.1.9` is the release, `simpipe 0.1.9 (414d517)` a later revision, and `-dirty` marks uncommitted changes. Results record the full revision in `meta.git_hash`. In Python, `simpipe.__version__` is the package version.

### How do I cite simpipe?

See [citing and credits](cite.html).

### How can I contribute?

Issues and pull requests are very welcome: new predictors, prefetchers, ISA extensions, GPU features, validation tests and teaching material. [Extending simpipe](extending.html) shows how to add a predictor, a replacement policy or a prefetcher in one file, and the [architecture guide](architecture.html) maps the rest of the code. Please run `cargo fmt`, `cargo clippy --workspace -- -D warnings` and the test suites before submitting. Every page of these docs has an "Edit this page on GitHub" link at the bottom.

---
title: Quick start
description: Install simpipe with one command, run a first benchmark, try a multithreaded program, open the GUI and write a first Python script.
lede: From a fresh machine to your first top-down breakdown in about five minutes. One line installs everything on macOS, Linux and Windows, and you don't need a compiler, Rust or Python to get started.
---

:::tip The one-minute version
On macOS or Linux, paste these two lines into a terminal. The first installs simpipe; the second simulates CoreMark on a 4-wide out-of-order core and prints where every cycle went. The run itself takes well under a second.

```shell
curl -fsSL https://github.com/leondavi/simpipe/releases/latest/download/install.sh | sh
simpipe run coremark
```

The rest of this page walks through the same steps more slowly, with Windows, Python, the desktop app and multithreaded programs along the way.
:::

## 1. Install simpipe

Open a terminal and paste the line for your system.

On **macOS or Linux**:

```shell
curl -fsSL https://github.com/leondavi/simpipe/releases/latest/download/install.sh | sh
```

On **Windows** (x86-64), in PowerShell:

```powershell
irm https://github.com/leondavi/simpipe/releases/latest/download/install.ps1 | iex
```

If you'd rather use a regular Windows setup program, download `simpipe-<version>-windows-x86_64-setup.exe` from the [latest release](https://github.com/leondavi/simpipe/releases/latest) and double-click it; [the Windows setup program](#the-windows-setup-program) below walks through it.

That's it. Check that it worked:

```shell
simpipe --version
```

The rest of this step covers optional extras: the Python package, Python mode, manual downloads, the Windows setup program and building from source. If the version printed, you can skip straight to [step 2](#2-meet-the-bundled-programs) and come back later.

The script downloads the latest release for your system and installs the `simpipe` command, the desktop app and the bundled programs:

| System | What you get |
|---|---|
| macOS 11 or newer, Apple silicon or Intel | `simpipe.app` in Applications and the `simpipe` command |
| Debian 12+, Ubuntu 22.04+ and their derivatives, x86-64 or ARM64 | the `.deb` package, installed through apt, with `simpipe`, `simpipe-ui` and a menu entry |
| Other Linux distributions with glibc 2.35 or newer, such as Fedora and Arch, x86-64 or ARM64 | the portable tarball, unpacked into `~/.local`, or into `/usr/local` when the script runs as root or with sudo; `SIMPIPE_PREFIX=DIR` picks another folder |
| Windows 10 or newer | `simpipe.exe`, `simpipe-ui.exe` and the examples in `%LOCALAPPDATA%\simpipe`, on your user PATH and in the Start menu, with no administrator rights; `uninstall.ps1` in that folder removes it again. With `$env:SIMPIPE_USE_SETUP=1` set first, the script runs the setup program instead |

On macOS and Linux it may ask for your password once. You're welcome to read [install.sh](https://github.com/leondavi/simpipe/blob/master/scripts/install.sh) or [install.ps1](https://github.com/leondavi/simpipe/blob/master/scripts/install.ps1) before running them. Every package also installs the manual page (`man simpipe`) and completions for bash, zsh and fish; `simpipe completions <shell>` prints them, PowerShell included.

### The Python package

Want to drive simpipe from Python or a notebook? Install the package from the release. It needs Python 3.9 or newer, on Linux (x86-64 or ARM64), macOS or Windows (x86-64). A virtual environment keeps it tidy:

```shell
python3 -m venv .venv && source .venv/bin/activate
pip install simpipe -f https://github.com/leondavi/simpipe/releases/expanded_assets/v0.1.9
```

You'll write a first script with it in step 7. To build your own architectures, see [Custom architectures in Python](custom-architectures.html). For hardware components written in Python, add NumPy with the `components` extra: `pip install "simpipe[components]==0.1.9" -f https://github.com/leondavi/simpipe/releases/expanded_assets/v0.1.9`.

### Python mode (optional)

You can skip this unless you plan to use Python hardware components. The command line and the desktop app run every built-in architecture as they are. Architectures with [hardware components written in Python](python-components.html) need a private Python environment, and simpipe sets one up only when you ask for it. Turn on the *Python components* switch in the app's Settings, run `simpipe python enable`, or add the flag to the one-line installer:

```shell
curl -fsSL https://github.com/leondavi/simpipe/releases/latest/download/install.sh | sh -s -- --with-python
```

```powershell
$env:SIMPIPE_WITH_PYTHON = "1"; irm https://github.com/leondavi/simpipe/releases/latest/download/install.ps1 | iex
```

It needs Python 3.9 or newer on the machine and takes about 60 MB (`--torch` or `SIMPIPE_WITH_TORCH=1` adds PyTorch). If it can't be set up, simpipe itself is still installed. [Python mode](python-mode.html) has the details.

### OpenCL support (optional)

OpenCL C kernels (`.cl`) need a compiler, and simpipe sets one up the first time you open such a kernel (it asks first). To have it ready from the start, add `--with-opencl` to the installer (`SIMPIPE_WITH_OPENCL=1` in PowerShell); it installs the open-source `ziglang` package, about 400 MB. SIMT and precompiled `.spv` kernels need nothing. See [OpenCL setup](opencl.html#setup).

```shell
curl -fsSL https://github.com/leondavi/simpipe/releases/latest/download/install.sh | sh -s -- --with-opencl
```

### Download an installer yourself

Prefer to download a file? Every [release](https://github.com/leondavi/simpipe/releases/latest) has a `.dmg` and a `.pkg` for macOS, a `.deb` and a portable `.tar.gz` for each Linux architecture, and a setup program and a portable `.zip` for Windows. Unpack the tarball with `tar -xzf simpipe-*.tar.gz -C ~/.local --strip-components=1`. Unzip the Windows archive anywhere and run `simpipe.exe`.

Downloaded files need one extra step that the one-line installers avoid. On macOS, the app isn't notarized, so macOS blocks it the first time: open it once, then click **Open Anyway** in System Settings › Privacy & Security. On Windows, the setup program and the programs aren't signed yet; see below.

### The Windows setup program

Double-click `simpipe-<version>-windows-x86_64-setup.exe`. Because it isn't signed yet, Microsoft Defender SmartScreen may stop it first with "Windows protected your PC": click **More info**, then **Run anyway**. (If your browser holds the download back, choose **Keep** in its downloads list.) Then it's a few short pages:

1. **Install for me only, or for all users.** For you only is the default and needs no administrator password; for all users, Windows asks for one and simpipe goes into `C:\Program Files\simpipe`.
2. **Welcome**, then the **license**: simpipe is free software under the GPL 3.0 or later. Choose **I accept the agreement** and click **Next**.
3. **Destination**: `%LOCALAPPDATA%\Programs\simpipe` for you only. Keep it, or browse to another folder.
4. **Additional tasks**: **Add simpipe to the PATH** is ticked, so that the `simpipe` command works in every new terminal; tick **Create a desktop shortcut** if you want one.
5. **Install**. It takes a few seconds.
6. **Finish**, with **Open simpipe** ticked to start the desktop app right away.

You then have **simpipe** in the Start menu, and the `simpipe` command in every new terminal (terminals that were already open don't see the new PATH until you reopen them). The bundled benchmarks come along, so `simpipe run coremark` works straight away. If you installed simpipe with the PowerShell line before, the setup program removes that copy first, so only one simpipe is on your PATH.

To update, run a newer setup program: it replaces the old version in place and keeps your folder, scope and choices, so it skips the destination page. An older setup program refuses to replace a newer version. To uninstall, open **Settings › Apps › Installed apps**, find **simpipe** and choose **Uninstall**; that removes the files, the shortcuts and the PATH entry.

For scripts and lab machines, the setup program runs without any window:

```powershell
.\simpipe-0.1.9-windows-x86_64-setup.exe /VERYSILENT /SUPPRESSMSGBOXES                          # for the current user
.\simpipe-0.1.9-windows-x86_64-setup.exe /VERYSILENT /SUPPRESSMSGBOXES /MERGETASKS="desktopicon"  # with a desktop shortcut
.\simpipe-0.1.9-windows-x86_64-setup.exe /VERYSILENT /SUPPRESSMSGBOXES /ALLUSERS                  # for every user (administrator prompt)
& "$env:LOCALAPPDATA\Programs\simpipe\unins000.exe" /VERYSILENT                                  # uninstall
```

`/DIR="D:\Tools\simpipe"` picks another folder. `/TASKS="addtopath,desktopicon"` sets the tasks outright (leave `addtopath` out to keep PATH unchanged), while `/MERGETASKS` changes only the ones it names (`/MERGETASKS="!addtopath"` turns PATH off). `/LOG="setup.log"` writes a log. PowerShell doesn't wait for a setup program to finish; in a script, run it with `Start-Process -Wait -FilePath .\simpipe-0.1.9-windows-x86_64-setup.exe -ArgumentList '/VERYSILENT', '/SUPPRESSMSGBOXES'` and check the process's `ExitCode`. An install for all users goes onto the system PATH; run the newer setup program the same way to update it.

For a container, `docker build -t simpipe .` in a checkout builds an image with the CLI and the examples (`docker run --rm simpipe simpipe run coremark`).

### Build from source

Build simpipe yourself if you're on another system, want to follow the newest changes, or want to change simpipe itself. Install Rust 1.87 or newer (1.96 or newer for the desktop app) with [rustup](https://rustup.rs), then:

```shell
git clone https://github.com/leondavi/simpipe
cd simpipe
cargo build --release                      # the CLI: target/release/simpipe
cargo run --release -p simpipe-ui          # the desktop app
pip install maturin && maturin develop     # the Python package, into the active environment
```

On Linux, building the desktop app also needs the keyboard library headers, for example `sudo apt-get install -y libxkbcommon-dev` on Debian or Ubuntu. On Windows, rustup's default MSVC toolchain with the Visual Studio Build Tools is all you need (see [building on Windows](faq.html#how-do-i-build-simpipe-on-windows)). From a checkout, the examples on these pages work with paths such as `examples/bin/riscv/coremark` as well as by name.

## 2. Meet the bundled programs

You don't need to write any code to start experimenting. simpipe ships prebuilt static Linux binaries for RISC-V and x86-64, and the `simpipe` command finds them by name:

- CoreMark, Dhrystone and 17 Embench-IoT benchmarks (`coremark`, `embench-crc32`, ...);
- six Benchmarks Game programs and five MachSuite kernels (`bg-nbody`, `mach-nw`, ...);
- loop and memory kernels (`loop-matmul`, `mem-chase`, `mem-bfs`, ...);
- multithreaded programs: small pthreads demos (`mt-*`) and a parallel benchmark suite (`par-*`). OpenMP programs run too: build the example kernels with `examples/multicore/build_openmp.sh` (see [OpenMP](multicore.html#openmp));
- the assembly teaching demos (`dep_chain.s`, `branchy.s`, ...) and the GPU kernels (`vector_add.simt`, ...).

`x86/NAME` picks the x86-64 build of a program. Can't remember a name? `simpipe run nosuch` lists them all.

## 3. Run your first benchmark

Run CoreMark on a 4-wide out-of-order core:

```shell
simpipe run coremark -p ooo-medium
```

The program's own output comes first (on stdout), then simpipe's report (on stderr). This is the complete output:

```output title="output"
2K performance run parameters for coremark.
CoreMark Size    : 666
Total ticks      : 467
Total time (secs): 0.000467
Iterations/Sec   : 21413.276231
ERROR! Must execute for at least 10 secs for a valid result!
Iterations       : 10
Compiler version : Clang 22.1.8
Compiler flags   : -O2 static
Memory location  : Please put data memory location here
			(e.g. code in flash, data on heap etc)
seedcrc          : 0xe9f5
[0]crclist       : 0xe714
[0]crcmatrix     : 0x1fd7
[0]crcstate      : 0x8e3a
[0]crcfinal      : 0xfcaf
Errors detected
==================== simpipe report ====================
config        : ooo-medium (riscv)
stop reason   : program exited
exit code     : 0
cycles        : 1456665
instructions  : 3564371
IPC           : 2.4469
host time     : 0.338s (10541.5 KIPS)
--- core 0 [ooo]
  IPC 2.4469  CPI 0.4087  uops 3564371  squashed 2769
  branches 751728  mispredicts 5259  MPKI 1.48  accuracy 99.30%
  top-down: retiring 61.2%  bad-spec 6.7%  frontend 18.2%  backend-mem 8.4%  backend-core 5.5%
  avg ROB occ 57.2  IQ occ 30.7  avg load latency 4.0  store->load forwards 33594
l1i   accesses     387428  miss rate   0.06%  MPKI    0.07  mshr-merge 171  prefetch 342/308 useful
l1d   accesses     800422  miss rate   0.08%  MPKI    0.18  mshr-merge 528  prefetch 51/38 useful
l2    accesses        176  miss rate  86.36%  MPKI    0.04  mshr-merge 17  prefetch 135/41 useful
l3    accesses        135  miss rate 100.00%  MPKI    0.04  mshr-merge 0  prefetch 0/0 useful
dram  reads 579  writes 0  row-hit 78.9%  avg latency 108.9
energy 0.6313 mJ  avg power 1.300 W  0.177 nJ/inst  (first-order model; --energy for the breakdown)
```

:::warning "ERROR! Must execute for at least 10 secs" is expected
CoreMark refuses to publish an official score for a run shorter than ten seconds. The bundled build runs only 10 iterations so that detailed simulation stays fast. The run is correct when the four CRCs read `0xe9f5`, `0xe714`, `0x1fd7` and `0x8e3a`, as above.
:::

That's a lot of numbers, but only a few matter at first. The [understanding results](results.html) page explains the rest.

| Line | What it tells you |
|---|---|
| `cycles`, `instructions`, `IPC` | 3.56 million instructions in 1.46 million cycles: 2.45 instructions per cycle |
| `branches ... MPKI 1.48` | 1.48 branch mispredictions per thousand instructions; TAGE predicts 99.30% of branches correctly |
| `top-down` | Where the issue slots went: 61% did useful work, 18% were lost waiting for the front end, 8% waiting for memory |
| `l1d ... miss rate 0.08%` | CoreMark's data fits in the 32 KiB L1 data cache |
| `Total ticks`, `Iterations/Sec` | CoreMark's own timing, in microseconds of simulated time: 1.46 million cycles at 3 GHz. Programs see the simulated clock, so each configuration reports its own score |

Now the fun part: change one thing and run again. Try the scalar in-order core, or give the out-of-order core a smaller window:

```shell
simpipe run coremark -p inorder-scalar -q
simpipe run coremark -p ooo-medium -s ooo.rob_size=32 -q
simpipe run x86/coremark -p ooo-medium -q      # the x86-64 build
```

`-q` prints only the summary line, and `-s` overrides any parameter by its dotted path. Every parameter has a default you can look up with `simpipe config ooo-medium --toml` or in the [configuration reference](configuration.html).

## 4. Run your own assembly

simpipe has a built-in RISC-V assembler, so small experiments need no compiler. Save this as `hello.s`:

```asm title="hello.s"
    .text
_start:
    li   a0, 1              # fd = stdout
    la   a1, msg
    li   a2, 20             # length
    li   a7, 64             # write
    ecall
    li   a0, 0
    li   a7, 93             # exit
    ecall

    .data
msg:
    .string "Hello from simpipe!\n"
```

```shell
simpipe run hello.s
```

The first line of the output is `Hello from simpipe!`, followed by the report. When you're ready for C, the [running programs](running-programs.html) page shows how to compile it for RISC-V and x86-64.

## 5. Run a multithreaded program

`--multithreaded` runs a pthreads or OpenMP program as one process whose threads share memory and spread over the cores, with coherent private caches. Here `mt-psum` sums an array with four threads on four cores:

```shell
simpipe run mt-psum -s cores=4 --multithreaded -- 4 65536
```

Everything after `--` goes to the program: here, the thread count and the array size. The report gains a multicore section with one line per core and one per software thread:

```output title="output (excerpt)"
--- multicore: 4 cores x 1 hardware thread, 5 software threads (4 created) on 4 contexts
  scheduling: switches 7  preemptions 0  migrations 1  futex waits 3  wakeups 3
  core     IPC         insts   share  L1D miss  coh. misses
     0   1.252        266240   25.1%    52.85%            6
     1   1.234        262519   24.8%    54.45%            9
     2   1.256        267388   25.3%    53.31%           20
     3   1.234        262519   24.8%    54.01%            5
  4 busy cores: IPC min 1.234 mean 1.244 max 1.256  load imbalance (max/mean insts) 1.01
  thread         insts   share     IPC  cores         disp   migr   waits     run   ready   preem   futex    join   sleep      os
    1000          8588    0.8%   0.338  0,2              4      1       3   12.0%    0.0%    0.0%   88.0%    0.0%    0.0%    0.0%
    1001        262519   24.8%   1.746  1                1      0       0  100.0%    0.0%    0.0%    0.0%    0.0%    0.0%    0.0%
    1002        262519   24.8%   1.949  2                1      0       0  100.0%    0.0%    0.0%    0.0%    0.0%    0.0%    0.0%
    1003        262519   24.8%   1.499  3                1      0       0  100.0%    0.0%    0.0%    0.0%    0.0%    0.0%    0.0%
    1004        262521   24.8%   1.384  0                1      0       0   99.3%    0.7%    0.0%    0.0%    0.0%    0.0%    0.0%
```

The work is split evenly (load imbalance 1.01), and the main thread, 1000, spends 88% of its life in a futex wait: it is joining the workers. The [multithreaded programs](multicore.html) page goes much further, from false sharing to scaling curves.

## 6. Open the GUI

```shell
simpipe-ui            # Linux and Windows; on macOS: open -a simpipe, or simpipe in Applications
```

The welcome screen lists built-in demos and the bundled benchmarks. Click a card, and the program loads and runs at a speed you can follow while every view fills in live. Open the **Pipeline** tab to watch each instruction move through the stages, or the **Cores** tab to see every core and thread at once. The [GUI tour](gui.html) explains every view.

<figure class="shot"><a href="../assets/screenshots/00-home.png"><img src="../assets/screenshots/00-home.png" width="1600" height="900" loading="lazy" alt="The simpipe welcome screen with built-in demo cards and the bundled CoreMark, Dhrystone and Embench-IoT benchmarks"></a><figcaption>The welcome screen. Click any card to load and run it.</figcaption></figure>

On Windows the app is also in the Start menu. On Linux and Windows you can open a file directly: `simpipe-ui hello.s`.

## 7. Your first Python script

The Python package (installed in step 1) wraps the same engine. This script asks a classic question: how much instruction-level parallelism can each kind of core find in the bundled `dep_chain.s` demo?

```python title="first.py"
import simpipe as sp

for preset in ["inorder-scalar", "inorder-dual", "ooo-small", "ooo-medium", "ooo-large"]:
    st = sp.run("dep_chain.s", preset)    # a bundled program, or any path
    print(f"{preset:15} IPC {st.ipc:.2f}  cycles {st.cycles}")
```

```output
inorder-scalar  IPC 1.00  cycles 40157
inorder-dual    IPC 1.32  cycles 30347
ooo-small       IPC 1.52  cycles 26399
ooo-medium      IPC 1.80  cycles 22198
ooo-large       IPC 1.98  cycles 20217
```

Half of `dep_chain.s` is one long chain of dependent adds that no machine can speed up; the other half has eight independent chains that a wider out-of-order core can overlap. The [Python guide](python.html) covers configurations, sweeps and statistics in depth.

## Using simpipe on Windows

Everything on this page works the same in PowerShell, cmd.exe and Windows Terminal. A few things are good to know:

- **Installing.** The PowerShell line in step 1 installs into `%LOCALAPPDATA%\simpipe` without administrator rights; the release page also has a [setup program](#the-windows-setup-program) and a `.zip` to unpack anywhere. If SmartScreen stops a downloaded file, click **More info**, then **Run anyway**. Open a new terminal afterwards so that it sees the updated PATH.
- **Paths.** Both `\` and `/` work, also for bundled programs (`simpipe run x86\coremark`), and folders with spaces or accented letters are fine. Input files may have Windows line endings; output files always use Unix ones.
- **Tab completion.** Add `simpipe completions powershell | Out-String | Invoke-Expression` to your profile (`notepad $PROFILE`). `simpipe help run` stands in for the manual page.
- **The desktop app** draws with Direct3D 12 and falls back to software drawing on machines without a graphics driver, such as many virtual machines. `$env:SIMPIPE_UI_SOFTWARE = "1"` forces software drawing, and `$env:SIMPIPE_UI_RENDERER = "glow"` switches to OpenGL.
- **Python.** The wheels cover Windows x86-64 for Python 3.9 and newer: `py -m venv .venv`, `.venv\Scripts\Activate.ps1`, then the `pip install` line from step 1.

The [Windows questions in the FAQ](faq.html#windows) cover these in more depth, including file names that Windows does not allow and building from source with the MSVC toolchain.

## Where to go next

<div class="cards">
<a class="card" href="gui.html"><svg class="icon" aria-hidden="true"><use href="#i-window"/></svg><span><strong>GUI tour</strong><span>Read the pipeline diagram, the Cores tab and the dashboards.</span></span></a>
<a class="card" href="running-programs.html"><svg class="icon" aria-hidden="true"><use href="#i-terminal"/></svg><span><strong>Running programs</strong><span>Benchmarks, assembly, C with zig, ROI markers.</span></span></a>
<a class="card" href="multicore.html"><svg class="icon" aria-hidden="true"><use href="#i-cpu"/></svg><span><strong>Multithreaded programs</strong><span>Threads, OpenMP, coherence, SMT and scaling.</span></span></a>
<a class="card" href="results.html"><svg class="icon" aria-hidden="true"><use href="#i-chart"/></svg><span><strong>Understanding results</strong><span>IPC, top-down, MPKI and cache statistics explained.</span></span></a>
<a class="card" href="gpu-simt.html"><svg class="icon" aria-hidden="true"><use href="#i-gpu"/></svg><span><strong>GPU programming</strong><span>Your first SIMT kernel.</span></span></a>
<a class="card" href="teaching.html"><svg class="icon" aria-hidden="true"><use href="#i-school"/></svg><span><strong>Teaching labs</strong><span>Twelve labs with commands and questions.</span></span></a>
</div>

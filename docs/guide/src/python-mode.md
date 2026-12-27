---
title: Python mode
badge: new
description: Turn on Python mode to run architectures with Python hardware components from the simpipe command line and desktop app - from the app's Settings, with simpipe python enable, or with the install scripts' --with-python flag - what it installs and where, the trust rule for architecture files, delegated runs, updating, removing, and troubleshooting.
lede: The simpipe command and the desktop app are self-contained programs with no Python inside. To run architectures whose hardware components are written in Python, they use a private Python environment that simpipe sets up for you, once, when you ask. That's Python mode. It's off by default, it changes nothing if you never turn it on, and you can remove it again in one step.
---

<figure class="shot"><a class="only-dark" href="../assets/figures/py-mode-dark.svg"><img src="../assets/figures/py-mode-dark.svg" loading="lazy" alt="Python mode off and on: off by default with no Python installed and Python-component architectures refused; turning it on asks, gets consent, installs a private environment with simpipe components, NumPy and optionally PyTorch, and verifies it; on, only trusted architectures run Python components and simulation is slower; turning it off disables components and can remove the environment"></a><a class="only-light" href="../assets/figures/py-mode-light.svg"><img src="../assets/figures/py-mode-light.svg" loading="lazy" alt="Python mode off and on: off by default with no Python installed and Python-component architectures refused; turning it on asks, gets consent, installs a private environment with simpipe components, NumPy and optionally PyTorch, and verifies it; on, only trusted architectures run Python components and simulation is slower; turning it off disables components and can remove the environment"></a><figcaption>Python mode off and on. Nothing is installed until you turn it on, and turning it off removes the environment cleanly.</figcaption></figure>

## Who needs it

Whether you need Python mode depends on how you use simpipe:

| You use simpipe from | To run Python components |
|---|---|
| Python (`import simpipe`) | No Python mode. Install the extra in your environment and opt in per run: see [Python hardware components](python-components.html#opt-in) |
| The `simpipe` command | Turn on Python mode |
| The desktop app | Turn on Python mode (in Settings) |

Architectures built only from simpipe's Rust models, including the built-in custom units (`builtin:mac_array`, `builtin:tile_mma`, ...), never need Python mode.

:::warning Slower simulation
Components written in Python run inside the simulation, so expect runs to be anywhere from 1.2 times to several times slower, depending on how often programs call them. The [cost table](python-components.html#when-to-use-them) has the numbers. And only run architectures you trust: a component runs Python code.
:::

## Turning it on

**In the desktop app.** Open **Settings &gt; Python components** (the gear in the top bar, or <kbd>Ctrl/Cmd</kbd>+<kbd>,</kbd>) and turn the switch on. A sheet shows what will be set up: the Python interpreter simpipe found and its version, the private environment's folder, and simpipe's components with NumPy and their size, with a box to add PyTorch and a reminder of the performance cost. *Install* then shows each step as it runs (find Python, create the environment, install, PyTorch if chosen, verify) with a progress bar and pip's output under *Show details*; *Cancel* stops it at any time and leaves nothing behind. When it is done, the sheet lists what is ready and offers *Try an example*; if it fails, it names the likely cause (no suitable Python, no network, a proxy, a full disk) with what to do, *Retry* and *Copy details*. Turning the switch off asks first and can remove the environment. See the [GUI tour](gui.html#python-components).

**From the command line.**

```shell
simpipe python enable            # shows what it will do and asks first
simpipe python enable --torch    # also PyTorch (CPU build)
simpipe python status            # on or off, versions, location, size
```

**With the one-line installers**, add the flag. Passing it counts as your consent, so the script doesn't ask:

```shell
curl -fsSL https://github.com/leondavi/simpipe/releases/latest/download/install.sh | sh -s -- --with-python
curl -fsSL https://github.com/leondavi/simpipe/releases/latest/download/install.sh | SIMPIPE_WITH_PYTHON=1 sh
```

```powershell
$env:SIMPIPE_WITH_PYTHON = "1"; irm https://github.com/leondavi/simpipe/releases/latest/download/install.ps1 | iex
& ([scriptblock]::Create((irm https://github.com/leondavi/simpipe/releases/latest/download/install.ps1))) -WithPython
```

Add `--torch` (`SIMPIPE_WITH_TORCH=1`, `-Torch`) to include PyTorch. The script installs simpipe as usual and then runs `simpipe python enable --yes`. If that step fails, for example because there's no suitable Python on the machine or no network, simpipe is still installed and works. The script tells you why, and you can run `simpipe python enable` later.

## What it installs, and where

`enable` finds Python 3.9 or newer on your machine and creates a virtual environment (an isolated Python installation) that belongs to simpipe alone. Into it, it installs the simpipe Python package of exactly your simpipe version, with NumPy, and PyTorch if you asked for it:

```text
<python> -m pip install --only-binary=:all: \
    --find-links https://github.com/leondavi/simpipe/releases/expanded_assets/v0.1.9 \
    "simpipe[components]==0.1.9"
```

The simpipe wheels (prebuilt packages) come from the GitHub release of your version. NumPy and PyTorch come from PyPI, with PyTorch from its CPU index on Linux. pip uses your usual pip configuration, so proxies and mirrors work, and nothing is ever built from source.

Here is roughly how much disk space to expect, and where everything goes:

| | Size |
|---|---|
| Python mode (simpipe and NumPy) | about 60 MB |
| with PyTorch | 250 to 800 MB more, depending on the system (the macOS wheel is 125 MB to download, 600 MB installed) |

| System | Environment | State and your architectures |
|---|---|---|
| macOS | `~/Library/Application Support/simpipe/python` | `~/Library/Application Support/simpipe` |
| Linux | `~/.local/share/simpipe/python` (or under `$XDG_DATA_HOME`) | `~/.local/share/simpipe` |
| Windows | `%LOCALAPPDATA%\simpipe-python` | `%APPDATA%\simpipe` |

Set `SIMPIPE_HOME` to move both, along with the app's saved programs. Keep it out of a git checkout; to point simpipe at a checkout's examples, use `SIMPIPE_EXAMPLES` instead. For scripts, `simpipe python status --json` prints the paths. Each simpipe version gets its own environment (`env-0.1.9`), and older ones are deleted once a new one works.

### Which Python

simpipe needs a 64-bit Python 3.9 or newer with the `venv` and `ensurepip` modules, and it can't be a free-threaded build. If you name one, with `--python PATH`, the `SIMPIPE_PYTHON` environment variable, or *Choose interpreter* in the app, simpipe uses exactly that one. Otherwise it tries these, in order:

| System | Candidates |
|---|---|
| macOS | `/opt/homebrew/bin/python3`, `/usr/local/bin/python3`, the python.org framework builds (newest first), `python3` on `PATH`, then `/usr/bin/python3` if the Xcode command line tools are installed |
| Windows | the `py -3` launcher, then `python.exe` and `python3.exe` on `PATH`, skipping the Microsoft Store aliases |
| Linux | `python3` on `PATH`, then `/usr/bin/python3` |

If none of them works, the message lists every candidate, why it was rejected, and what to install: the python.org installer or `brew install python` on macOS, `sudo apt install python3-venv` when `ensurepip` is missing on Debian and Ubuntu, and `winget install Python.Python.3.12` on Windows. Microsoft Store Python isn't supported; install from python.org instead.

## Running architectures with Python components

Once Python mode is on, such architectures run like any other:

```shell
simpipe run examples/accel/matmul_cx.s -c mac-soc-py
simpipe gpu kernel.simt -c tile-mma-gpu-py --grid 4 --block 32 ...
```

<figure class="shot"><a class="only-dark" href="../assets/figures/py-overview-dark.svg"><img src="../assets/figures/py-overview-dark.svg" loading="lazy" alt="How Python fits into the simulator: in the Rust engine, CPU cores and GPU compute units reach custom-unit slots with cx and xop instructions; a slot holds a built-in Rust unit or a Python component written with NumPy and optionally PyTorch. Operands and ports cross to Python as NumPy views, results and ctx.latency and ctx.busy come back, and the timing model stays in the engine. From Python everything runs in one process; the CLI and the desktop app use a delegate process in Python mode's environment"></a><a class="only-light" href="../assets/figures/py-overview-light.svg"><img src="../assets/figures/py-overview-light.svg" loading="lazy" alt="How Python fits into the simulator: in the Rust engine, CPU cores and GPU compute units reach custom-unit slots with cx and xop instructions; a slot holds a built-in Rust unit or a Python component written with NumPy and optionally PyTorch. Operands and ports cross to Python as NumPy views, results and ctx.latency and ctx.busy come back, and the timing model stays in the engine. From Python everything runs in one process; the CLI and the desktop app use a delegate process in Python mode's environment"></a><figcaption>Where the Python side runs: from Python in one process; from the command line and the app in a delegate process, <code>python -m simpipe delegate</code>, which streams progress, output and statistics back.</figcaption></figure>

**What the environment holds.** Components are written with NumPy, which Python mode always installs. PyTorch is optional: add it with `--torch`, the installers' `--torch`, or *Also install PyTorch* in the app. You get the CPU build, and simpipe runs it single-threaded with deterministic algorithms. These are the `simpipe[components]` and `simpipe[torch]` extras of the Python package, whose base has no dependencies.

Behind the scenes, the command hands the run to the Python environment (`python -m simpipe delegate`) and streams its progress and the program's output back. You get the usual report, JSON and CSV, plus one extra section of component measurements. The child process's own output goes to stderr, prefixed `python:`.

Ctrl-C stops it cleanly. The child doesn't get the console's Ctrl-C itself: simpipe sends it the protocol's cancel, so it stops at its next step and ends, and simpipe stops it after a 2-second grace period if it hasn't. simpipe then says `simpipe: interrupted` and exits with 130. A second Ctrl-C ends simpipe at once, and the child then ends as its input closes.

A few options need the live engine inside the command, so they're refused for these architectures, with a message saying so: `--pipeview`, `--kanata`, `--cores-report`, `--profile` and `--sample` of `run`, and `--plan`, `--model all` and `--copy-timing` of `gpu`. `sweep`, `trace` and `simpoint` simulate in simpipe's own process and don't run Python components at all. For those, run each configuration with `simpipe run`, or use the [Python API](python.html) (`Arch.sweep`, `Simulator.pipeview`, `cores`, `regs`, `read_mem`).

In the **desktop app**, a machine with Python components shows a *Python environment* badge next to the transport controls. Run starts it at full speed and turns into Stop, while Pause, Step and the speed picker are disabled. The Dashboard and the Architecture tab update live from the streamed statistics. The Console shows the program's output, with anything the components print marked in place among its lines.

Views that need the live engine (Pipeline, Cores, Registers, Memory) explain that they aren't available, and Sweep and Compare point you to `Arch.sweep` in Python. Component warnings, errors and tracebacks go to the Events tab.

## The trust rule {#trust}

Turning on Python mode doesn't mean every architecture file may run code. From the command line and the app, every Python component of an architecture must pass one of these checks, wherever it is declared (`custom.units`, or the `custom_units` that the overrides of an attached GPU set in `gpu.set`):

1. its module is part of the `simpipe` package (the library's `mac-soc-py`, `tile-mma-gpu-py`, and `simpipe.hw.examples`);
2. its architecture was **installed** into your architectures folder with `simpipe arch install FILE`, `Arch.install()` or the app's *Import architecture file*, each of which lists the modules and folders it will import and asks you first (`--yes` in scripts);
3. you allowed it for this run: `--allow-python` on the command line, or *Run this architecture's Python code* on the sheet the app shows when you open such a file. The app remembers the answer for that file, by its path and contents, and asks again if the file changes.

```text
simpipe: config error: this architecture would run Python code from: `mypkg.mac:MacArray` (/home/me/designs). Run it with `--allow-python`, or install it with `simpipe arch install FILE` (which asks once).
```

A run in the environment imports only the components that passed this check, and no environment variable can grant trust. The Python API isn't subject to this rule, because there your own script imports the code. The environment also runs Python in isolated mode (`-I`), so components are imported only from the folder their architecture names, the architectures folder and the environment itself, never from the current directory or `PYTHONPATH`.

## Updating simpipe

The environment matches one simpipe version. After you update simpipe, the first run that needs the environment either offers to update it (in a terminal) or tells you how:

```text
Python mode was set up for simpipe 0.1.9; update it to 0.1.9 now? [Y/n]
```

`simpipe python enable --upgrade` does the same at any time, and the app shows its install sheet in an *Update* form.

## Turning it off and removing it

```shell
simpipe python disable             # components off; the environment stays for next time
simpipe python disable --remove    # and delete the environment
```

The uninstallers remove the environment too: `install.sh --uninstall` and the `uninstall.ps1` that `install.ps1` writes. They keep your saved architectures and print where they are.

## Offline machines and development builds

Normally `enable` installs from the release of your version. For a build of your own, or a machine without network access, you can give it the files yourself:

```shell
simpipe python enable --wheel dist/simpipe-0.1.9-cp39-abi3-macosx_11_0_arm64.whl
simpipe python enable --find-links /media/usb/wheels --no-index    # a folder with the simpipe and NumPy wheels
```

To install from a mirror or a `file://` folder instead, set `SIMPIPE_RELEASES_URL` to replace the release URL.

## The `simpipe python` command

```text
simpipe python enable  [--torch] [--python PATH] [--yes] [--upgrade]
                       [--wheel FILE] [--find-links DIR|URL]... [--no-index]
simpipe python status  [--json]
simpipe python disable [--remove] [--yes]
```

| Option | Meaning |
|---|---|
| `--torch` | also install PyTorch (CPU build); a failure here doesn't fail `enable` |
| `--python PATH` | use this interpreter |
| `--yes` | don't ask (required without a terminal) |
| `--upgrade` | rebuild the environment for this version |
| `--wheel`, `--find-links`, `--no-index` | install from local files instead of the release |

`enable` exits with 0 on success and 2 on failure. It's safe to run again, and only one `enable` or `disable` runs at a time. See the [CLI reference](cli.html#python-mode).

## Troubleshooting

| Problem | What to do |
|---|---|
| "no usable Python 3.9 or newer (64-bit, with venv) was found" with a list of candidates | Install Python 3.9+ (see [Which Python](#which-python)), or point to one with `--python` or `SIMPIPE_PYTHON` |
| "its venv/ensurepip modules are missing (install python3-venv)" (Debian, Ubuntu) | `sudo apt install python3-venv` |
| "no simpipe X.Y.Z wheels are published yet" | A development build, or a release not yet public: use `--wheel` with a wheel you built (`maturin build`) |
| pip can't reach the network | Configure pip's proxy (`pip config set global.proxy ...`), or use `--find-links` with downloaded wheels |
| "Python mode is off; turn it on with `simpipe python enable`" | The architecture has a Python component: turn Python mode on, or use a built-in unit |
| "this architecture would run Python code from ..." | See [the trust rule](#trust) |
| "the Python environment process exited unexpectedly" | The message ends with the last lines the child printed; often a component crashed in native code. Run the same architecture from Python for a full traceback |
| PyTorch was not installed | `enable --torch` reports why (no wheel for your Python, network) and keeps the rest; try another Python version with `--python` |
| A Windows console window flashes | It shouldn't: please report it with your Windows version |

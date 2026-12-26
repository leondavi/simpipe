---
title: Python mode
badge: new
description: Turn on Python mode to run architectures with Python hardware components from the simpipe command line and desktop app - from the app's Settings, with simpipe python enable, or with the install scripts' --with-python flag - what it installs and where, the trust rule for architecture files, delegated runs, updating, removing, and troubleshooting.
lede: The simpipe command and the desktop app are self-contained programs with no Python inside. To run architectures whose hardware components are written in Python, they use a private Python environment that simpipe sets up for you, once, when you ask. That is Python mode. It is off by default, it changes nothing for anyone who doesn't turn it on, and it can be removed again in one step.
---

## Who needs it

| You use simpipe from | To run Python components |
|---|---|
| Python (`import simpipe`) | No Python mode. Install the extra in your environment and opt in per run: see [Python hardware components](python-components.html#opt-in) |
| The `simpipe` command | Turn on Python mode |
| The desktop app | Turn on Python mode (in Settings) |

Architectures built only from simpipe's Rust models, including the built-in custom units (`builtin:mac_array`, `builtin:tile_mma`, ...), never need Python mode.

:::warning Slower simulation
Components written in Python run inside the simulation. Expect runs 1.2 times to several times slower, depending on how often programs call them (the [cost table](python-components.html#when-to-use-them) has numbers). Only run architectures you trust: a component runs Python code.
:::

## Turning it on

**In the desktop app.** Open Settings and tick *Python components (development mode)*. A sheet explains the performance cost and shows what will be installed: the Python interpreter simpipe found and its version, the folder, the source and the estimated size. Tick *Also install PyTorch* if your components need it, then *Install*. The sheet shows the steps as they run (find Python, create the environment, install, verify) and the versions when it is done. If anything fails, nothing is left behind. Turning the box off disables components at once and offers to remove the environment. See the [GUI tour](gui.html#python-components).

**From the command line.**

```shell
simpipe python enable            # shows what it will do and asks first
simpipe python enable --torch    # also PyTorch (CPU build)
simpipe python status            # on or off, versions, location, size
```

**With the one-line installers**, add the flag (it is the consent, so nothing is asked):

```shell
curl -fsSL https://github.com/leondavi/simpipe/releases/latest/download/install.sh | sh -s -- --with-python
curl -fsSL https://github.com/leondavi/simpipe/releases/latest/download/install.sh | SIMPIPE_WITH_PYTHON=1 sh
```

```powershell
$env:SIMPIPE_WITH_PYTHON = "1"; irm https://github.com/leondavi/simpipe/releases/latest/download/install.ps1 | iex
& ([scriptblock]::Create((irm https://github.com/leondavi/simpipe/releases/latest/download/install.ps1))) -WithPython
```

Add `--torch` (`SIMPIPE_WITH_TORCH=1`, `-Torch`) for PyTorch. The script installs simpipe as usual and then runs `simpipe python enable --yes`. If that step fails (no suitable Python on the machine, no network), simpipe is still installed and works; the script says why and you can run `simpipe python enable` later.

## What it installs, and where

`enable` finds a Python 3.9 or newer on your machine, creates a virtual environment that belongs to simpipe alone, and installs into it the simpipe Python package of exactly your simpipe version with NumPy (and PyTorch when asked):

```text
<python> -m pip install --only-binary=:all: \
    --find-links https://github.com/leondavi/simpipe/releases/expanded_assets/v0.1.7 \
    "simpipe[components]==0.1.7"
```

Wheels come from the GitHub release of your version; NumPy and PyTorch come from PyPI (PyTorch from its CPU index on Linux). pip uses your usual pip configuration, so proxies and mirrors work. Nothing is ever built from source.

| | Size |
|---|---|
| Python mode (simpipe and NumPy) | about 60 MB |
| with PyTorch | 250 to 800 MB more, depending on the system (the macOS wheel is 125 MB to download, 600 MB installed) |

| System | Environment | State and your architectures |
|---|---|---|
| macOS | `~/Library/Application Support/simpipe/python` | `~/Library/Application Support/simpipe` |
| Linux | `~/.local/share/simpipe/python` (or under `$XDG_DATA_HOME`) | `~/.local/share/simpipe` |
| Windows | `%LOCALAPPDATA%\simpipe-python` | `%APPDATA%\simpipe` |

`SIMPIPE_HOME` moves both (and, in the app, saved programs; keep it out of a git checkout, and use `SIMPIPE_EXAMPLES` to point simpipe at a checkout's examples). `simpipe python status --json` prints the paths, for scripts. Each simpipe version gets its own environment (`env-0.1.7`), and older ones are deleted once a new one works.

### Which Python

simpipe needs a 64-bit Python 3.9 or newer with `venv` and `ensurepip`, and not a free-threaded build. If you name one, with `--python PATH`, the `SIMPIPE_PYTHON` environment variable, or *Choose interpreter* in the app, simpipe uses exactly that one. Otherwise it tries, in order:

| System | Candidates |
|---|---|
| macOS | `/opt/homebrew/bin/python3`, `/usr/local/bin/python3`, the python.org framework builds (newest first), `python3` on `PATH`, then `/usr/bin/python3` if the Xcode command line tools are installed |
| Windows | the `py -3` launcher, then `python.exe` and `python3.exe` on `PATH`, skipping the Microsoft Store aliases |
| Linux | `python3` on `PATH`, then `/usr/bin/python3` |

When none works, the message lists every candidate and why it was rejected, with what to install: the python.org installer or `brew install python` on macOS, `sudo apt install python3-venv` when `ensurepip` is missing on Debian and Ubuntu, `winget install Python.Python.3.12` on Windows. Microsoft Store Python is not supported; install from python.org.

## Running architectures with Python components

Once Python mode is on, such architectures run like any other:

```shell
simpipe run examples/accel/matmul_cx.s -c mac-soc-py
simpipe gpu kernel.simt -c tile-mma-gpu-py --grid 4 --block 32 ...
```

The command hands the run to the Python environment (`python -m simpipe delegate`), streams its progress and the program's output back, and prints the usual report, JSON and CSV, with one extra section of component measurements. The child process's own output goes to stderr, prefixed `python:`. Ctrl-C stops it cleanly.

A few options need the live engine inside the command and are refused for these architectures with a message: `--pipeview`, `--kanata`, `--cores-report`, `checkpoint` and `simpoint`. Use the [Python API](python.html) (`Simulator.pipeview`, `cores`, `regs`, `read_mem`) for those.

In the **desktop app**, a machine with Python components shows a *Python environment* badge next to the transport. Run starts it at full speed and becomes Stop; Pause, Step and the speed picker are disabled. The Dashboard and the Architecture tab update live from the streamed statistics, and the console shows the program's output. Views that need the live engine (Pipeline, Cores, Registers, Memory) explain that they are not available, and Sweep and Compare point to `Arch.sweep` in Python. Component warnings and errors go to the log panel.

## The trust rule {#trust}

Turning on Python mode does not mean every architecture file may run code. From the command line and the app, every Python component of an architecture, wherever it is declared (`custom.units`, or the `custom_units` that the overrides of an attached GPU set in `gpu.set`), must pass one of these:

1. its module is part of the `simpipe` package (the library's `mac-soc-py`, `tile-mma-gpu-py`, and `simpipe.hw.examples`);
2. its architecture was **installed** into your architectures folder with `simpipe arch install FILE`, `Arch.install()` or the app's *Import architecture file*, each of which lists the modules and folders it will import and asks you first (`--yes` in scripts);
3. you allowed it for this run: `--allow-python` on the command line, or *Run this architecture's Python code* on the sheet the app shows when you open such a file. The app remembers the answer for that file, by its path and contents, and asks again if the file changes.

```text
simpipe: config error: this architecture would run Python code from: `mypkg.mac:MacArray` (/home/me/designs). Run it with `--allow-python`, or install it with `simpipe arch install FILE` (which asks once).
```

A run in the environment imports only the components that passed this check. No environment variable grants trust. The Python API is not subject to this rule: there your own script imports the code. The environment runs Python with `-I`, so components are imported only from the folder their architecture names, the architectures folder and the environment itself, never from the current directory or `PYTHONPATH`.

## Updating simpipe

The environment matches one simpipe version. After an update, the first run that needs it asks (in a terminal) or says how to update it:

```text
Python mode was set up for simpipe 0.1.6; update it to 0.1.7 now? [Y/n]
```

`simpipe python enable --upgrade` does the same at any time, and the app shows its sheet in an *Update* form.

## Turning it off and removing it

```shell
simpipe python disable             # components off; the environment stays for next time
simpipe python disable --remove    # and delete the environment
```

The uninstallers remove the environment too: `install.sh --uninstall` and the `uninstall.ps1` that `install.ps1` writes. They keep your saved architectures and print where they are.

## Offline machines and development builds

`enable` installs from the release of your version. For a build of your own, or a machine without network access, give the files yourself:

```shell
simpipe python enable --wheel dist/simpipe-0.1.7-cp39-abi3-macosx_11_0_arm64.whl
simpipe python enable --find-links /media/usb/wheels --no-index    # a folder with the simpipe and NumPy wheels
```

`SIMPIPE_RELEASES_URL` replaces the release URL (a mirror, or a `file://` folder).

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

`enable` exits with 0 on success and 2 on failure; it is safe to run again, and only one `enable` or `disable` runs at a time. See the [CLI reference](cli.html#python-mode).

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

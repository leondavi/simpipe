# Contributing to simpipe

Thank you for your interest in simpipe. Bug reports, documentation fixes, new
models, instructions and tools are all welcome. simpipe is created and
maintained by David Leon ([leondavi on GitHub](https://github.com/leondavi)), who
reviews every pull request.

- **Questions and bugs:** open an [issue](https://github.com/leondavi/simpipe/issues/new/choose).
  simpipe is deterministic, so the exact command, configuration and program
  usually reproduce a problem exactly.
- **Security problems:** do not open an issue; see [SECURITY.md](SECURITY.md).
- **Larger changes** (a new core or memory model, a new ISA extension, a new
  front end): open an issue first to agree on the design.

Everyone taking part is expected to follow the [code of conduct](CODE_OF_CONDUCT.md).
By contributing you agree that your contribution is licensed under the
project's license, GPL-3.0-or-later.

To find your way around the code, read the
[architecture guide](https://leondavi.github.io/simpipe/guide/architecture.html)
(source: `docs/guide/src/architecture.md`).

## Setting up

You need Rust (1.87 or newer for the engine, the command line and the Python
bindings; 1.96 or newer for the desktop app) and, for the Python package,
Python 3.9 or newer.

```bash
git clone https://github.com/leondavi/simpipe && cd simpipe
cargo build --release                  # simpipe-core and the simpipe command
cargo build --release -p simpipe-ui    # the desktop app
./target/release/simpipe run coremark
```

On Linux the desktop app needs the X11/Wayland development libraries, for
example `sudo apt install libxkbcommon-dev libgtk-3-dev` on Debian and Ubuntu.

Use release builds: the simulator is slow in debug builds, and the tests are
written for `--release`.

### Building on Windows

Everything builds with the MSVC toolchain and nothing else: no MSYS2, Cygwin
or extra C libraries.

1. Tell Git to keep files as committed (the tests expect Unix line endings,
   and Git for Windows converts them by default), then clone:

   ```powershell
   git config --global core.autocrlf false
   git clone https://github.com/leondavi/simpipe; cd simpipe
   ```

2. Install Rust from [rustup.rs](https://rustup.rs) and accept the default
   `x86_64-pc-windows-msvc` toolchain. If the Visual Studio Build Tools are
   missing, the installer offers them; the "Desktop development with C++"
   workload (the MSVC compiler and a Windows SDK) is all that is needed.
3. Build and run, in a new terminal:

   ```powershell
   cargo build --release -p simpipe-cli -p simpipe-ui
   .\target\release\simpipe.exe run coremark
   .\target\release\simpipe-ui.exe
   cargo test --workspace --release
   ```

4. For the Python package, install Python 3.9 or newer (python.org or the
   Microsoft Store), then:

   ```powershell
   py -m venv .venv; .venv\Scripts\Activate.ps1
   pip install maturin pytest numpy
   maturin develop
   python -m pytest -q
   ```

   If PowerShell refuses to run `Activate.ps1`, allow local scripts for your
   account once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

The release build of `simpipe-ui.exe` is a windowed program: it opens no
console, and PowerShell does not wait for it (`Start-Process -Wait` does).
Its icon and version information come from `src_rs/simpipe-ui/build.rs`,
which writes them as a resource file for the MSVC linker. Debug builds keep a
console for messages. Without a GPU (a virtual machine), the app draws in
software; see "Graphics drivers" in the GUI guide for the switches.

From macOS or Linux you can check that the code compiles for Windows without
a Windows machine, since checking does not link:

```bash
rustup target add x86_64-pc-windows-msvc
cargo check --release --workspace --all-targets --target x86_64-pc-windows-msvc
cargo clippy --release --workspace --all-targets --target x86_64-pc-windows-msvc -- -D warnings
```

## Running the tests

```bash
cargo test --workspace --release
```

The OpenCL tests (and a few x86-64 tests that compile C) need an open-source
clang with the SPIR-V backend. Without one they are skipped with a message.
The easiest way to get one is the `ziglang` Python package:

```bash
python3 -m pip install ziglang
export SIMPIPE_CLANG="python3 -m ziglang clang"
cargo test --workspace --release
```

`SIMPIPE_CLANG` may also name any clang that supports `-target spirv64`.
A skipped test prints a `skipped <test>: no clang` line, even through the
test harness's output capture. CI sets `SIMPIPE_REQUIRE_CLANG=1`, which makes
a missing or broken compiler fail these tests instead (pytest too); set it
locally to make sure every OpenCL test really ran.

The Python package is tested against the extension built from your checkout:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install maturin pytest numpy
maturin develop          # builds simpipe._core and installs the package in the venv
pytest -q tests/python
```

## Rebuilding the bundled programs

The executables in `examples/bin` are committed. They are built with zig
0.17.1, pinned in `examples/requirements-build.txt`; the build scripts check
the version, so a rebuild from unchanged sources reproduces every file byte
for byte, and `git status` shows exactly the programs whose sources changed:

```bash
python3 -m pip install -r examples/requirements-build.txt
export CC="python3 -m ziglang cc"
examples/third_party/build.sh && examples/benchmarks/build.sh
examples/multicore/build.sh && examples/hetero/build.sh
```

## Before you open a pull request

Run the same checks as CI (`.github/workflows/ci.yml`):

```bash
cargo fmt --all
cargo clippy --workspace --all-targets --release -- -D warnings
cargo +1.101.0 clippy --workspace --all-targets --release -- -D warnings
cargo +1.87.0 check -p simpipe-core -p simpipe-cli -p simpipe-py
cargo +1.96.0 check -p simpipe-ui
cargo test --workspace --release
```

- **Formatting:** `rustfmt.toml` sets the style (120 columns). Run
  `cargo fmt --all` and do not reformat code you are not changing.
- **Lints:** clippy must be clean with `-D warnings` on both the default
  toolchain and the newer 1.101 clippy, for all targets (tests included).
- **Minimum Rust versions:** `simpipe-core`, `simpipe-cli` and `simpipe-py`
  build with Rust 1.87, so do not use standard-library APIs newer than 1.87 in
  them; `simpipe-ui` needs 1.96. Install the toolchains with
  `rustup toolchain install 1.87.0 1.96.0 1.101.0 --component clippy`.
- **Python:** if you changed `src_py/` or `src_rs/simpipe-py/`, run the Python
  tests too. If you changed a docstring, regenerate the Python API reference
  (see below).
- **Dependencies:** `cargo deny check` (with
  [cargo-deny](https://github.com/EmbarkStudios/cargo-deny)) checks licenses,
  advisories and sources against `deny.toml`. New dependencies must have a
  license compatible with GPL-3.0-or-later.

## Rules for simulator changes

- **Determinism.** The same binary and configuration must give the same
  cycles on any host and with any number of host threads. Do not let host time,
  host randomness, hash-map iteration order or thread scheduling influence
  simulated results; parallel work must merge its results in a fixed order.
  `tests/determinism.rs` checks this.
- **Exact functional execution.** Timing changes must not change a program's
  output, exit code or committed instruction count.
- **Defaults keep results.** Existing results stay the same unless the change
  is a correctness fix. If default behaviour changes, update the affected tests
  and documentation and say so in the pull request.
- **Tests.** Every new feature has tests. For timing, prefer closed-form or
  first-principles expectations, as in
  `src_rs/simpipe-core/tests/timing_validation.rs`, over numbers copied from a
  run.
- **Statistics.** New fields of the statistics structures carry
  `#[serde(default)]`, so result files written by older versions still load.
- **Original, vendor-neutral designs.** Implement published ideas (papers,
  textbooks, open specifications such as RISC-V or JEDEC standards) in your own
  code. Do not copy a vendor's microarchitecture, diagrams, instruction names or
  branding. The GPU uses neutral terms: Compute Unit (CU), Sub-Group (SG),
  Work-Group (WG) and local memory.

## Adding a configuration parameter

Every parameter is a field of the configuration structures (`config.rs`,
`mem/cache.rs`, `mem/dram.rs`, `gpu/config.rs`), so the command line
(`-s key=value`), configuration files, Python and the GUI's configuration editor
all see a new field at once. A new parameter needs:

1. a default that keeps the old behaviour (the structures use
   `#[serde(default)]`, so older configuration files still load);
2. a check in `validate()` whose message names the dotted path, for example
   `ooo.rob_size must be >= 1`;
3. a test of its effect;
4. a description, type and typical range in `docs/tools/config_reference.py`,
   and refreshed preset dumps:

   ```bash
   cargo build --release -p simpipe-cli
   python3 docs/tools/build_docs.py --refresh-config
   ```

   The documentation build fails on any parameter without a description;
5. optionally a label and unit for the GUI in `meta()` in
   `src_rs/simpipe-ui/src/config_editor.rs` (and the values of a new enum in
   `enum_variants()`).

The architecture guide has step-by-step recipes for this and for adding an
instruction, a statistic or a GUI view.

## Documentation

The website and the guides live in `docs/` (see [docs/README.md](docs/README.md)).
Edit the Markdown sources in `docs/guide/src/`, never the generated HTML, then
rebuild and check:

```bash
python3 docs/tools/build_docs.py      # guides and search index
python3 docs/tools/check_links.py     # internal links and anchors
python3 docs/tools/check_contrast.py  # colour contrast in both themes
```

The generated `docs/guide/*.html` files are committed; CI fails if they are
out of date. Two API references are generated from the code:

```bash
python3 docs/tools/python_api.py      # Python API page, from the installed package's docstrings
python3 docs/tools/build_api.py       # rustdoc of simpipe-core into docs/api/ (not committed)
```

Run `python_api.py` after `maturin develop` whenever you change a docstring or
the public Python API, then `build_docs.py`. Write documentation in plain,
direct English, without emojis.

## Profile-guided release builds

The release packages are built with profile-guided optimization (PGO): an
instrumented `simpipe` runs a fixed training set, and the release build lays
out and inlines the code from the merged profile. The results of every
simulation are identical; only the host code changes. On an Apple M4 it
saved 10 to 12% of the host instructions on CoreMark (both ISAs, in-order
and out-of-order), 8% on a tiled GPU matrix multiplication, 4.5% on a 4M
element GPU vector add, 2 to 4% on multicore runs and about 30% on
functional `exec`.

```bash
rustup component add llvm-tools   # llvm-profdata matching rustc's LLVM
scripts/pgo.sh build              # profile + optimized target/release/{simpipe,simpipe-ui}
scripts/pgo.sh profile            # only the profile: target/pgo/simpipe.profdata
RUSTFLAGS="$(scripts/pgo.sh flags)" cargo build --release -p simpipe-cli
```

The training set is `scripts/pgo-train.sh`: bounded runs of the CPU presets
on both ISAs, sampling and warm-up, multicore runs, GPU kernels and a launch
plan, and functional execution (about 10 seconds with a normal build). Keep
it covering the engine's main paths when you add one, and keep every run
short. The Packages workflow (`.github/workflows/packages.yml`) makes the
profile on each release runner (Linux x86-64 and ARM64, Windows x86-64, and
the Apple silicon half of the macOS universal binaries) and falls back to a
normal build, with a warning, if any step fails. To check a change to the
training set, compare `--json` results and host instructions
(`/usr/bin/time -l` on macOS, `perf stat` on Linux) of a PGO and a normal
build: the JSON must be identical apart from host times.

## Commits and pull requests

- Keep a pull request to one topic, and keep unrelated reformatting out of it.
- Write commit messages that say what changed and why, in plain sentences.
- Fill in the pull request template: what changed, how you checked it, and
  the checklist.
- The maintainer keeps the changelog (`CHANGELOG.md`) and the version number;
  describe user-visible changes in the pull request and they will be added at
  release time.

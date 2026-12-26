---
title: API reference
description: Where to find the reference documentation of the simpipe Rust crate (rustdoc), the Python package and the command line, and how to build it locally.
lede: simpipe has three programming interfaces (the Rust engine, the Python package and the command line), and each has a complete reference generated from the code itself. This page tells you where each one lives and which one to start with.
---

## Which one do I need?

Most people never need more than the command line and the Python package. Pick by what you want to do:

| You want to | Use | Start with |
|---|---|---|
| Run programs and kernels, script sweeps in the shell | The command line | [CLI reference](cli.html) |
| Script experiments, sweep parameters into pandas, plot, step a simulation from a notebook | The Python package | [Python guide](python.html), then the [Python API reference](python-api.html) |
| Change a model, add a component, or embed the engine in your own Rust program | The Rust crate `simpipe-core` | [Architecture guide](architecture.html), then the rustdoc reference below |

All three drive the same engine with the same configuration tree, so you can reproduce a result from one in either of the others.

## Python package

The [Python API reference](python-api.html) lists every public module, class, function and property of the `simpipe` package with its signature and documentation. It's generated from the package's docstrings by `docs/tools/python_api.py`, so it always matches the code. For a guided tour with examples, start with the [Python guide](python.html).

In an interactive session, the same documentation is one call away:

```python
import simpipe as sp
help(sp.run)
help(sp.Config)
```

## Rust crate simpipe-core

The engine is the Rust library `simpipe-core`. Its rustdoc reference covers the simulation facade (`sim::Simulation`), the configuration (`config::SimConfig`, `gpu::GpuConfig`), the statistics, the GPU (`gpu::Gpu`) and the building blocks of the models. For the big picture, read the [architecture guide](architecture.html) first: it tells you which module does what.

<p><a class="btn btn--ghost btn--sm" href="../api/index.html">Open the simpipe-core API reference</a></p>

The documentation workflow builds the reference and publishes it with the website. To build it and read it locally:

```shell
python3 docs/tools/build_api.py      # cargo doc, copied to docs/api/
python3 -m http.server -d docs 8000  # then open http://localhost:8000/api/
```

`cargo doc -p simpipe-core --open` gives you the same pages straight from the build directory. The crate isn't published on crates.io, so depend on it by path or git URL:

```toml title="Cargo.toml"
[dependencies]
simpipe-core = { git = "https://github.com/leondavi/simpipe" }
```

Here's a minimal program that runs a bundled assembly example on a preset:

```rust title="main.rs"
use simpipe_core::config::preset;
use simpipe_core::sim::{Program, Simulation};

fn main() -> Result<(), simpipe_core::SimError> {
    let program = Program::from_file("examples/riscv/hello.s")?;
    let mut sim = Simulation::new(preset("ooo-medium").unwrap(), &program, &[])?;
    let stats = sim.run()?;
    println!("{} instructions in {} cycles (IPC {:.3})", stats.insts, stats.cycles, stats.ipc);
    Ok(())
}
```

`run` goes to the end in one call. To watch a simulation as it goes, call `step(max_cycles)` in a loop instead and look at the machine between steps:

- `cores_snapshot()` gives every core and thread (the data behind the GUI's Cores tab);
- `thread_snapshot()` gives the threads of a multithreaded process;
- `stats()` gives the statistics so far.

A GPU launch works the same way. `Gpu::begin_launch` returns a `LaunchRun` that you `step`, calling `cores_snapshot()` and `barrier_waits()` in between. `Gpu::launch` and `Gpu::launch_cooperative` run a whole launch at once.

## Command line

The [CLI reference](cli.html) documents every subcommand and option. The installed command also documents itself: `simpipe --help`, `simpipe <command> --help`, and `simpipe manpage` for a man page (on macOS and Linux the packages install it, so `man simpipe` works too).

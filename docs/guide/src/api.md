---
title: API reference
description: Where to find the reference documentation of the simpipe Rust crate (rustdoc), the Python package and the command line, and how to build it locally.
lede: simpipe has three programming interfaces - the Rust engine, the Python package and the command line. Each has a complete reference generated from the code itself.
---

## Python package

The [Python API reference](python-api.html) lists every public module, class, function and property of the `simpipe` package with its signature and documentation. It is generated from the package's docstrings by `docs/tools/python_api.py`. Start with the [Python guide](python.html) for a tour with examples.

In an interactive session, the same documentation is one call away:

```python
import simpipe as sp
help(sp.run)
help(sp.Config)
```

## Rust crate simpipe-core

The engine is the Rust library `simpipe-core`. Its rustdoc reference covers the simulation facade (`sim::Simulation`), the configuration (`config::SimConfig`, `gpu::GpuConfig`), the statistics, the GPU (`gpu::Gpu`) and the building blocks of the models. Read the [architecture guide](architecture.html) first for the big picture.

<p><a class="btn btn--ghost btn--sm" href="../api/index.html">Open the simpipe-core API reference</a></p>

The reference is built by the documentation workflow and published with the website. To build and read it locally:

```shell
python3 docs/tools/build_api.py      # cargo doc, copied to docs/api/
python3 -m http.server -d docs 8000  # then open http://localhost:8000/api/
```

`cargo doc -p simpipe-core --open` gives the same pages straight from the build directory. The crate is not published on crates.io; depend on it by path or git URL:

```toml title="Cargo.toml"
[dependencies]
simpipe-core = { git = "https://github.com/leondavi/simpipe" }
```

A minimal program that runs a bundled assembly example on a preset:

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

## Command line

The [CLI reference](cli.html) documents every subcommand and option. The installed command also documents itself: `simpipe --help`, `simpipe <command> --help`, and `simpipe manpage` for a man page.

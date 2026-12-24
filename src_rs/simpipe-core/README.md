# simpipe-core

The engine of [simpipe](https://leondavi.github.io/simpipe/), a cycle-level
CPU and GPU micro-architecture simulator.

- Functional-first ISA frontends run unmodified, statically linked RISC-V
  (RV64GC) and x86-64 Linux programs, with Linux system calls emulated.
- Timing models: a multithreaded in-order pipeline and a detailed
  out-of-order core, with caches, prefetchers, branch predictors and a DRAM
  controller.
- An open SIMT GPU with its own assembly language and an OpenCL C path.
- Deterministic: the same program and configuration give the same cycle
  count on any host and any thread count.

```rust
use simpipe_core::config::preset;
use simpipe_core::sim::{Program, Simulation};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cfg = preset("ooo-medium").expect("a built-in preset");
    let program = Program::from_file("examples/riscv/dep_chain.s")?;
    let stats = Simulation::new(cfg, &program, &[])?.run()?;
    println!("{} cycles, {} instructions, IPC {:.2}", stats.cycles, stats.insts, stats.ipc);
    Ok(())
}
```

The `simpipe` command line tool is in the
[simpipe-cli](https://crates.io/crates/simpipe-cli) crate. The desktop app,
the Python package, installers and the guide are at
<https://leondavi.github.io/simpipe/>.

License: GPL-3.0-or-later. Author: David Leon.

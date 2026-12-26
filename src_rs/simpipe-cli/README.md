# simpipe-cli

The `simpipe` command of [simpipe](https://leondavi.github.io/simpipe/), a
cycle-level CPU and GPU micro-architecture simulator. It runs unmodified,
statically linked RISC-V and x86-64 Linux programs and GPU kernels on
configurable in-order and out-of-order cores, caches, branch predictors,
DRAM and an open SIMT GPU, and reports cycles, IPC and detailed statistics.

```shell
cargo install simpipe-cli
simpipe run program.elf -p ooo-medium          # a statically linked RISC-V or x86-64 program
simpipe run kernel.s -s ooo.rob_size=256       # an assembly file, with a configuration override
simpipe sweep program.elf --param ooo.rob_size=64,128,256
simpipe completions zsh > ~/.zfunc/_simpipe    # shell completions; `simpipe manpage` for the manual
```

`cargo install` builds only the command. The installers on the website also
include the desktop app and the bundled benchmarks, so that
`simpipe run coremark` works right away; with `cargo install`, point
`SIMPIPE_EXAMPLES` at a checkout of the repository (the folder that contains
`examples/`) for the same.

`SIMPIPE_HOME` is a different folder: where simpipe keeps your data (Python
mode's environments and state, saved architectures and programs). It
defaults to the per-user data folder (`~/Library/Application Support/simpipe`
on macOS, `~/.local/share/simpipe` on Linux, `%APPDATA%\simpipe` on Windows);
do not point it at a checkout.

Guide: <https://leondavi.github.io/simpipe/guide/>.
License: GPL-3.0-or-later. Author: David Leon.

# Heterogeneous CPU + GPU simulation

A CPU program can drive the simulated GPU in the same simulation: it allocates device memory, copies data, launches kernels and waits for them, while the CPU cores and the GPU share one clock and one DRAM. This shows the whole picture of an accelerated program: copy costs, CPU time spent waiting, and the CPU and GPU slowing each other down in memory.

## Quick start

```bash
simpipe run hetero_demo --gpu-preset edu-small
```

`hetero_demo` is a bundled RISC-V program ([`examples/hetero/hetero_demo.c`](https://github.com/leondavi/simpipe/blob/master/examples/hetero/hetero_demo.c)). It runs the bundled `vector_add` and `reduce_shared` kernels and a kernel embedded in the program as a string, and checks every result on the CPU:

```text
vector_add: 2048 elements, ok (waited ... cycles)
reduce_shared: sum ..., expected ..., ok
stream_sum: 512 threads, ok
all results correct
```

After the CPU report, simpipe prints one line per kernel. With `--json FILE` the results have a `gpu` section: every kernel's statistics, every command the program queued with its stream and its submit, start and end cycles, and the host-link counters.

Any GPU preset works, and `--gpu-set KEY=VALUE` changes the GPU configuration (for example `--gpu-set l2_slices=4`). In a configuration file the same is

```toml
[gpu]
preset = "edu-small"
set = ["l2_slices=4"]
```

## The host interface

The program talks to the device through a handful of simpipe system calls. [`examples/hetero/simpipe_gpu.h`](https://github.com/leondavi/simpipe/blob/master/examples/hetero/simpipe_gpu.h) wraps them for C on RISC-V and x86-64:

| Function | What it does |
|---|---|
| `simpipe_gpu_alloc(bytes)` | Allocate zeroed device memory; returns a 32-bit device address (0 if there is no GPU) |
| `simpipe_gpu_kernel(text, name)` | Load a kernel: a bundled kernel by name (`"vector_add"`, `"reduce_shared.simt"`) or SIMT assembly text; returns a kernel id |
| `simpipe_gpu_upload(stream, dst, src, bytes)` | Queue a copy from host memory to the device. The host data is read at once, so the buffer can be reused right away |
| `simpipe_gpu_download(stream, dst, src, bytes)` | Queue a copy from the device to host memory |
| `simpipe_gpu_launch1d(stream, k, groups, wg, params, n)` | Queue a launch of `groups` WGs of `wg` threads with `n` 32-bit parameters (`simpipe_gpu_launch` takes 3-D sizes) |
| `simpipe_gpu_query(stream)` | 1 if everything queued on the stream (-1: on every stream) has finished, else 0 |
| `simpipe_gpu_sync(stream)` | Wait for a stream by polling `simpipe_gpu_query` |
| `simpipe_gpu_cycle()` | The current cycle of the shared clock |

```c
#include "simpipe_gpu.h"

simpipe_dptr da = simpipe_gpu_alloc(sizeof a), db = simpipe_gpu_alloc(sizeof b), dc = simpipe_gpu_alloc(sizeof c);
int k = simpipe_gpu_kernel("vector_add", NULL);
simpipe_gpu_upload(0, da, a, sizeof a);
simpipe_gpu_upload(0, db, b, sizeof b);
uint32_t p[4] = {da, db, dc, N};
simpipe_gpu_launch1d(0, k, (N + 255) / 256, 256, p, 4);
simpipe_gpu_download(0, c, dc, sizeof c);
simpipe_gpu_sync(0);   /* c now holds a + b */
```

Work is queued on streams 0 to 7 and runs asynchronously, with the semantics of the GPU's [streams](gpu-simt.html#streams-timed-copies-and-launch-plans): commands of one stream run in order, different streams overlap, copies take time on the host link. A download's data is written to host memory when a query of its stream reports it finished, so always sync before reading downloaded data. Without a GPU every call returns `-ENOSYS` and `simpipe_gpu_alloc` returns 0, so a program can detect it.

Build programs as static RISC-V Linux executables, as [`examples/hetero/build.sh`](https://github.com/leondavi/simpipe/blob/master/examples/hetero/build.sh) does:

```bash
zig cc -target riscv64-linux-musl -static -O2 -o prog prog.c
simpipe run prog --gpu-preset edu-small
```

## One clock

The CPU cores and the GPU run in lockstep on one clock: every cycle, the simulator first simulates the GPU up to that cycle and then the cores. The GPU therefore runs at the CPU's clock frequency (`freq_ghz`). While the GPU is idle, or only copies are in flight, cycles in which nothing happens are skipped as usual. Runs are deterministic: the same program and configuration give the same cycles on any host.

Waiting is polling: `simpipe_gpu_sync` calls the query until it succeeds, so a core that waits keeps executing instructions, as a driver spinning on a completion flag does. The CPU statistics include those cycles.

## One DRAM

The GPU's L2 misses go to the CPU's DRAM. Its configuration is the CPU's `mem.dram`; the GPU preset's own `dram` section is not used. Device memory is a separate region of the same channels, so CPU and GPU requests compete for the same banks, row buffers and buses. Run the demo's second mode to see it:

```bash
simpipe run hetero_demo --gpu-preset edu-small -- contend
```

It times a memory-bound CPU loop (one load per 64-byte line of a 4 MiB array) first alone, then while a GPU kernel streams through 4 MiB of device memory eight times:

```text
cpu loop alone: ... cycles
cpu loop with gpu: ... cycles
```

The second loop is slower because half of the DRAM bandwidth now goes to the GPU. Each kernel's `dram` statistics count the shared DRAM's activity while the kernel ran, the CPU's traffic included; the CPU report's DRAM statistics count everything.

## Statistics of the GPU kernels

Each kernel's statistics describe the DRAM it really uses: its roofline's DRAM peak is the CPU's DRAM (`mem.dram` at `freq_ghz`), and its `dram` counters are the shared DRAM's activity while it ran. At the end of a kernel the dirty L2 lines are written back to the shared DRAM, queued behind whatever the CPU is doing; the CPU's queued writes are not forced out, so `l2_flush_cycles` is 0.

The device calls check their arguments: sizes beyond the device address space (3.5 GiB of reservations), copies over 256 MiB or outside allocated memory, more than 1 GiB of uploads queued at once, WGs over 4096 threads, grids over 2^32 WGs or fewer parameters than the kernel reads return an error code (`-ENOMEM` or `-EINVAL`) instead of stopping the simulation.

## Simplifications

* One clock for CPU and GPU, no clock domains.
* Host-device copies use the GPU's `host_link` timing and are not DRAM traffic.
* Downloads land in the memory of the thread that queries the stream; the device is shared by all hardware threads of the simulation.
* If the program exits with GPU work still queued, that work is dropped.

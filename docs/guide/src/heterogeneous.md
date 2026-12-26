---
title: CPU + GPU simulation
description: Run a RISC-V program that drives the simulated GPU in the same simulation - device memory, copies, kernel launches and streams - with the CPU and GPU sharing one clock and one DRAM.
lede: Most accelerated programs spend part of their time on the CPU, copying data and waiting for the device. In heterogeneous mode a CPU program drives the simulated GPU itself - it allocates device memory, copies data, launches kernels and waits for them - while the cores and the GPU share one clock and one DRAM. You see the whole picture: what the copies cost, how long the CPU waits, and how the two slow each other down in memory.
---

## Quick start

```shell
simpipe run hetero_demo --gpu-preset edu-small
```

`hetero_demo` is a bundled RISC-V program ([`examples/hetero/hetero_demo.c`](https://github.com/leondavi/simpipe/blob/master/examples/hetero/hetero_demo.c)). It runs the bundled `vector_add` and `reduce_shared` kernels plus a kernel embedded in the program as a string, and checks every result on the CPU:

```output
vector_add: 2048 elements, ok (waited 10234 cycles)
reduce_shared: sum 16772773, expected 16772773, ok
stream_sum: 512 threads, ok
all results correct
```

After the usual CPU report, simpipe adds one line per kernel:

```output
GPU edu-small: 3 kernels, 4 uploads (65536 B), 3 downloads (10244 B)
  vector_add                 2698 cycles  IPC 0.451  L2 hit 0.0%  DRAM reads 512
  reduce_shared              6180 cycles  IPC 3.537  L2 hit 2.3%  DRAM reads 1025
  stream_sum                 5826 cycles  IPC 0.428  L2 hit 0.0%  DRAM reads 512
```

With `--json FILE` the results gain a `gpu` section: every kernel's statistics, every command the program queued (with its stream and its submit, start and end cycles) and the host-link counters.

Any GPU preset works, and `--gpu-set KEY=VALUE` changes the GPU's configuration, for example `--gpu-set l2_slices=4`. In a configuration file the same reads:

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
| `simpipe_gpu_query(stream)` | 1 if everything queued on the stream (-1: on every stream) has finished, else 0; `-EIO` once if a kernel on it failed |
| `simpipe_gpu_sync(stream)` | Wait for a stream by polling `simpipe_gpu_query`; returns 0, or `-EIO` if a kernel on it failed |
| `simpipe_gpu_cycle()` | The current cycle of the shared clock |

A vector add from the CPU side looks like any accelerator program:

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

Work goes on streams 0 to 7 and runs asynchronously, with the semantics of the GPU's [streams](gpu-simt.html#streams-timed-copies-and-launch-plans): commands of one stream run in order, different streams overlap, and copies take time on the host link. A download's data lands in host memory when a query of its stream reports it finished, so always sync before you read downloaded data. Without a GPU every call returns `-ENOSYS` and `simpipe_gpu_alloc` returns 0, so a program can tell and fall back to the CPU.

Build programs as static RISC-V Linux executables, as [`examples/hetero/build.sh`](https://github.com/leondavi/simpipe/blob/master/examples/hetero/build.sh) does:

```shell
zig cc -target riscv64-linux-musl -static -O2 -o prog prog.c
simpipe run prog --gpu-preset edu-small
```

## One clock

The CPU cores and the GPU run in lockstep on one clock: every cycle, simpipe first advances the GPU to that cycle and then the cores. The GPU therefore runs at the CPU's frequency (`freq_ghz`). While the GPU is idle, or only copies are in flight, cycles in which nothing happens are skipped as usual. Runs are deterministic: the same program and configuration give the same cycles on any host.

Waiting is polling. `simpipe_gpu_sync` calls the query until it succeeds, so a waiting core keeps executing instructions, the way a driver spins on a completion flag, and the CPU statistics include those cycles. The `waited 10234 cycles` in the demo's first line is exactly that time.

## One DRAM

The GPU's L2 misses go to the CPU's DRAM. Its configuration is the CPU's `mem.dram`; the GPU preset's own `dram` section is not used. Device memory is a separate region of the same channels, so CPU and GPU requests compete for the same banks, row buffers and buses. The demo's second mode shows it:

```shell
simpipe run hetero_demo --gpu-preset edu-small -- contend
```

It times a memory-bound CPU loop (one load per 64-byte line of a 4 MiB array), first alone and then while a GPU kernel streams through 4 MiB of device memory eight times:

```output
cpu loop alone: 228429 cycles
cpu loop with gpu: 236973 cycles
gpu still running after the loop: yes
gpu result ok, checksum 51538821120
```

The loop runs about 4% slower the second time, because the GPU's traffic now takes turns with it at the shared DRAM; the third line confirms that the two really overlapped. This mode simulates almost 14 million cycles, so give it several seconds.

## Statistics of the GPU kernels

Each kernel's statistics describe the DRAM it actually shares. Its roofline's DRAM peak is the CPU's DRAM (`mem.dram` at `freq_ghz`), and its `dram` counters are the shared DRAM's activity while the kernel ran, the CPU's traffic included; the CPU report's DRAM statistics count everything. When a kernel ends, its dirty L2 lines are written back to the shared DRAM, queued behind whatever the CPU is doing. The CPU's queued writes are not forced out, so `l2_flush_cycles` is 0.

The statistics (`gpu` in the CPU's JSON report) keep the full statistics of the first 256 launches in `kernels`, without their per-CU timelines; a program that launches kernels in a loop would otherwise make the simulator hold about 15 KB per launch. Every launch counts in `launches`, in `kernel_totals` (launches, cycles, SG and thread instructions and DRAM reads and writes per kernel) and in `energy`.

The GPU's `energy` adds up the activity (dynamic) energy of every launch, but counts the device's static energy and its CU clock energy once, over the cycles in which at least one kernel ran: the union of the launches' busy intervals, which is also its `seconds`. Kernels that overlap on several streams therefore share the device's static power instead of each paying for all of it, and the average power rises with the overlap. Launches that never overlap (one stream, or streams used one after the other) give exactly the sum of their own energy reports. The shared DRAM's energy is in the CPU's report.

The device calls check their arguments. Sizes beyond the device address space (3.5 GiB of reservations), copies over 256 MiB or outside one allocation, more than 1 GiB of uploads queued at once, more than 1 GiB of downloads queued or finished and not yet collected with a query, WGs over 4096 threads, grids over 2^32 WGs, WGs that do not fit on a CU (registers, local memory), kernels that use `grid.sync` (heterogeneous mode has no cooperative launch) or fewer parameters than the kernel reads return an error code (`-ENOMEM` or `-EINVAL`), and a null or inaccessible host pointer (including a null parameter pointer with parameters to read) returns `-EFAULT`, instead of stopping the simulation.

A kernel that fails while it runs, with an out-of-bounds access or a deadlock at a barrier, does not stop the simulation either. The launch ends where it failed, its stream goes on with its next command, and the first query that finds the stream finished returns `-EIO` instead of 1, once (`simpipe_gpu_sync` returns it; a query of all streams reports a failure on any of them). The failed launches, with their stream, cycle and error, are listed in the GPU report and in `failed` in the JSON statistics; they do not count in `launches`. If the GPU still stops a run with an error, simpipe prints the program's output and the CPU and GPU reports before the error.

## Simplifications

* One clock for CPU and GPU, no clock domains.
* Host-device copies use the GPU's `host_link` timing and are not DRAM traffic.
* Downloads land in the memory of the thread that queries the stream; the device is shared by all hardware threads of the simulation.
* If the program exits with GPU work still queued, that work is dropped.

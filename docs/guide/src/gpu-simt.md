---
tabs: true
title: GPU programming with SIMT
description: A hands-on tutorial for simpipe's open SIMT GPU - thread indexing, predication, global and local memory, work-group barriers, collectives and grid-wide synchronization, memory scopes, divergence, sub-group shuffles, atomics, occupancy, coalescing, bank conflicts, the matrix unit, profiling and the roofline, L2 slices and streams - plus an ISA quick reference.
lede: simpipe's GPU is an open SIMT (single instruction, multiple threads) machine in the style of contemporary GPUs, built for learning and research. You program it in `.simt`, a small, readable virtual assembly language, or in OpenCL C. This tutorial starts with your first kernel and works up to the synchronization and optimizations that matter on every GPU. Every number on this page comes from simpipe, and every command reproduces it.
---

<!-- tab: Getting started -->

## The execution model in one minute

A **kernel** is a function that many threads run at the same time. You launch it on a **grid** of **Work-Groups (WGs)**; every WG has the same number of **threads**. Grids and WGs can be one-, two- or three-dimensional.

<figure class="diagram">
<svg viewBox="0 0 760 250" role="img" aria-labelledby="em-t em-d">
<title id="em-t">Grid, work-groups, sub-groups and threads</title>
<desc id="em-d">A grid is made of work-groups (WGs). Each WG runs on one compute unit (CU) and is split into sub-groups (SGs) of 32 threads. An SG executes one instruction at a time for all its active lanes.</desc>
<rect x="1" y="20" width="300" height="210" rx="12" class="a-box"/>
<text x="16" y="44" class="a-h">GRID</text>
<g>
<rect x="18" y="58" width="80" height="70" rx="8" class="d-violet"/><text x="58" y="98" text-anchor="middle" class="a-t">WG 0</text>
<rect x="110" y="58" width="80" height="70" rx="8" class="d-violet"/><text x="150" y="98" text-anchor="middle" class="a-t">WG 1</text>
<rect x="202" y="58" width="80" height="70" rx="8" class="d-violet"/><text x="242" y="98" text-anchor="middle" class="a-t">WG 2</text>
<rect x="18" y="140" width="80" height="70" rx="8" class="d-violet"/><text x="58" y="180" text-anchor="middle" class="a-t">WG 3</text>
<rect x="110" y="140" width="80" height="70" rx="8" class="d-violet"/><text x="150" y="180" text-anchor="middle" class="a-t">...</text>
</g>
<path d="M302 93H350" class="a-line"/><path d="M344 88l7 5-7 5" class="a-line"/>
<rect x="354" y="20" width="404" height="210" rx="12" class="a-box a-box--gpu"/>
<text x="370" y="44" class="a-h a-h--gpu">ONE WG ON A CU</text>
<text x="370" y="72" class="a-m">SG 0  (threads 0-31)</text>
<g transform="translate(540,60)">
<rect x="0" y="0" width="200" height="16" rx="3" class="d-acc"/>
</g>
<text x="370" y="104" class="a-m">SG 1  (threads 32-63)</text>
<g transform="translate(540,92)"><rect x="0" y="0" width="200" height="16" rx="3" class="d-acc"/></g>
<text x="370" y="136" class="a-m">SG 2  (threads 64-95)</text>
<g transform="translate(540,124)"><rect x="0" y="0" width="200" height="16" rx="3" class="d-acc"/></g>
<text x="370" y="168" class="a-m">...</text>
<text x="370" y="204" class="a-m">An SG runs one instruction for all active lanes at once.</text>
<text x="370" y="222" class="a-m">WGs share the CU's registers and local memory.</text>
</svg>
<figcaption>A WG runs on one Compute Unit (CU) and is split into Sub-Groups (SGs) of 32 threads (8 on edu-tiny).</figcaption>
</figure>

The hardware runs threads in groups called **Sub-Groups (SGs)**. An SG executes one instruction at a time for all of its active **lanes**. Each WG runs on one **Compute Unit (CU)**, which holds the registers, the **local memory** and the SG schedulers that its WGs share. Most of GPU performance comes down to two things: keeping SGs busy (enough of them, with enough independent work) and keeping their memory accesses compact.

If you know OpenCL, you already know the terms: a *work-item* is a thread, a *sub-group* is an SG, a *work-group* is a WG, and `__local` memory is the CU's local memory. "Local memory" follows OpenCL here: it is the fast scratchpad shared by the threads of one WG, not per-thread spill memory as in some other GPU programming models. The ISA uses the same terms (`%sgid`, `%wgid`, `.local`, `barrier.wait`, ...; older spellings are still accepted, see [Legacy spellings](#legacy-spellings)). The configuration keys and the statistics keep their historical names (`num_sms`, `max_warps_per_sm`, `warp_insts`, ...); this guide explains each one in the terms above.

## Your first kernel: vector add

Every thread adds one pair of elements, `c[i] = a[i] + b[i]`. Here is the complete kernel, `examples/gpu/vector_add.simt`:

```simt title="vector_add.simt"
.kernel vector_add
    ld.arg r0, [0]              // a
    ld.arg r1, [1]              // b
    ld.arg r2, [2]              // c
    ld.arg r3, [3]              // n

    // global thread index: i = wgid.x * wgsize.x + lid.x
    mov r4, %wgid.x
    mov r5, %wgsize.x
    mov r6, %lid.x
    mad.u32 r7, r4, r5, r6

    // threads past the end of the array do nothing
    cmp.ge.u32 p0, r7, r3
    @p0 exit

    shl r8, r7, 2               // byte offset = i * 4
    add r9, r0, r8
    add r10, r1, r8
    add r11, r2, r8
    ld.global.f32 r12, [r9]
    ld.global.f32 r13, [r10]
    add.f32 r14, r12, r13
    st.global.f32 [r11], r14
    exit
```

Launch it on 1024 elements: 4 WGs of 256 threads (`--block` sets the WG size; `--wg` is an alias). `a` starts as 0, 1, 2, ... (`iota`), `b` as all ones, and `c` as zeros:

```shell
simpipe gpu examples/gpu/vector_add.simt --grid 4 --block 256 \
    --buffer f32:1024:iota --buffer f32:1024:ones --buffer f32:1024:zero --scalar 1024
```

```output
kernel vector_add  grid [4, 1, 1] WG [256, 1, 1]
cycles 998  SG-insts 608  IPC 0.609  SIMD eff 100.0%
occupancy achieved 22.4% / theoretical 100.0% (limited by SGs, 4 WGs/CU)
global ld/st 64/32  transactions 256/128  coalescing 100.0%  local bank conflicts 0
L1 hit 0.0%  L2 hit 0.0%  DRAM reads 256 writes 128
L2 write-back at end: 128 lines in 222 cycles (not in the cycle count)
issue slots: issued 7.6% scoreboard 2.6% memory 60.1% pipeline 3.9% mem_throttle 0.0% barrier 0.0% idle 20.9% drained 4.8%

buffer 0 (f32[1024]): [0, 1, 2, 3, 4, 5, 6, 7, ...]
buffer 1 (f32[1024]): [1, 1, 1, 1, 1, 1, 1, 1, ...]
buffer 2 (f32[1024]): [1, 2, 3, 4, 5, 6, 7, 8, ...]
```

`c` holds 1, 2, 3, ..., which is correct. The summary already tells a story. SIMD efficiency is 100%, so there is no divergence. Coalescing is 100% too, because neighbouring threads read neighbouring words. (The figure is the bytes the lanes request over the sector bytes moved, so a broadcast load, where many lanes read the same word as `matmul_naive.simt` does with its rows of A, can exceed 100%.)

Meanwhile, 60% of the issue slots wait for memory. Vector add does one addition per 12 bytes moved, so it is memory bound, as it should be. Most of the 21% *idle* slots are launch overhead: every launch spends its first 200 cycles (`kernel_launch_latency`) setting up the grid before the first WG starts. The 128 DRAM writes are the result `c`, written back from the L2 when the kernel ends. The rest of this page explains each of these numbers.

:::tip Try it in the GUI
Open `examples/gpu/vector_add.simt` in the desktop app (or pick *vector add* from the GPU programs). The Kernel tab shows the listing, the Launch tab the grid and buffers, and the GPU Dashboard every statistic with explanations.
:::

<!-- tab: Indexing and memory -->

## Thread indexing

Each thread finds its work through special registers:

| Register | Meaning |
|---|---|
| `%lid.x`, `%lid.y`, `%lid.z` | Thread index within its WG |
| `%wgsize.x`, `.y`, `.z` | WG size |
| `%wgid.x`, `.y`, `.z` | WG index within the grid |
| `%nwg.x`, `.y`, `.z` | Grid size, in WGs |
| `%gid.x`, `.y`, `.z` | Global index: `%wgid * %wgsize + %lid` in that dimension |
| `%lane`, `%sgid`, `%sgsize`, `%cuid` | Lane in the SG, SG slot, SG size, CU index |
| `%clock` | Current cycle (low 32 bits) |

The global index of a 1-D launch is `wgid.x * wgsize.x + lid.x`, which `mad.u32` computes in one instruction. `%gid.x` holds it ready-made: reading a special register is one `mov`, one ALU instruction, where the idiom takes three `mov`s and a `mad`. The examples spell the idiom out, as OpenCL kernels compile to it. For a 2-D problem such as a matrix, compute a row and a column (from `examples/gpu/matmul_naive.simt`):

```simt
    mov r4, %wgid.y
    mov r5, %wgsize.y
    mov r6, %lid.y
    mad.u32 r7, r4, r5, r6          // row = wgid.y * wgsize.y + lid.y
    mov r4, %wgid.x
    mov r5, %wgsize.x
    mov r6, %lid.x
    mad.u32 r8, r4, r5, r6          // col = wgid.x * wgsize.x + lid.x
```

and launch with two-dimensional grid and WG sizes: `--grid 4,4 --block 16,16` covers a 64 x 64 matrix.

:::note Always guard the end
Grids come in whole WGs, so the last WG often has threads past the end of the data. Compare the index with the size and `exit` early, as `vector_add` does. An access outside an allocation stops the launch with an error naming the kernel line, WG and thread.
:::

## Parameters

A launch passes a list of 32-bit words. `ld.arg rD, [i]` reads word `i`. Buffers are passed as their device address, integers as themselves, and floats as their bit pattern:

| From | How to pass |
|---|---|
| CLI | `--buffer TYPE:COUNT:INIT` for buffers, `--scalar 1024` for a `u32`, `--scalar 2.0` for an `f32` (the decimal point matters). Buffers come first, then scalars |
| Python | `dev.launch(k, grid, block, args=[x, y, 1024, 2.0])`: any order; `float` values are converted to `f32` bits |
| GUI | The Launch tab: buffers first, then a list of scalars |

Registers hold raw 32 bits; the instruction's type suffix says how to read them: `.u32`, `.s32`, `.f32` or `.b32`. `add.f32 r14, r12, r13` adds them as floats, `add.u32` as integers. When the type is omitted it is `.u32`.

## Predication

Every instruction can be guarded by a predicate register (`p0` to `p7`): `@p0 add ...` runs only in lanes where `p0` is true, and `@!p0` only where it is false. `cmp` sets a predicate from a comparison, and `sel` picks one of two values without any branch:

```simt
    cmp.lt.f32 p1, r12, 0.0         // p1 = (x < 0)
    @p1 mov.f32 r12, 0.0            // ReLU: negative values become 0
    sel.u32 r6, 40, 24, p0          // r6 = p0 ? 40 : 24
```

Predication is how short `if` statements avoid divergence entirely, as the next sections show.

## Global and local memory

| Space | Scope | Speed | Instructions |
|---|---|---|---|
| **global** | All threads, persists across launches | Slow: through the L1, the L2 and DRAM | `ld.global`, `st.global`, `atom.global` |
| **local** | One WG; reserved with `.local BYTES` | Fast on-chip scratchpad in the CU, banked | `ld.local`, `st.local`, `atom.local` |
| **arg** | Read-only launch arguments | ALU latency | `ld.arg` |

Local memory lets a WG load data from global memory once and reuse it many times. In the ISA it is the `.local` state space: the `.local` directive reserves it and `ld.local`/`st.local` access it. The classic example is matrix multiplication: `matmul_naive.simt` reads every operand from global memory, while `matmul_tiled.simt` stages 16 x 16 tiles in local memory. For a 64 x 64 multiplication:

```shell
simpipe gpu examples/gpu/matmul_naive.simt --grid 4,4 --block 16,16 \
    --buffer f32:4096:ones --buffer f32:4096:ones --buffer f32:4096:zero --scalar 64
simpipe gpu examples/gpu/matmul_tiled.simt --grid 4,4 --block 16,16 \
    --buffer f32:4096:ones --buffer f32:4096:ones --buffer f32:4096:zero --scalar 64
```

| Kernel | Global loads | Load transactions | L1 hit rate | Cycles |
|---|---|---|---|---|
| `matmul_naive` | 16,384 | 32,768 | 47.2% | 24,024 |
| `matmul_tiled` | 1,024 | 4,096 | 34.4% | 20,608 |

Tiling cuts global load instructions by 16 times and sector transactions by 8 times. At this small size, the L1 cache rescues the naive version, so it takes only 17% more cycles. The traffic difference is what grows, with the matrix size and on GPUs with smaller caches. Try `-p edu-tiny`, or a larger matrix.

<!-- tab: Synchronization -->

## Barriers

The threads of a WG often need to wait for each other: after writing local memory, for example, and before reading what other threads wrote. `barrier.wait` is a WG-wide barrier: no SG continues until every live SG of the WG has arrived. SGs that have already exited do not count, so an early `exit` cannot deadlock a barrier.

This section walks you through the whole synchronization toolbox, from the cheapest tool to the widest: barriers and what they cost, collectives that compute across the WG, fences and memory scopes, a barrier for the whole grid, and what simpipe tells you when synchronization goes wrong.

`examples/gpu/reduce_shared.simt` sums 256 values per WG with a tree in local memory. Each step halves the number of active threads, with a barrier between steps (a WG whose size is not a power of two first folds its last elements into the first ones, in a step not shown here):

```simt
    clz.b32 r10, r5
    shr r10, 0x40000000, r10    // s = p / 2, p = largest power of two <= wgsize
    ...
    shl r9, r3, 2               // my local slot = lid * 4
    st.local.u32 [r9], r7
    barrier.wait
    ...
LOOP:
    cmp.eq.u32 p1, r10, 0
    @p1 bra DONE
    cmp.lt.u32 p2, r3, r10      // active if lid < s
    @!p2 bra SKIP
    add r11, r3, r10
    shl r11, r11, 2
    ld.local.u32 r12, [r11]     // sdata[lid + s]
    ld.local.u32 r13, [r9]      // sdata[lid]
    add r13, r13, r12
    st.local.u32 [r9], r13
SKIP:
    barrier.wait
    shr r10, r10, 1
    bra LOOP
```

```shell
simpipe gpu examples/gpu/reduce_shared.simt --grid 16 --block 256 \
    --buffer u32:4096:ones --buffer u32:1:zero --scalar 4096
```

```output
kernel reduce_shared  grid [16, 1, 1] WG [256, 1, 1]
cycles 2557  SG-insts 11440  IPC 4.474  SIMD eff 96.2%
occupancy achieved 70.1% / theoretical 100.0% (limited by SGs, 4 WGs/CU)
global ld/st 128/0  transactions 512/0  coalescing 100.0%  local bank conflicts 0
L1 hit 0.0%  L2 hit 2.3%  DRAM reads 513 writes 1
L2 write-back at end: 1 lines in 98 cycles (not in the cycle count)
barriers 144  arrival skew mean 81.7 max 876  SG wait 55557 cycles  release latency 0  fence drain 0
issue slots: issued 55.9% scoreboard 13.3% memory 6.1% pipeline 5.1% mem_throttle 0.0% barrier 4.8% idle 10.6% drained 4.2%

buffer 0 (u32[4096]): [1, 1, 1, 1, 1, 1, 1, 1, ...]
buffer 1 (u32[1]): [4096]
```

The sum is 4096, as expected. The `barriers` line says how the synchronization went. The 16 WGs passed 144 barrier instances (9 each). On average 81.7 cycles separate the first and the last SG arriving at an instance (the *arrival skew*), and the SGs spent 55,557 SG-cycles waiting in total. Yet only 4.8% of the issue slots are lost to barriers. That's because a slot counts as a barrier stall only when every SG its scheduler could issue from waits at a barrier. While some SGs wait, the others keep the schedulers busy.

### Barrier timing

A barrier instance completes when its last SG arrives, at cycle `t`. The waiting SGs resume at

```text
resume = max(t, drain) + 1 + barrier.release_latency
```

Two terms can delay the release:

- `barrier.release_latency` (default 0) is the cost of the barrier unit's release signal, paid once per instance. Set it to see how sensitive a kernel is to barrier cost: with `-s barrier.release_latency=20`, `reduce_shared` adds 2,880 cycles of release latency over its 144 instances and takes 2,639 cycles instead of 2,557.
- `drain` only counts for a barrier with a memory fence, such as `barrier.wait.dev` (or `barrier.arrive` with a scope). The SGs arrive at once, and the barrier then also waits until the global memory operations its SGs issued before arriving have completed, as a `fence` would. The profile reports that wait as the *fence drain*. Local memory never needs a fence.

`barrier.arrive id` arrives without waiting: it is the producer side of a producer/consumer pair on a named barrier (ids 0 to 15). WG collectives (`wgreduce`, `wgscan`, `wgbcast`) and `grid.sync`, described below, count in the SG wait and pay the release latency too.

To find out *which* barrier costs the most and which SGs do the waiting, add `--profile`. After the instruction table it prints a barrier section:

```output
barriers: 144 executed (1152 barrier.wait and 0 barrier.arrive arrivals); arrival skew mean 81.7 max 876 cycles; release latency 0 cycles; 0 fenced, fence drain 0 cycles; SG wait 55557 cycles; barrier slots 972
SG wait by SG index in the WG: 3238 8936 7092 9114 6934 8183 4926 7134
  pc  line barrier                                SG-insts     slots     SG wait
  18    44 barrier.wait                                128        64       11620
  40    69 barrier.wait                               1024       908       43937
```

The barrier inside the loop (line 69) takes most of the wait. The *SG wait by SG index* row is the load-imbalance view: an SG that waits much longer than its neighbours finishes its share of the work early. In Python the same numbers are in `stats.barrier`, and `stats.barrier_table()` prints the table. [Lab 12](teaching.html#lab-12-barriers-and-load-imbalance-in-a-work-group) measures barrier cost and load imbalance step by step with `barrier_imbalance.simt`. The complete model, including the ITS and MIMD execution models, is in [Barrier timing](https://github.com/leondavi/simpipe/blob/master/examples/gpu/README.md#barrier-timing).

To *watch* a barrier gather its SGs, step the launch in the GUI and open the **Cores** tab. Every WG of the selected CU has a ring that fills as its SGs arrive (arrived over expected), and the SG table marks the SGs waiting there. From Python, a stepped launch (`dev.begin(...)`) gives the same data: `run.cores()` lists each WG's `barriers` with `arrived`, `expected` and `waiting`, and `run.barrier_waits()` lists every waiting SG with its barrier, the cycle it arrived and, once the barrier has completed, the cycle it resumes.

<figure class="shot"><a href="../assets/screenshots/gpu-cores-barrier.png"><img src="../assets/screenshots/gpu-cores-barrier.png" width="1600" height="900" loading="lazy" alt="Cores tab during reduce_shared on edu-small: WG 4 has 7 of its 8 SGs waiting at barrier 0 while SG 8 still stores its partial sum with a few lanes active"></a><figcaption>reduce_shared paused at cycle 1,300: in WG 4, seven SGs wait at barrier 0 while SG 8, diverged by the tree step, still stores its partial sum.</figcaption></figure>

### Collectives over the whole WG

A tree like the one in `reduce_shared` is common enough that simpipe has it as one instruction. `wgreduce.add.u32 d, a` sums `a` over every work-item of the WG and gives the sum to all of them. `wgscan` computes prefix sums (or minima, maxima) in work-item order, and `wgbcast` hands every work-item the value of one of them.

Think of them as a barrier that carries data. Each SG waits until every live SG of its WG has arrived; then the results are computed as SG reductions followed by a reduction over the SG partials, with the latency of that composition (two local-memory accesses and two SG-level steps). The WG size does not have to be a multiple of the SG size, and floating-point results are the same on every run. OpenCL's `work_group_reduce_add`, `work_group_scan_inclusive_max`, `work_group_broadcast` and the other [work-group functions](opencl.html#work-group-functions) compile to these instructions. The `wg_collectives` statistic counts them.

### Fences and memory scopes

A fence (`fence`) makes an SG wait until its earlier memory operations are done. How much more it has to do depends on *who* needs to see those operations, so fences, barriers and atomics take a **scope**:

| Scope | Who must see the effect |
|---|---|
| `.sg` | The SG itself |
| `.wg` | The WG (its SGs share one CU and its L1) |
| `.dev` | Every CU of the device |
| `.sys` | The device and the host |

and an **ordering**: `.relaxed`, `.acquire`, `.release`, `.acq_rel` or `.sc`. A plain `fence` is `.sc` at device scope.

Under the default `coherent` memory model every store is visible at once, so the scopes only change what the SG waits for. Under `memory_model = "relaxed"` each CU's L1 can hold stale copies, and the scope starts to matter: an acquire at device scope also invalidates the CU's L1, while a WG-scope fence needs nothing more than the wait, because the SGs of a WG share one L1. `barrier.wait.dev` is a barrier and a device-scope fence in one; it is what OpenCL's `work_group_barrier(CLK_GLOBAL_MEM_FENCE, memory_scope_device)` becomes.

`examples/gpu/message_passing.simt` shows why a consumer needs its fence. A producer WG writes 42 and then sets a flag; a consumer WG on another CU, which read the message once before, waits for the flag and reads the message again. The last scalar turns the consumer's fence on or off:

```shell
simpipe gpu examples/gpu/message_passing.simt --grid 2 --block 32 -s memory_model=relaxed \
    --buffer u32:1:zero --buffer u32:1:zero --buffer u32:2:zero --scalar 0
```

Without the fence, the consumer reads `0` from its stale L1 line, even though the flag said the message was there. With `--scalar 1` it reads `42`. Under the coherent model it reads `42` either way. The [GPU reference](https://github.com/leondavi/simpipe/blob/master/examples/gpu/README.md#synchronization) has the full table of what each fence, ordering and barrier does.

### Synchronizing the whole grid

A WG can only wait for its own SGs. Without help, waiting for every WG of the grid means ending the kernel and launching another one. With a **cooperative** launch (`--cooperative`, or `cooperative=True` in Python) every WG is resident at once, and the kernel may use `grid.sync`, a barrier for the whole grid. `examples/gpu/grid_reduce.simt` sums an array in one launch: each WG reduces its part with `wgreduce`, `grid.sync` waits until every partial is stored, and WG 0 adds the partials up:

```shell
simpipe gpu examples/gpu/grid_reduce.simt --cooperative --grid 8 --block 128 \
    --buffer u32:5000:ones --buffer u32:8:zero --buffer u32:1:zero --scalar 5000 --scalar 0
```

```output
kernel grid_reduce  grid [8, 1, 1] WG [128, 1, 1]
cycles 2935  SG-insts 1990  IPC 0.678  SIMD eff 98.1%
occupancy achieved 24.4% / theoretical 100.0% (limited by SGs, 8 WGs/CU)
global ld/st 158/9  transactions 626/9  coalescing 98.8%  local bank conflicts 0
L1 hit 0.0%  L2 hit 1.3%  DRAM reads 625 writes 2
L2 write-back at end: 2 lines in 98 cycles (not in the cycle count)
issue slots: issued 8.5% scoreboard 9.2% memory 47.6% pipeline 2.2% mem_throttle 0.0% barrier 15.2% idle 7.4% drained 10.0%

buffer 0 (u32[5000]): [1, 1, 1, 1, 1, 1, 1, 1, ...]
buffer 1 (u32[8]): [640, 640, 640, 640, 640, 640, 640, 520]
buffer 2 (u32[1]): [5000]
```

The eight partials add up to 5,000. The 15.2% *barrier* slots are the SGs waiting at the collectives and at the grid barrier.

The grid barrier is timed as an arrival counter at the L2. Each WG's arrival is an atomic there, and the WGs continue one round trip after the last arrival was counted. It is also a device-scope release and acquire: an SG waits for its own memory operations before it arrives, and under the relaxed memory model every CU's L1 is invalidated when the grid continues, so every WG sees the others' stores. A grid that doesn't fit on the device at once is rejected before it starts, with an error that says how many WGs fit:

```output
simpipe: config error: a cooperative launch needs every WG resident at once, but the grid has 64 WGs and at most 32 fit (8 per CU on 4 CUs, limited by SGs); use fewer WGs (or smaller ones) and loop over the work
```

Launching a kernel that uses `grid.sync` without `--cooperative` is an error too.

### When a barrier never completes

A barrier that some SGs never reach would hang a real GPU. simpipe stops the kernel instead, with an error that names the WG, the barrier and its line, how many SGs it waits for, which ones arrived and where the others are. Save this kernel as `split_barrier.simt`: SG 0 waits at barrier 1 while the other three SGs wait at barrier 0.

```simt
.kernel split_barrier
    mov r1, %lid.x
    cmp.lt.u32 p0, r1, 32
    @p0 bra FIRST
    barrier.wait 0              // SGs 1-3 wait here
    exit
FIRST:
    barrier.wait 1              // SG 0 waits here
```

```shell
simpipe gpu split_barrier.simt --block 128
```

```output
simpipe: kernel `split_barrier` deadlocked at cycle 222: SGs wait at synchronization points that can never complete
  WG (0,0,0) on CU 0: barrier 1 (line 8) waits for 4 SGs, 1 arrived (waiting: SGs 0); barrier 0 (line 5) waits for 4 SGs, 3 arrived (waiting: SGs 1-3)
```

Other mistakes are caught when they happen: mismatched thread counts on one barrier, an SG arriving twice in one barrier phase, and a guard on a barrier (`@p0 barrier.wait`, rejected by the assembler: branch around the barrier instead).

<!-- tab: Divergence and atomics -->

## Divergence and automatic reconvergence

When the lanes of an SG disagree on a branch, the SG **diverges**: it runs one path with the other lanes masked off, then the other path, and continues with all lanes once the paths meet again. That meeting point is the **reconvergence point**.

You do not have to mark it. The simpipe assembler builds the control-flow graph of the kernel and computes the **immediate post-dominator** of every branch, the first instruction that every path from the branch must pass through, the same analysis production GPU compilers perform. Lanes that leave through a guarded `exit` (or a branch to the kernel's final `exit`, which is how an OpenCL early `return` compiles) leave the SG, so those paths do not move the point where the other lanes reconverge. `--listing` shows the result:

```shell
simpipe gpu examples/gpu/divergence_demo.simt --grid 2 --block 64 --buffer u32:128:zero --listing
```

```output
.kernel divergence_demo
// regs/thread: 8  local mem: 0 B  params: 1
     0  ld.arg r0, [0]
     1  mov r1, %lid.x
     2  mov r2, %wgid.x
     3  mov r3, %wgsize.x
     4  mad.u32 r4, r2, r3, r1
     5  and r5, r1, 1
     6  cmp.eq.u32 p0, r5, 0
     7  mov r6, 0
     8  @p0 bra EVEN                                // reconverge at JOIN (pc 26)
     9  add r6, r6, 3
    10  add r6, r6, 3
    11  add r6, r6, 3
    12  add r6, r6, 3
    13  add r6, r6, 3
    14  add r6, r6, 3
    15  add r6, r6, 3
    16  add r6, r6, 3
    17  bra JOIN
EVEN:
    18  add r6, r6, 5
    19  add r6, r6, 5
    20  add r6, r6, 5
    21  add r6, r6, 5
    22  add r6, r6, 5
    23  add r6, r6, 5
    24  add r6, r6, 5
    25  add r6, r6, 5
JOIN:
    26  shl r7, r4, 2
    27  add r7, r7, r0
    28  st.global.u32 [r7], r6
    29  exit

kernel divergence_demo  grid [2, 1, 1] WG [64, 1, 1]
cycles 423  SG-insts 120  IPC 0.284  SIMD eff 71.7%
occupancy achieved 6.2% / theoretical 50.0% (limited by WGs, 8 WGs/CU)
global ld/st 0/4  transactions 0/16  coalescing 100.0%  local bank conflicts 0
L1 hit 0.0%  L2 hit 0.0%  DRAM reads 0 writes 16
L2 write-back at end: 16 lines in 126 cycles (not in the cycle count)
issue slots: issued 3.5% scoreboard 7.0% memory 14.1% pipeline 1.7% mem_throttle 0.0% barrier 0.0% idle 47.5% drained 26.2%

buffer 0 (u32[128]): [40, 24, 40, 24, 40, 24, 40, 24, ...]
```

<figure class="diagram">
<svg viewBox="0 0 760 236" role="img" aria-labelledby="dv-t dv-d">
<title id="dv-t">Divergence and reconvergence of one sub-group</title>
<desc id="dv-d">A sub-group of eight lanes reaches a branch where even and odd lanes disagree. The SIMT stack runs the odd path with even lanes masked off, then the even path with odd lanes masked off, then reconverges at JOIN, the immediate post-dominator, with all lanes active again.</desc>
<text x="0" y="30" class="a-m">all lanes</text>
<g transform="translate(110,16)">
<rect x="0" y="0" width="22" height="22" rx="4" class="d-lane-on"/><rect x="26" y="0" width="22" height="22" rx="4" class="d-lane-on"/><rect x="52" y="0" width="22" height="22" rx="4" class="d-lane-on"/><rect x="78" y="0" width="22" height="22" rx="4" class="d-lane-on"/><rect x="104" y="0" width="22" height="22" rx="4" class="d-lane-on"/><rect x="130" y="0" width="22" height="22" rx="4" class="d-lane-on"/><rect x="156" y="0" width="22" height="22" rx="4" class="d-lane-on"/><rect x="182" y="0" width="22" height="22" rx="4" class="d-lane-on"/>
</g>
<text x="330" y="32" class="a-t" style="font-family:var(--font-mono)">@p0 bra EVEN</text>
<text x="0" y="88" class="a-m">odd path</text>
<g transform="translate(110,74)">
<rect x="0" y="0" width="22" height="22" rx="4" class="d-lane-off"/><rect x="26" y="0" width="22" height="22" rx="4" class="d-lane-on"/><rect x="52" y="0" width="22" height="22" rx="4" class="d-lane-off"/><rect x="78" y="0" width="22" height="22" rx="4" class="d-lane-on"/><rect x="104" y="0" width="22" height="22" rx="4" class="d-lane-off"/><rect x="130" y="0" width="22" height="22" rx="4" class="d-lane-on"/><rect x="156" y="0" width="22" height="22" rx="4" class="d-lane-off"/><rect x="182" y="0" width="22" height="22" rx="4" class="d-lane-on"/>
</g>
<text x="330" y="90" class="a-t" style="font-family:var(--font-mono)">add r6, r6, 3  (x8)</text>
<text x="0" y="146" class="a-m">even path</text>
<g transform="translate(110,132)">
<rect x="0" y="0" width="22" height="22" rx="4" class="d-lane-on"/><rect x="26" y="0" width="22" height="22" rx="4" class="d-lane-off"/><rect x="52" y="0" width="22" height="22" rx="4" class="d-lane-on"/><rect x="78" y="0" width="22" height="22" rx="4" class="d-lane-off"/><rect x="104" y="0" width="22" height="22" rx="4" class="d-lane-on"/><rect x="130" y="0" width="22" height="22" rx="4" class="d-lane-off"/><rect x="156" y="0" width="22" height="22" rx="4" class="d-lane-on"/><rect x="182" y="0" width="22" height="22" rx="4" class="d-lane-off"/>
</g>
<text x="330" y="148" class="a-t" style="font-family:var(--font-mono)">EVEN: add r6, r6, 5  (x8)</text>
<text x="0" y="204" class="a-m">reconverged</text>
<g transform="translate(110,190)">
<rect x="0" y="0" width="22" height="22" rx="4" class="d-lane-on"/><rect x="26" y="0" width="22" height="22" rx="4" class="d-lane-on"/><rect x="52" y="0" width="22" height="22" rx="4" class="d-lane-on"/><rect x="78" y="0" width="22" height="22" rx="4" class="d-lane-on"/><rect x="104" y="0" width="22" height="22" rx="4" class="d-lane-on"/><rect x="130" y="0" width="22" height="22" rx="4" class="d-lane-on"/><rect x="156" y="0" width="22" height="22" rx="4" class="d-lane-on"/><rect x="182" y="0" width="22" height="22" rx="4" class="d-lane-on"/>
</g>
<text x="330" y="206" class="a-t" style="font-family:var(--font-mono)">JOIN: shl r7, r4, 2</text>
<text x="560" y="206" class="a-acc">immediate post-dominator</text>
<path d="M545 90V148" stroke="var(--rose)" stroke-width="1.4" fill="none"/><text x="555" y="122" class="a-m" style="fill:var(--rose)">serialized: half the lanes idle</text>
</svg>
<figcaption>Eight lanes shown for clarity; a full SG has 32. Teal lanes are active, grey lanes are masked off.</figcaption>
</figure>

Both paths run one after the other with half the lanes idle, so SIMD efficiency drops to 71.7%. You can watch it happen: step the launch in the GUI and select an SG in the **Cores** tab. Its lane strip shows the active half, and its details list the reconvergence stack: the path running, the path waiting, and the entry that resumes all lanes at `JOIN`. Under ITS the same panel lists the lane groups by PC and the convergence barrier at `JOIN`, with the lanes already waiting there.

A branch is free when all lanes of an SG agree; it costs only when they do not. When the two paths are short, predication avoids the branch altogether. [`parity_select.simt`](kernels/parity_select.simt) computes the same result with one `sel`:

```simt title="parity_select.simt"
    and r5, r1, 1
    cmp.eq.u32 p0, r5, 0           // even lane?
    sel.u32 r6, 40, 24, p0         // no branch: every lane stays active
```

| Kernel | SG instructions | SIMD efficiency | Cycles |
|---|---|---|---|
| `divergence_demo` (branch) | 120 | 71.7% | 423 |
| `parity_select` (predicated) | 48 | 100.0% | 361 |

:::note SIMT, ITS and MIMD
By default the simulated GPU uses a classic SIMT reconvergence stack. Set `exec_model = "its"` for the independent thread scheduling (ITS) of recent GPUs, with per-thread PCs and convergence barriers, or `exec_model = "mimd"` to run every thread on its own scalar core context. For well-structured kernels the results are the same, but the timing and statistics differ. Code that relies on lanes of one SG making progress independently, such as spin locks between lanes, only completes under ITS and MIMD.

Under ITS, lanes waiting to reconverge are released when the running lanes spin: they take `its.yield_backedges` back edges (default 2) of a loop whose exit depends on a value it reads from memory, without a change in what can end the loop (its branch predicates, the registers those are computed from, the values its loads and atomics return). A counter the exit does not test, such as a count of attempts, does not hide a spin. If what can end such a loop keeps changing (a poll whose exit also tests a timeout counter, a walk down a list), the waiting lanes are released after `its.drift_backedges` back edges (default 64) without any lane arriving.

A loop whose exit does not depend on memory, such as a loop over a counter whose body loads data, has its trip count set when it starts: it never releases waiting lanes, so however far apart its lanes leave, they reconverge at its exit exactly as under SIMT. A loop whose exit depends on memory reconverges the same way unless its running lanes take `its.drift_backedges` back edges after the last lane left. Compare them with `simpipe gpu ... --model all`; see *Execution models* in `examples/gpu/README.md`.
:::

## Sub-group shuffles and votes

Lanes of an SG can exchange registers directly, without local memory or barriers:

| Instruction | Meaning |
|---|---|
| `sgshuffle.idx.b32 d, a, b` | `d` = `a` from lane `b` modulo the SG size |
| `sgshuffle.up.b32 d, a, b` | from lane `lane - b` |
| `sgshuffle.down.b32 d, a, b` | from lane `lane + b` |
| `sgshuffle.xor.b32 d, a, b` | from lane `lane ^ b` (butterfly) |
| `sgvote.any pD, p` / `sgvote.all` | SG-wide OR / AND of a predicate |
| `sgvote.ballot.b32 d, p` | Bit mask of the lanes where `p` is true |

For `up`, `down` and `xor`, a source lane outside the SG gives the caller its own value; so does an inactive source lane, for every mode. `examples/gpu/sg_shuffle_reduce.simt` reduces an SG's values entirely in registers in log2(32) = 5 steps. Because a missing source lane returns the caller's own value, each lane adds the shuffled value only when its source lane exists, and the first offset covers the SG's lanes, so the sum is right for any SG size and for the partial SG at the end of a WG:

```simt
    mov r11, %lane
    sub r13, r5, r11            // first thread of this SG in the WG
    sub r13, r4, r13            // threads of the WG from there on
    mov r12, %sgsize
    min.u32 r13, r13, r12       // lanes of this SG
    sub r9, r13, 1
    clz.b32 r9, r9
    shr r9, 0x80000000, r9      // offset = smallest power of two >= lanes / 2
    cmp.eq.u32 p1, r9, 0
    @p1 bra REDUCED             // a single lane has nothing to add
SHUFFLE:
    sgshuffle.down.b32 r10, r7, r9 // value from lane + offset
    add r14, r11, r9
    cmp.lt.u32 p4, r14, r13     // the source lane exists
    @p4 add r7, r7, r10
    shr r9, r9, 1
    cmp.ne.u32 p1, r9, 0
    @p1 bra SHUFFLE
REDUCED:
    cmp.ne.u32 p2, r11, 0
    @p2 exit
    atom.global.add.u32 r12, [r1], r7
    exit
```

On the same 4096 values it needs 7,808 SG instructions and 2,236 cycles, against 11,440 instructions and 2,557 cycles for the local-memory tree, and it uses no barriers at all.

## Atomics

`atom.global.OP.T d, [addr], b` performs a read-modify-write at the L2 and returns the old value; `OP` is `add`, `min`, `max`, `exch`, `cas`, `and`, `or` or `xor` (`cas` takes a third operand). `atom.local` does the same on local memory. Atomics to the same 32-byte sector, from any SG or CU, are serialized, so contention matters (set `atomic_unit = "address"` to serialize only atomics to the same address). `examples/gpu/histogram_atomic.simt` counts values into bins:

```shell
simpipe gpu examples/gpu/histogram_atomic.simt --grid 16 --block 256 \
    --buffer u32:4096:iota --buffer u32:256:zero --scalar 4096 --scalar 16
```

| Bins | Cycles | What happens |
|---|---|---|
| 1 | 17,294 | All 32 lanes of every SG hit the same word: 32 serialized passes per atomic |
| 16 | 1,938 | Two lanes per bin in each SG (two passes), and every SG shares the same two sectors |
| 256 | 1,229 | Neighbouring lanes hit different bins: one pass, little contention |

A common optimization is a per-WG histogram in local memory (`atom.local.add`), merged into global memory once per WG.

<!-- tab: Performance -->

## Occupancy and its limiter

**Occupancy** is how many SGs are resident on a CU compared with the maximum. More resident SGs give the scheduler more independent instructions to pick from while other SGs wait for memory. The number of WGs that fit on a CU is the minimum of four limits:

| Limit | Parameter | Kernel property |
|---|---|---|
| SG slots | `max_warps_per_sm` (SGs per CU) | SGs per WG = WG size / SG size |
| WG slots | `max_blocks_per_sm` (WGs per CU) | One per WG |
| Registers | `regs_per_sm`, `reg_alloc_granularity` | Registers per thread (highest register used + 1, or `.reg N`) |
| Local memory | `shared_mem_per_sm` (local memory per CU) | `.local` bytes per WG |

The resource that runs out first is the **limiter**, reported in every summary as `SGs` (`thread contexts` under MIMD, where every thread has a context of its own), `WGs`, `registers` or `local memory`. On `edu-small`, `reduce_shared` (16 registers, 1 KiB local memory, 256 threads) fits 4 WGs per CU, limited by SG slots. Shrink the register file and registers become the limiter:

```shell
simpipe gpu examples/gpu/reduce_shared.simt --grid 16 --block 256 \
    --buffer u32:4096:ones --buffer u32:1:zero --scalar 4096 -s regs_per_sm=8192
```

```output
cycles 3039  SG-insts 11440  IPC 3.764  SIMD eff 96.2%
occupancy achieved 41.4% / theoretical 50.0% (limited by registers, 2 WGs/CU)
```

Half the occupancy costs 19% more cycles here. Small WGs hit another limit. With 64-thread WGs, `divergence_demo` reports *limited by WGs, 8 WGs/CU*: 8 WGs of 2 SGs fill only half of the 32 SG slots. In Python, `dev.occupancy(kernel, block)` answers the question without launching.

:::tip Occupancy is a means, not a goal
Higher occupancy helps when SGs stall on latency. A kernel with plenty of independent work per thread can run at full speed with modest occupancy, and using more registers or local memory per thread can be worth a lower occupancy.
:::

## Coalescing

An SG's global access is split into 32-byte **sectors**. When consecutive lanes access consecutive 4-byte words, a 32-lane SG touches exactly 4 sectors: the access is **coalesced**. When lanes are far apart, every lane needs its own sector and most of each transfer is wasted. [`strided_copy.simt`](kernels/strided_copy.simt) reads `in[i * stride]`:

```shell
simpipe gpu docs/guide/kernels/strided_copy.simt --grid 16 --block 256 \
    --buffer u32:131072:iota --buffer u32:4096:zero --scalar 4096 --scalar 32
```

| Stride (words) | Load transactions | Coalescing (loads and stores) | Cycles |
|---|---|---|---|
| 1 | 512 | 100.0% | 1,234 |
| 2 | 1,024 | 66.7% | 1,432 |
| 32 | 4,096 | 22.2% | 3,338 |

The loads alone go from 4 to 32 sectors per SG at stride 32 (12.5% efficiency); the stores stay coalesced. The fix is almost always in the data layout: store arrays of structures as structures of arrays, or stage a tile through local memory and read it transposed there.

## Local-memory bank conflicts

Local memory has 32 banks (`shared_banks`), each 4 bytes wide. Word `w` lives in bank `w mod 32`. Lanes that access *different* words in the *same* bank are serialized; lanes that read the *same* word get a free broadcast. [`bank_stride.simt`](kernels/bank_stride.simt) has each lane read word `lane * stride`:

```shell
simpipe gpu docs/guide/kernels/bank_stride.simt --grid 1 --block 1024 --buffer u32:1024:zero --scalar 2
```

| Stride | Extra cycles from conflicts (32 SGs) | Per SG |
|---|---|---|
| 1 | 0 | none: 32 lanes, 32 banks |
| 2 | 32 | 2-way conflict: 1 extra cycle |
| 32 | 992 | 32-way conflict: 31 extra cycles |

Padding a local-memory array by one word per row (for example a 16 x 17 tile instead of 16 x 16) is the standard fix for column accesses.

<!-- tab: Matrix and custom units -->

## 16-bit floats and the matrix unit

Machine-learning kernels rarely need 32-bit precision, and modern GPUs trade it for throughput in two ways: packed 16-bit arithmetic and dedicated matrix units. simpipe has both, so you can see what they buy.

**Packed 16-bit floats.** A register holds two 16-bit values, `.f16x2` (IEEE binary16) or `.bf16x2` (bfloat16), and `add`, `mul`, `fma`, `min`, `max` and friends work on both halves at once. Every operation is correctly rounded, `cvt` converts to and from `f32`, and loads and stores accept `.f16` and `.bf16` for 2-byte elements. For 8-bit data, `dot4` adds the products of four byte pairs to a 32-bit accumulator in one instruction.

**The matrix unit.** `tmac` (tile multiply-accumulate) computes `D = A x B + C` on whole tiles, issued by one SG as a single instruction:

```simt
    tmac.m16n16k16.f32.f16 {r16..r23}, {r24..r27}, {r28..r31}, {r16..r23}
```

That multiplies a 16 x 16 tile of `f16` values by another and accumulates into 16 x 16 `f32` values. The tiles live in the registers of the SG's lanes as *fragments*: the tile's row-major memory image, cut into one piece per lane, so a single vector load per lane fetches a fragment straight from a row-major matrix. Shapes are `m8n8k8` and `m16n16k16`, with `f16` or `bf16` inputs and `f32` accumulation, or 8-bit inputs with 32-bit integer accumulation. Accumulation order is defined exactly, so results are bit-exact and reproducible.

`examples/gpu/matmul_matrix_unit.simt` multiplies two 64 x 64 `f16` matrices, one 16 x 16 output tile per SG. The value 1.0 in `f16` is `0x3C00`, so the 32-bit word `0x3C003C00` (1006648320) holds two ones:

```shell
simpipe gpu examples/gpu/matmul_matrix_unit.simt --grid 4,4 --block 32 \
    --buffer u32:2048:1006648320 --buffer u32:2048:1006648320 --buffer f32:4096:zero --scalar 64
```

```output
kernel matmul_matrix_unit  grid [4, 4, 1] WG [32, 1, 1]
cycles 2031  SG-insts 1088  IPC 0.536  SIMD eff 100.0%
occupancy achieved 12.4% / theoretical 25.0% (limited by WGs, 8 WGs/CU)
global ld/st 128/32  transactions 2048/1024  coalescing 83.3%  local bank conflicts 0
L1 hit 0.0%  L2 hit 22.2%  DRAM reads 512 writes 512
L2 write-back at end: 512 lines in 372 cycles (not in the cycle count)
issue slots: issued 6.7% scoreboard 4.3% memory 68.3% pipeline 9.6% mem_throttle 0.0% barrier 0.0% idle 9.9% drained 1.3%

buffer 0 (u32[2048]): [1006648320, 1006648320, 1006648320, 1006648320, 1006648320, 1006648320, 1006648320, 1006648320, ...]
buffer 1 (u32[2048]): [1006648320, 1006648320, 1006648320, 1006648320, 1006648320, 1006648320, 1006648320, 1006648320, ...]
buffer 2 (f32[4096]): [64, 64, 64, 64, 64, 64, 64, 64, ...]
```

Every element of `C` is 64, the dot product of 64 ones. The same multiplication takes 20,608 cycles with `matmul_tiled` in `f32`: the matrix unit is about 10 times faster, with 1,088 SG instructions instead of 94,464. A tile keeps a matrix unit busy for `ceil(M*N*K / matrix.macs_per_cycle)` cycles (`matrix.int8_macs_per_cycle` for 8-bit inputs), and `D` is ready `matrix.latency` cycles later; `matrix.units` sets how many units each CU has. Every lane of the SG must be active, and `tmac` is not available under `exec_model = "mimd"`. The [GPU reference](https://github.com/leondavi/simpipe/blob/master/examples/gpu/README.md#the-matrix-unit) has the fragment layout for every shape and SG size.

## Custom units: `xop` {#custom-units}

Want to try a unit the GPU doesn't have, a different matrix shape, a fused SG-wide reduction, a small accelerator? A **custom unit** is an SG-wide execution unit you add to every CU in the configuration and call from a kernel with `xop`:

```simt
    xop.pymma {r16..r23}, {r24..r27}, {r28..r31}, {r16..r23}    // D, A, B, C
    xop.dot.1 r40, r41, r42                                      // function 1 of unit "dot"
```

`xop.<name>[.<func>] D, A[, B[, C]]` names the unit, an optional function number (0 to 255, default 0), a destination and up to three sources, each a register vector or a single register. The unit reads the source registers of every lane of the SG and writes the destination registers, so operands use the same fragment layout as `tmac`: the operand's registers in lane-major order.

The configuration's `custom_units` list declares the units, with `units` per CU (shared among the SG schedulers like the matrix units), `latency` and `interval`. A unit is busy `interval` cycles per instruction, and its destination is ready `max(latency, interval)` cycles after issue. Two units are built in: `builtin:tile_mma`, which has exactly the semantics of `tmac` and is handy as a reference, and `builtin:sg_dot`, a dot product across the lanes broadcast to every lane. Give `tile_mma` a `macs_per_cycle` and it also takes `tmac`'s cycles: busy `ceil(M*N*K / macs_per_cycle)` cycles, with `D` ready `latency` cycles after that, so a unit with the matrix unit's count, rate and latency times exactly like it. edu-small's matrix unit has `units = 2`, `macs_per_cycle = 128` and `latency = 8`, so this unit takes `tmac`'s cycles there (16 dependent operations per SG take 851 cycles with one SG and 1,243 with four, as with `tmac`):

```toml title="tile-mma-gpu.toml"
preset = "edu-small"

[[custom_units]]
name = "mma"
impl = "builtin:tile_mma"
params = { m = 16, n = 16, k = 16, input = "f16", macs_per_cycle = 128 }
units = 2
latency = 8
```

A unit may also be a class written in Python with NumPy: see [Python hardware components](python-components.html#gpu-components). Names are checked when a kernel launches ("kernel `k` line 12: xop.pymma: no custom unit named `pymma` (configured: mma)"), and a partial SG is an error, as for `tmac`. `xop` is not available under `exec_model = "mimd"`. Launch statistics list each unit with its instructions and busy cycles (`custom_units`), and the Architecture tab draws the units in every CU next to the matrix units.

<!-- tab: Profiling and L2 -->

## Profiling with the GPU dashboard

Every launch reports where the issue slots went, and the dominant stall tells you what to try first:

| Dominant stall | Meaning | Try |
|---|---|---|
| **memory** | SGs wait for global memory | Better coalescing, local-memory reuse, more occupancy to hide latency |
| **scoreboard** | SGs wait for results of their own earlier instructions | More independent instructions per thread (unrolling, several elements per thread), more SGs |
| **pipeline** | A functional unit is saturated | Fewer SFU operations (`div`, `sqrt`, `sin`), cheaper instruction choices |
| **mem_throttle** | Memory back-pressure: the CU's load/store unit is held by an earlier request waiting for a free L1 MSHR or cache port | Fewer, wider or better coalesced accesses, more reuse in local memory; or more `l1.mshrs` in the configuration |
| **barrier** | Every SG a scheduler could issue from waits at a barrier, a WG collective or `grid.sync` | Balance work between SGs (see the arrival skew and the SG wait by SG index), fewer barriers, SG shuffles instead of local memory |
| **idle**, **drained** | Schedulers have no SGs (idle includes the 200-cycle launch overhead) | A larger grid, smaller WGs for better load balance; fewer, larger launches |

The GUI's GPU Dashboard shows the same breakdown as a bar, together with occupancy, SIMD efficiency, coalescing, cache hit rates, a per-CU timeline (set `timeline_interval`; a launch keeps at most 65,536 samples, merging adjacent ones in pairs past that), IPC per CU and a "Work-group barriers" card. To compare SG schedulers, rerun with `-s scheduler=lrr`, `gto` or `two_level`.

### Which instruction? The per-instruction profile

The breakdown says *why* slots are lost; the per-instruction profile says *where*. Every instruction of the kernel gets its executions, active lanes, global sectors, local-memory bank conflicts, and the stalled slots charged to it. When a scheduler cannot issue, the slots are charged to the instruction its first waiting SG is stuck at, so the stall columns of all instructions add up exactly to the breakdown. Print it with `--profile` (the 20 most expensive instructions; `--profile 0` lists them all, `--profile 4` the top four):

```shell
simpipe gpu examples/gpu/matmul_matrix_unit.simt --grid 4,4 --block 32 \
    --buffer u32:2048:1006648320 --buffer u32:2048:1006648320 --buffer f32:4096:zero --scalar 64 --profile 4
```

```output
operations: fp32 0  fp16 0  bf16 0  int8 0  matrix fp16 524288  matrix int8 0  (sfu 0)
bytes: local 0  L1 65536  L2 73728  DRAM 32768
roofline: matrix_fp16 305.5 GOP/s of 2867.2 peak (218.18 op/cycle of 2048); DRAM 19.1 GB/s of 89.6; intensity 16.000 op/B (ridge 32.00): memory bound, 21.3% of attainable
  pc  line instruction                            slots% SG-insts  lanes   scorebd    memory  pipeline  throttle   barrier sectors  bankc
  32    52 tmac.m16n16k16.f32.f16 {r16..r23}, {r~  69.1%       64   32.0         0      9912         0         0         0       0      0
  43    64 exit                                     8.3%       16   32.0         0      1184         0         0         0       0      0
  31    51 ld.global.v4.b32 {r28, r29, r30, r31}~   6.3%       64   32.0         0         0       840         0         0    1024      0
  37    57 @p0 bra STEP                             1.8%       64   24.0       192         0         0         0         0       0      0
(40 more instructions)
```

The report (shown here after the usual summary) starts with the operations by precision, the bytes moved at each memory level and a **roofline** summary: achieved operations per second and DRAM bandwidth against the configured peaks (`clock_ghz` turns cycles into seconds), the arithmetic intensity (operations per DRAM byte) and whether the kernel sits left of the ridge point (memory bound) or right of it (compute bound). Read together, they tell a clear story here. The `tmac` line takes 69% of the slots, all of them *memory*: it waits for the fragments its vector loads are still fetching. And at 16 operations per DRAM byte the kernel sits left of the ridge (32), memory bound at 21% of what the DRAM would allow. Larger matrices reuse each loaded tile more often: at 128 x 128 (`--grid 8,8`) the intensity doubles to 32 and the kernel reaches the ridge. A kernel with barriers also gets the barrier section shown in [Barrier timing](#barrier-timing).

The GPU Dashboard draws the roofline and lists the instructions in a table. Python gets the same data in `stats.pc_profile`, `stats.flops` and `stats.roofline`.

DRAM traffic includes the write-back of the L2's dirty lines when the launch ends (`l2_flush_lines`, `l2_flush_cycles`), so a kernel's output is counted even if it would still sit in the L2. Kernels that overlap on [streams](#streams-timed-copies-and-launch-plans) share the L2: the last one to end writes back the lines of all of them.

### Watching the CUs: the Cores tab

The statistics summarize a whole launch. When you want to see *how* it got there, step the launch in the GUI (Launch, Pause, Step) and open the **Cores** tab. It shows every CU of the GPU at the current cycle: its occupancy, its SG slots by state (ready, issued, stalled, at a barrier, done) and how busy its ALU, SFU, LD/ST and matrix pipelines are. Select a CU to see its WGs, each with a ring for the barrier or collective it is gathering at, its schedulers and what their issue slots did, and a table of its SGs. For each SG, the table shows its PC and next instruction, its active lanes, what it waits on and for how many more cycles, and the PCs it issued last. Select an SG to see its divergence (the reconvergence stack, or the ITS lane groups), and jump to its instruction in the Kernel tab. After the launch ends, the tab keeps the final state and the last live view.

<figure class="shot"><a href="../assets/screenshots/25-gpu-cores-live.png"><img src="../assets/screenshots/25-gpu-cores-live.png" width="1600" height="900" loading="lazy" alt="GPU Cores tab: a grid of 16 compute units with state bars and pipeline meters, CU 0 selected with its occupancy, local memory, registers, L1 hits and pipelines, and a table of its sub-groups with PC, instruction, active lanes, state and what each one waits on"></a><figcaption>matmul_tiled on research-medium, paused at cycle 6,000: most SGs of CU 0 wait for memory or for a result, while a few issue.</figcaption></figure>

From Python, a stepped launch gives the same view as data. `run.cores()` returns every CU with its WGs and SGs, and `run.cores(cu=0)` limits the detail to one CU on a large GPU; taking a snapshot never changes the launch:

```python
from simpipe import gpu

dev = gpu.Device("edu-small")
k = gpu.Kernel.from_file("examples/gpu/reduce_shared.simt")
x, out = dev.array([1] * 4096, "u32"), dev.zeros(1, "u32")
run = dev.begin(k, grid=16, block=256, args=[x, out, 4096])
run.step(1300)
snap = run.cores(cu=0)
for wg in snap["cus"][0]["wgs"]:
    print(wg["id"], [(b["kind"], b["arrived"], b["expected"]) for b in wg["barriers"]])
stats = run.finish()
```

```output
0 []
4 []
8 [('barrier', 1, 8)]
12 [('barrier', 6, 8)]
```

At cycle 1,300 two of CU 0's four WGs are gathering at a barrier, with 1 and 6 of their 8 SGs arrived. Each SG in `snap["cus"][0]["schedulers"]` carries its state, stall reason, PC and instruction text; `help(gpu.LaunchRun.cores)` lists every field.

## L2 slices and the crossbar

By default, the L2 is one cache shared by all CUs and reached for free. Real GPUs cut it into slices, each in front of part of the memory, with an on-chip network between the CUs and the slices. That network has limited bandwidth, and an unlucky access pattern can pile every request onto one slice. Turn both on with two settings:

```shell
simpipe gpu examples/gpu/vector_add.simt --grid 64 --block 256 \
    --buffer f32:16384:iota --buffer f32:16384:ones --buffer f32:16384:zero --scalar 16384 \
    -s l2_slices=4 -s 'xbar={"latency":8,"port_bytes":32,"interleave_bytes":256}' --show 0
```

```output
kernel vector_add  grid [64, 1, 1] WG [256, 1, 1]
cycles 3392  SG-insts 9728  IPC 2.868  SIMD eff 100.0%
occupancy achieved 87.4% / theoretical 100.0% (limited by SGs, 4 WGs/CU)
global ld/st 1024/512  transactions 4096/2048  coalescing 100.0%  local bank conflicts 0
L1 hit 0.0%  L2 hit 0.0%  DRAM reads 4096 writes 2048
L2 slices 4  accesses per slice 1536..1536  port stalls 0  crossbar contention 13265
L2 write-back at end: 2048 lines in 1140 cycles (not in the cycle count)
issue slots: issued 35.8% scoreboard 9.1% memory 27.4% pipeline 14.2% mem_throttle 5.5% barrier 0.0% idle 6.1% drained 1.8%
```

The `L2 slices` line shows the accesses spread evenly (1,536 per slice) and 13,265 cycles in which packets waited for a busy crossbar port. The kernel takes 3,392 cycles, against 3,258 with the default ideal L2.

* The L1s and the L2 (each slice) cap their outstanding misses at `l1.mshrs` and `l2.mshrs`: a miss allocates at the first cycle at which fewer entries are live and otherwise waits, however many requests of a burst are queued ahead of it (`mshr_stall_cycles`). `LaunchStats.l1` and `LaunchStats.l2` report `mshr_peak_live`, the most entries live at once (the largest over the CUs or slices), and `mshr_overruns`, always 0: misses resolved after bookings ahead of their cycle wait for a free MSHR for their whole latency ([MSHR merges](results.html#mshr-merges) explains the rule).
* `l2_slices = N` makes N address-interleaved slices. Consecutive `xbar.interleave_bytes` (256) bytes belong to one slice, the next 256 to the next slice, and so on. `l2.size_kb`, `l2.ports` and `l2.mshrs` stay totals: each slice gets a share and has its own ports and miss registers.
* `xbar` is the crossbar between the CUs and the slices. Each CU and each slice has a port per direction that moves `port_bytes` per cycle (0 = unlimited), and a packet takes `latency` cycles between ports. A load miss sends an 8-byte request and gets its 32-byte sector back; a store carries its sector and is not acknowledged over the network; an atomic sends the control word plus its lanes' operands and gets their old values back (`atom.noret`, which returns nothing, gets an 8-byte acknowledgement).

`LaunchStats.l2_slices` and `LaunchStats.xbar` hold the details. Three experiments to try:

| Experiment | What you see |
|---|---|
| Spread accesses: consecutive SGs touch consecutive 256-byte chunks | Every slice does a quarter of the work; bandwidth grows with the number of slices |
| A hot spot: a stride of `slices x 256` bytes between SGs | Every access lands in slice 0: its ports are the bottleneck and the kernel slows down by up to the number of slices |
| A narrow crossbar: `port_bytes = 16` | A CU needs two cycles per 32-byte sector; streaming kernels become crossbar-bound (`xbar.contention_cycles`) |

The presets keep one slice and an ideal crossbar, so their results do not change unless you ask for slices.

<!-- tab: Streams and plans -->

## Streams, timed copies and launch plans

A kernel that runs in 1,000 cycles is no use if its data takes ten times as long to reach the device. By default `simpipe gpu` measures the kernel alone: buffers appear in device memory for free. Add `--copy-timing` to include the host-device copies. Every buffer is uploaded over the host link, the kernel runs, and every buffer is downloaded, one after another:

```shell
simpipe gpu examples/gpu/vector_add.simt --grid 4 --block 256 --copy-timing \
    --buffer f32:1024:iota --buffer f32:1024:ones --buffer f32:1024:zero --scalar 1024
```

After the usual summary, the output lists the timeline:

```output
plan: 7 commands, 11558 cycles
  [  0] stream 0  upload   0x10000000 (4096 B)               0 .. 1760       (1760 cycles, 4096 bytes)
  [  1] stream 0  upload   0x10001100 (4096 B)            1760 .. 3520       (1760 cycles, 4096 bytes)
  [  2] stream 0  upload   0x10002200 (4096 B)            3520 .. 5280       (1760 cycles, 4096 bytes)
  [  3] stream 0  launch   vector_add                     5280 .. 6278       (998 cycles)
  [  4] stream 0  download 0x10000000 (4096 B)            6278 .. 8038       (1760 cycles, 4096 bytes)
  [  5] stream 0  download 0x10001100 (4096 B)            8038 .. 9798       (1760 cycles, 4096 bytes)
  [  6] stream 0  download 0x10002200 (4096 B)            9798 .. 11558      (1760 cycles, 4096 bytes)
host link: 3 uploads (12288 B), 3 downloads (12288 B)
total 11558 cycles: copies 10560 (91.4%), kernel 998
```

The copies take 91% of the time. A copy of `b` bytes takes `host_link.latency + ceil(b / bytes_per_cycle)` cycles, where the link moves `bytes_per_cycle = host_link.bandwidth_gbs / clock_ghz` bytes per GPU cycle. The defaults are a latency of 1400 cycles (about 1 microsecond at 1.4 GHz) and 15.96 GB/s (11.4 bytes per cycle at 1.4 GHz), so each 4 KiB buffer costs 1,760 cycles. The bandwidth is a rate in time: at a higher `clock_ghz`, the transfer takes more cycles but the same time, while the latency stays a number of GPU cycles. Copies in the same direction wait for each other; uploads and downloads overlap unless `host_link.full_duplex = false`.

The usual cure is overlap: copy the next piece of work while the GPU computes on the current one. To try it, write a **launch plan**: buffers, kernels and a list of commands on **streams**. Commands of one stream run in order, and different streams overlap. `record` marks a point of a stream and `wait` holds another stream until that point.

```toml
# overlap.toml: two independent pipelines on two streams
preset = "edu-small"

[buffers]
a = { type = "f32", count = 4096, init = "iota" }
b = { type = "f32", count = 4096, init = "ones" }
c = { type = "f32", count = 4096 }
x = { type = "f32", count = 4096, init = "rand" }
y = { type = "f32", count = 4096, init = "ones" }

[kernels]
vadd = { file = "vector_add.simt" }   # next to the plan, or a bundled example
saxpy = { file = "saxpy.simt" }

[[command]]
upload = "a"
[[command]]
upload = "b"
[[command]]
launch = "vadd"
grid = 16
block = 256
args = ["a", "b", "c", 4096]
[[command]]
download = "c"

[[command]]
stream = 1
upload = "x"
[[command]]
stream = 1
upload = "y"
[[command]]
stream = 1
launch = "saxpy"
grid = 16
block = 256
args = ["x", "y", 4096, 2.0]
[[command]]
stream = 1
download = "y"
```

```shell
simpipe gpu --plan overlap.toml
```

```output
plan: 8 commands, 11612 cycles
  [  0] stream 0  upload   0x10000000 (16384 B)              0 .. 2838       (2838 cycles, 16384 bytes)
  [  1] stream 0  upload   0x10004100 (16384 B)           2838 .. 5714       (2876 cycles, 16384 bytes)
  [  2] stream 0  launch   vector_add                     5714 .. 7336       (1622 cycles)
  [  3] stream 0  download 0x10008200 (16384 B)           7336 .. 10174      (2838 cycles, 16384 bytes)
  [  4] stream 1  upload   0x1000c300 (16384 B)              0 .. 4276       (4276 cycles, 16384 bytes)
  [  5] stream 1  upload   0x10010400 (16384 B)           4276 .. 7152       (2876 cycles, 16384 bytes)
  [  6] stream 1  launch   saxpy                          7152 .. 8739       (1587 cycles)
  [  7] stream 1  download 0x10010400 (16384 B)           8739 .. 11612      (2873 cycles, 16384 bytes)
host link: 4 uploads (65536 B), 2 downloads (32768 B)
kernel vector_add: 1622 cycles, IPC 1.499, L2 hit 0.0%
kernel saxpy: 1587 cycles, IPC 1.452, L2 hit 33.1%
c (f32[4096]): [1, 2, 3, 4, 5, 6, 7, 8, ...]
y (f32[4096]): [2.7674, 1.9382, 2.8727999, 2.1984, 1.2416, 1.7674, 2.4234, 1.5234001, ...]
```

Every command shows its stream and its start and end cycles, followed by the first values of every downloaded buffer. The two streams' uploads share the host link, so stream 1's first upload ends later than stream 0's, but `vadd` runs while stream 1 is still uploading, and `saxpy` while stream 0 downloads. `--json FILE` writes the whole result, with the statistics of every kernel. A buffer's `init` is its host data (`zero`, `iota`, `ones`, `rand` with an optional `seed`, a number, or a list; `rand` starts the generator of `simpipe gpu --buffer` anew for every buffer, from its `seed`, default `0x12345678`); device buffers start at zero until an `upload`. Launch arguments are buffer names, integers or floats. A launch the GPU can never run (a WG that does not fit on a CU, too few arguments, or a kernel that uses `grid.sync`: streams have no cooperative launch) is refused before the plan starts.

How do concurrent kernels share the GPU? A CU runs the WGs of one kernel at a time. Every cycle, the running kernels are visited oldest first, and each may start WGs on the CUs that hold no WGs of another kernel. An older kernel keeps every CU it can fill. A younger kernel starts on the CUs left free (when the older one has fewer WGs than CUs, or none left to start) and takes over CUs as they drain.

A younger kernel spreads its WGs as it would on an idle GPU: a CU takes at most `ceil(WGs / CUs)` of them, and no more than an even share of the WGs still to start over the CUs that hold none of its WGs yet, so the WGs go to each CU as it frees up instead of filling the first CUs to drain. Once one of its WGs has finished while older kernels still hold CUs, those CUs are taken to be held for good, and the shares go over the CUs left: a younger kernel that has only one free CU for a long time fills it up to the occupancy limit.

Two small kernels therefore run side by side, on different CUs, and two kernels that each fill the GPU take about as long as running them one after the other, or less. Running kernels share the L2, the crossbar and the DRAM, so each kernel's memory statistics include the others' traffic.

From Python:

```python
from simpipe import gpu

dev = gpu.Device("edu-small")
k = gpu.Kernel.from_file("examples/gpu/vector_add.simt")
a, b, c = dev.zeros(1024), dev.zeros(1024), dev.zeros(1024)
plan = gpu.Plan()
plan.upload(a, range(1024))
plan.upload(b, [1.0] * 1024, stream=1)
plan.record("b_ready", stream=1)
plan.wait("b_ready")                  # stream 0 waits for stream 1's upload
plan.launch(k, grid=4, block=256, args=[a, b, c, 1024])
plan.download(c)
res = dev.run_plan(plan)
print(res.cycles, res.downloads[0][:4])
for cmd in res.commands:
    print(cmd["stream"], cmd["kind"], cmd["start"], cmd["end"])
```

`dev.run_plan_file("overlap.toml")` runs a plan file, and the Rust API is `gpu::stream::Plan` with `Gpu::run_plan`.

<!-- tab: Reference -->

## ISA quick reference

`T` is a type suffix: `.u32`, `.s32`, `.f32`, `.b32`, and the packed 16-bit floats `.f16x2 .bf16x2`; memory accesses also accept `.u8 .s8 .u16 .s16 .f16 .bf16`. Vector operands name consecutive registers: `{r4, r5, r6, r7}` or `{r4..r7}`. Operands are registers `r0`-`r254` (the presets allow 255 registers per thread, `max_regs_per_thread`; `r255` needs a limit of 256), predicates `p0`-`p7`, special registers, or immediates (decimal, `0x` hex, `0b` binary, floats such as `1.5` for `.f32`).

| Instruction | Semantics | Unit |
|---|---|---|
| `mov.T d, a` | `d = a` (register, immediate or special register) | ALU |
| `add`, `sub`, `mul.T d, a, b` | Arithmetic; integers wrap around | ALU |
| `mul.hi.{u32,s32} d, a, b` | High 32 bits of the 64-bit product | ALU |
| `mad.T d, a, b, c`, `fma.f32 d, a, b, c` | `d = a * b + c` (`fma` rounds once) | ALU |
| `div`, `rem.T d, a, b` | Division; integer division by 0 gives all ones (`div`) or `a` (`rem`) | SFU |
| `neg`, `abs.T d, a`; `min`, `max.T d, a, b` | | ALU |
| `and`, `or`, `xor d, a, b`; `not d, a` | Bitwise | ALU |
| `shl d, a, b`; `shr.{u32,s32} d, a, b` | Shifts (logical or arithmetic) | ALU |
| `cmp.CMP.T pD, a, b` | `CMP` is `eq ne lt le gt ge` | ALU |
| `sel.T d, a, b, [!]p` | `d = p ? a : b` | ALU |
| `rcp`, `sqrt`, `rsqrt`, `sin`, `cos`, `exp2`, `log2.f32 d, a` | Transcendentals | SFU |
| `cvt[.rni/.rzi/.rmi/.rpi].DT.ST d, a` | Type conversion | ALU |
| `ld.{global,local}.T d, [addr]`; `st.{global,local}.T [addr], a` | Load and store; `[rN]`, `[rN+imm]`, `[imm]` | LDST |
| `ld/st.{global,local}.{v2,v4}.T` | Vector load and store of 2 or 4 consecutive registers | LDST |
| `ld.arg d, [i]` | Launch argument `i` | ALU |
| `atom.{global,local}.OP.T d, [addr], b [, c]` | Atomic read-modify-write; returns the old value | LDST |
| `atom.noret.{global,local}.OP.T [addr], b` | Atomic without a result: the SG does not wait for it | LDST |
| `sgvote.{any,all} pD, [!]p`; `sgvote.ballot.b32 d, [!]p` | SG votes | ALU |
| `sgshuffle.{idx,up,down,xor}.b32 d, a, b [, w]` | SG shuffles, optionally within segments of `w` lanes | ALU |
| `sgreduce.OP.T d, a`; `sgscan[.excl].OP.T d, a` | SG-wide reduction and prefix scan (`add min max`) | ALU |
| `popcount`, `clz`, `bitrev.b32 d, a`; `bfe`, `bfi`, `perm` | Bit counting, bit reverse, bit-field extract and insert, byte permute | ALU |
| `dot4.s32.s8 d, a, b, c` | `c` plus the dot product of the four bytes of `a` and `b` | ALU |
| `add`, `mul`, `fma`, ... `.f16x2` / `.bf16x2` | Two 16-bit floats per register, correctly rounded | ALU |
| `tmac.m16n16k16.f32.f16 D, A, B, C` | SG-wide tile multiply-accumulate on the matrix unit | MATRIX |
| `bra label` | Branch; diverges when guarded and lanes disagree | CTRL |
| `barrier.wait[.S] [id [, n]]`; `barrier.arrive[.S] id [, n]` | WG barrier `id` (0 to 15), optionally for `n` threads; `arrive` does not wait. With a scope `S` (`wg dev sys`) also a fence: it completes once the arriving SGs' earlier global accesses have | CTRL |
| `fence[.O][.S]` | Fence: wait for this SG's outstanding memory operations (except at `.sg`); under `memory_model = "relaxed"` an acquire at `.dev` or `.sys` (the default) also invalidates the CU's L1 | CTRL |
| `wgreduce.OP.T d, a`; `wgscan[.excl].OP.T d, a`; `wgbcast.b32 d, a, id` | WG-wide reduction, prefix scan and broadcast (`add min max`) | CTRL |
| `grid.sync` | Grid-wide barrier (cooperative launches) | CTRL |
| `exit`, `ret` | End the executing lanes | CTRL |
| `nop` | | CTRL |

Directives: `.kernel name` starts a kernel (a file may contain several; select one with `--kernel`), `.local BYTES` reserves local memory per WG, `.reg N` reserves registers, `.params` declares the arguments' kinds. Comments start with `//` or `#`. Every kernel ends with an implicit `exit`.

### Legacy spellings {#legacy-spellings}

The ISA is simpipe's own. Its first releases spelled some names after an existing GPU virtual assembly language; the names above replaced them in v0.1.8. The older spellings are still accepted, with no warning, and assemble to exactly the same program, so existing kernels keep working; listings, the profile and error messages show the names above.

| Legacy | Primary | Legacy | Primary |
|---|---|---|---|
| `%tid` | `%lid` | `setp` | `cmp` |
| `%ntid` | `%wgsize` | `selp` | `sel` |
| `%ctaid` | `%wgid` | `mad.lo`, `mul.lo` | `mad`, `mul` |
| `%nctaid` | `%nwg` | `ld.param` | `ld.arg` |
| `%laneid` | `%lane` | `.shared` (space and directive) | `.local` |
| `%warpid` | `%sgid` | `bar.sync`, `bar` | `barrier.wait` |
| `%warpsize` | `%sgsize` | `bar.arrive` | `barrier.arrive` |
| `%smid` | `%cuid` | `membar` | `fence` |
| `.cta`, `.gl` (scopes) | `.wg`, `.dev` | `red` | `atom.noret` |
| `ex2`, `lg2` | `exp2`, `log2` | `vote` | `sgvote` |
| `popc` | `popcount` | `shfl` (mode `.bfly`) | `sgshuffle` (mode `.xor`) |
| `brev` | `bitrev` | `.sync`, `.pred`, `.uni` | (no effect; dropped) |

Names that are generic or already simpipe's own are unchanged: the arithmetic and bit-field instructions, `cvt` and its IEEE rounding suffixes (`.rn .rz .rm .rp`, `.rni ...`), `fma`, the type suffixes, `bra`, `exit`, `atom`, `grid.sync`, the SG and WG collectives, `dot4`, `tmac`, `xop` and the directives.

The complete reference, including 16-bit floating point, the matrix unit and its fragment layout, the memory models, the timing model, the GPU presets and the known simplifications, is in [`examples/gpu/README.md`](https://github.com/leondavi/simpipe/blob/master/examples/gpu/README.md). Prefer to write C-like code? See [OpenCL kernels](opencl.html).

## Example kernels

| File | What it shows |
|---|---|
| `vector_add.simt` | Indexing, bounds checks, perfectly coalesced loads |
| `saxpy.simt` | A memory-bound kernel, `fma`, `f32` parameters |
| `reduce_shared.simt` | Local memory, `barrier.wait`, tree reduction, divergence inside a loop |
| `matmul_naive.simt` | 2-D grids, broadcast and coalesced loads |
| `matmul_tiled.simt` | Local-memory tiling: 8 times fewer global transactions |
| `histogram_atomic.simt` | Global atomics and contention |
| `divergence_demo.simt` | Branch divergence and automatic reconvergence |
| `sg_shuffle_reduce.simt` | SG shuffles: a reduction without local memory |
| `matmul_matrix_unit.simt` | The matrix unit with f16 inputs and vector loads, about 10 times faster than `matmul_tiled` |
| `message_passing.simt` | The relaxed memory model: why a consumer needs a fence |
| `barrier_imbalance.simt` | What a WG barrier costs, and load imbalance between the SGs of a WG |
| `grid_reduce.simt` | WG collectives and a grid-wide barrier: a whole reduction in one cooperative launch |

All are in [`examples/gpu`](https://github.com/leondavi/simpipe/tree/master/examples/gpu). The three kernels written for this page are in [`docs/guide/kernels`](https://github.com/leondavi/simpipe/tree/master/docs/guide/kernels).

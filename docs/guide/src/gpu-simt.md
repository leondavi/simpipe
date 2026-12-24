---
title: GPU programming with SIMT
description: A friendly tutorial for simpipe's open SIMT GPU - thread indexing, parameters, predication, global and local memory, barriers, divergence and reconvergence, sub-group shuffles and votes, atomics, occupancy, coalescing, bank conflicts and profiling - plus an ISA quick reference.
lede: simpipe's GPU is an open SIMT machine in the style of contemporary GPUs, built for learning and research. You program it in `.simt`, a small, readable virtual assembly language. This tutorial starts with a first kernel and ends with the optimizations that matter on every GPU. Every result on this page comes from simpipe and can be reproduced with the commands shown.
---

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

The hardware runs threads in groups called **Sub-Groups (SGs)**. An SG executes one instruction at a time for all of its active **lanes**. Each WG runs on one **Compute Unit (CU)**, which holds the registers, the **local memory** and the SG schedulers that its WGs share. Most of GPU performance comes down to keeping SGs busy (enough of them, with enough independent work) and keeping their memory accesses compact.

If you know OpenCL, the terms are the same: an OpenCL *work-item* is a thread, a *sub-group* is an SG, a *work-group* is a WG, and `__local` memory is the CU's local memory. Note that "local memory" here follows OpenCL: it is the fast scratchpad shared by the threads of one WG, not per-thread spill memory as in some other GPU programming models. The ISA, the configuration keys and the statistics keep their historical names (`%warpid`, `%ctaid`, `.shared`, `num_sms`, `max_warps_per_sm`, `warp_insts`, ...); this guide explains each one in the terms above.

## Your first kernel: vector add

Every thread adds one pair of elements, `c[i] = a[i] + b[i]`. Here is the complete kernel, `examples/gpu/vector_add.simt`:

```simt title="vector_add.simt"
.kernel vector_add
    ld.param r0, [0]            // a
    ld.param r1, [1]            // b
    ld.param r2, [2]            // c
    ld.param r3, [3]            // n

    // global thread index: i = ctaid.x * ntid.x + tid.x
    mov r4, %ctaid.x
    mov r5, %ntid.x
    mov r6, %tid.x
    mad.lo.u32 r7, r4, r5, r6

    // threads past the end of the array do nothing
    setp.ge.u32 p0, r7, r3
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
L1 hit 0.0%  L2 hit 0.0%  DRAM reads 256 writes 0
issue slots: issued 7.6% scoreboard 2.6% memory 60.1% pipeline 3.9% mem_throttle 0.0% barrier 0.0% idle 20.9% drained 4.8%

buffer 0 (f32[1024]): [0, 1, 2, 3, 4, 5, 6, 7, ...]
buffer 1 (f32[1024]): [1, 1, 1, 1, 1, 1, 1, 1, ...]
buffer 2 (f32[1024]): [1, 2, 3, 4, 5, 6, 7, 8, ...]
```

`c` holds 1, 2, 3, ...: correct. The summary already tells a story: SIMD efficiency is 100% (no divergence), coalescing is 100% (neighbouring threads read neighbouring words), and 60% of issue slots wait for memory. Vector add does one addition per 12 bytes moved, so it is memory bound, as it should be. Most of the 21% *idle* slots are the kernel launch overhead: every launch spends its first 200 cycles (`kernel_launch_latency`) setting up the grid before the first WG starts. The rest of this page explains each of these numbers.

:::tip Try it in the GUI
Open `examples/gpu/vector_add.simt` in the desktop app (or pick *vector add* from the GPU programs). The Kernel tab shows the listing, the Launch tab the grid and buffers, and the GPU Dashboard every statistic with explanations.
:::

## Thread indexing

Each thread finds its work through special registers:

| Register | Meaning |
|---|---|
| `%tid.x`, `%tid.y`, `%tid.z` | Thread index within its WG |
| `%ntid.x`, `.y`, `.z` | WG size |
| `%ctaid.x`, `.y`, `.z` | WG index within the grid |
| `%nctaid.x`, `.y`, `.z` | Grid size, in WGs |
| `%laneid`, `%warpid`, `%warpsize`, `%smid` | Lane in the SG, SG slot, SG size, CU index |
| `%clock` | Current cycle (low 32 bits) |

The global index of a 1-D launch is `ctaid.x * ntid.x + tid.x`, which `mad.lo.u32` computes in one instruction. For a 2-D problem such as a matrix, compute a row and a column (from `examples/gpu/matmul_naive.simt`):

```simt
    mov r4, %ctaid.y
    mov r5, %ntid.y
    mov r6, %tid.y
    mad.lo.u32 r7, r4, r5, r6       // row = ctaid.y * ntid.y + tid.y
    mov r4, %ctaid.x
    mov r5, %ntid.x
    mov r6, %tid.x
    mad.lo.u32 r8, r4, r5, r6       // col = ctaid.x * ntid.x + tid.x
```

and launch with two-dimensional grid and WG sizes: `--grid 4,4 --block 16,16` covers a 64 x 64 matrix.

:::note Always guard the end
Grids come in whole WGs, so the last WG often has threads past the end of the data. Compare the index with the size and `exit` early, as `vector_add` does. An access outside an allocation stops the launch with an error naming the kernel line, WG and thread.
:::

## Parameters

A launch passes a list of 32-bit words. `ld.param rD, [i]` reads word `i`. Buffers are passed as their device address, integers as themselves, and floats as their bit pattern:

| From | How to pass |
|---|---|
| CLI | `--buffer TYPE:COUNT:INIT` for buffers, `--scalar 1024` for a `u32`, `--scalar 2.0` for an `f32` (the decimal point matters). Buffers come first, then scalars |
| Python | `dev.launch(k, grid, block, args=[x, y, 1024, 2.0])`: any order; `float` values are converted to `f32` bits |
| GUI | The Launch tab: buffers first, then a list of scalars |

Registers hold raw 32 bits; the instruction's type suffix says how to read them: `.u32`, `.s32`, `.f32` or `.b32`. `add.f32 r14, r12, r13` adds them as floats, `add.u32` as integers. When the type is omitted it is `.u32`.

## Predication

Every instruction can be guarded by a predicate register (`p0` to `p7`): `@p0 add ...` runs only in lanes where `p0` is true, and `@!p0` only where it is false. `setp` sets a predicate from a comparison, and `selp` picks one of two values without any branch:

```simt
    setp.lt.f32 p1, r12, 0.0        // p1 = (x < 0)
    @p1 mov.f32 r12, 0.0            // ReLU: negative values become 0
    selp.u32 r6, 40, 24, p0         // r6 = p0 ? 40 : 24
```

Predication is how short `if` statements avoid divergence entirely, as the next sections show.

## Global and local memory

| Space | Scope | Speed | Instructions |
|---|---|---|---|
| **global** | All threads, persists across launches | Slow: through the L1, the L2 and DRAM | `ld.global`, `st.global`, `atom.global` |
| **local** | One WG; reserved with `.shared BYTES` | Fast on-chip scratchpad in the CU, banked | `ld.shared`, `st.shared`, `atom.shared` |
| **param** | Read-only launch parameters | ALU latency | `ld.param` |

Local memory lets a WG load data from global memory once and reuse it many times. In the ISA it is the `.shared` state space: the `.shared` directive reserves it and `ld.shared`/`st.shared` access it. The classic example is matrix multiplication: `matmul_naive.simt` reads every operand from global memory, while `matmul_tiled.simt` stages 16 x 16 tiles in local memory. For a 64 x 64 multiplication:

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

Tiling cuts global load instructions by 16 times and sector transactions by 8 times. At this small size the L1 cache rescues the naive version, so it takes only 17% more cycles; the traffic difference is what grows with the matrix size and on GPUs with smaller caches. Try `-p edu-tiny`, or a larger matrix.

## Barriers

Threads of a WG often need to wait for each other, for example after writing local memory and before reading what other threads wrote. `bar.sync` is a WG-wide barrier: no SG continues until every live SG of the WG has arrived. SGs that have already exited do not count, so an early `exit` cannot deadlock a barrier.

`examples/gpu/reduce_shared.simt` sums 256 values per WG with a tree in local memory. Each step halves the number of active threads, with a barrier between steps:

```simt
    shl r9, r3, 2               // my shared slot = tid * 4
    st.shared.u32 [r9], r7
    bar.sync

    shr r10, r5, 1              // s = ntid / 2
LOOP:
    setp.eq.u32 p1, r10, 0
    @p1 bra DONE
    setp.lt.u32 p2, r3, r10     // active if tid < s
    @!p2 bra SKIP
    add r11, r3, r10
    shl r11, r11, 2
    ld.shared.u32 r12, [r11]    // sdata[tid + s]
    ld.shared.u32 r13, [r9]     // sdata[tid]
    add r13, r13, r12
    st.shared.u32 [r9], r13
SKIP:
    bar.sync
    shr r10, r10, 1
    bra LOOP
```

```shell
simpipe gpu examples/gpu/reduce_shared.simt --grid 16 --block 256 \
    --buffer u32:4096:ones --buffer u32:1:zero --scalar 4096
```

```output
kernel reduce_shared  grid [16, 1, 1] WG [256, 1, 1]
cycles 2470  SG-insts 10928  IPC 4.424  SIMD eff 96.0%
occupancy achieved 69.8% / theoretical 100.0% (limited by SGs, 4 WGs/CU)
global ld/st 128/0  transactions 512/0  coalescing 100.0%  local bank conflicts 0
L1 hit 0.0%  L2 hit 2.3%  DRAM reads 513 writes 0
issue slots: issued 55.3% scoreboard 14.2% memory 4.9% pipeline 4.5% mem_throttle 0.0% barrier 8.4% idle 11.0% drained 1.8%

buffer 0 (u32[4096]): [1, 1, 1, 1, 1, 1, 1, 1, ...]
buffer 1 (u32[1]): [4096]
```

The sum is 4096, as expected. 8.4% of the issue slots are spent waiting at barriers.

## Divergence and automatic reconvergence

When the lanes of an SG disagree on a branch, the SG **diverges**: it runs one path with the other lanes masked off, then the other path, and continues with all lanes once the paths meet again. That meeting point is the **reconvergence point**.

You do not have to mark it. The simpipe assembler builds the control-flow graph of the kernel and computes the **immediate post-dominator** of every branch, the first instruction that every path from the branch must pass through, the same analysis production GPU compilers perform. `--listing` shows the result:

```shell
simpipe gpu examples/gpu/divergence_demo.simt --grid 2 --block 64 --buffer u32:128:zero --listing
```

```output
.kernel divergence_demo
// regs/thread: 8  local mem: 0 B  params: 1
     0  ld.param r0, [0]
     1  mov r1, %tid.x
     2  mov r2, %ctaid.x
     3  mov r3, %ntid.x
     4  mad.lo.u32 r4, r2, r3, r1
     5  and r5, r1, 1
     6  setp.eq.u32 p0, r5, 0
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
L1 hit 0.0%  L2 hit 0.0%  DRAM reads 0 writes 0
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

Both paths run one after the other with half the lanes idle, so SIMD efficiency drops to 71.7%. Branch divergence is free when all lanes of an SG agree; it costs when they do not. When the two paths are short, predication avoids the branch altogether. [`parity_select.simt`](kernels/parity_select.simt) computes the same result with one `selp`:

```simt title="parity_select.simt"
    and r5, r1, 1
    setp.eq.u32 p0, r5, 0          // even lane?
    selp.u32 r6, 40, 24, p0        // no branch: every lane stays active
```

| Kernel | SG instructions | SIMD efficiency | Cycles |
|---|---|---|---|
| `divergence_demo` (branch) | 120 | 71.7% | 423 |
| `parity_select` (predicated) | 48 | 100.0% | 361 |

:::note SIMT, ITS and MIMD
By default the simulated GPU uses a classic SIMT reconvergence stack. Set `exec_model = "its"` for the independent thread scheduling of recent GPUs (per-thread PCs and convergence barriers), or `exec_model = "mimd"` to run every thread on its own scalar core context. For well-structured kernels the results are the same; the timing and statistics differ, and code that relies on lanes of one SG making progress independently, such as spin locks between lanes, only completes under ITS and MIMD. Compare them with `simpipe gpu ... --model all`; see *Execution models* in `examples/gpu/README.md`.
:::

## Sub-group shuffles and votes

Lanes of an SG can exchange registers directly, without local memory or barriers:

| Instruction | Meaning |
|---|---|
| `shfl.idx.b32 d, a, b` | `d` = `a` from lane `b` modulo the SG size |
| `shfl.up.b32 d, a, b` | from lane `laneid - b` |
| `shfl.down.b32 d, a, b` | from lane `laneid + b` |
| `shfl.xor.b32 d, a, b` | from lane `laneid ^ b` (butterfly) |
| `vote.any.pred pD, p` / `vote.all.pred` | SG-wide OR / AND of a predicate |
| `vote.ballot.b32 d, p` | Bit mask of the lanes where `p` is true |

For `up`, `down` and `xor`, a source lane outside the SG gives the caller its own value; so does an inactive source lane, for every mode. `examples/gpu/warp_shuffle_reduce.simt` reduces an SG's values entirely in registers in log2(32) = 5 steps:

```simt
    mov r9, %warpsize
    shr r9, r9, 1               // offset = warpsize / 2
SHUFFLE:
    setp.eq.u32 p1, r9, 0
    @p1 bra REDUCED
    shfl.down.b32 r10, r7, r9   // value from lane + offset
    add r7, r7, r10
    shr r9, r9, 1
    bra SHUFFLE
REDUCED:
    mov r11, %laneid
    setp.ne.u32 p2, r11, 0
    @p2 exit
    atom.global.add.u32 r12, [r1], r7
    exit
```

On the same 4096 values it needs 6,528 SG instructions and 1,909 cycles, against 10,928 instructions and 2,470 cycles for the local-memory tree, and it uses no barriers at all.

## Atomics

`atom.global.OP.T d, [addr], b` performs a read-modify-write at the L2 and returns the old value; `OP` is `add`, `min`, `max`, `exch`, `cas`, `and`, `or` or `xor` (`cas` takes a third operand). `atom.shared` does the same on local memory. Atomics to the same 32-byte sector, from any SG or CU, are serialized, so contention matters (set `atomic_unit = "address"` to serialize only atomics to the same address). `examples/gpu/histogram_atomic.simt` counts values into bins:

```shell
simpipe gpu examples/gpu/histogram_atomic.simt --grid 16 --block 256 \
    --buffer u32:4096:iota --buffer u32:256:zero --scalar 4096 --scalar 16
```

| Bins | Cycles | What happens |
|---|---|---|
| 1 | 17,294 | All 32 lanes of every SG hit the same word: 32 serialized passes per atomic |
| 16 | 1,938 | Two lanes per bin in each SG (two passes), and every SG shares the same two sectors |
| 256 | 1,229 | Neighbouring lanes hit different bins: one pass, little contention |

A common optimization is a per-WG histogram in local memory (`atom.shared.add`), merged into global memory once per WG.

## Occupancy and its limiter

**Occupancy** is how many SGs are resident on a CU compared with the maximum. More resident SGs give the scheduler more independent instructions to pick from while other SGs wait for memory. The number of WGs that fit on a CU is the minimum of four limits:

| Limit | Parameter | Kernel property |
|---|---|---|
| SG slots | `max_warps_per_sm` (SGs per CU) | SGs per WG = WG size / SG size |
| WG slots | `max_blocks_per_sm` (WGs per CU) | One per WG |
| Registers | `regs_per_sm`, `reg_alloc_granularity` | Registers per thread (highest register used + 1, or `.reg N`) |
| Local memory | `shared_mem_per_sm` (local memory per CU) | `.shared` bytes per WG |

The resource that runs out first is the **limiter**, reported in every summary as `SGs`, `WGs`, `registers` or `local memory`. On `edu-small`, `reduce_shared` (16 registers, 1 KiB local memory, 256 threads) fits 4 WGs per CU, limited by SG slots. Shrink the register file and registers become the limiter:

```shell
simpipe gpu examples/gpu/reduce_shared.simt --grid 16 --block 256 \
    --buffer u32:4096:ones --buffer u32:1:zero --scalar 4096 -s regs_per_sm=8192
```

```output
cycles 2997  SG-insts 10928  IPC 3.646  SIMD eff 96.0%
occupancy achieved 41.2% / theoretical 50.0% (limited by registers, 2 WGs/CU)
```

Half the occupancy costs 21% more cycles here. Small WGs show another limit: with 64-thread WGs, `divergence_demo` reports *limited by WGs, 8 WGs/CU*: 8 WGs of 2 SGs fill only half of the 32 SG slots. In Python, `dev.occupancy(kernel, block)` answers the question without launching.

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
| 32 | 4,096 | 22.2% | 3,328 |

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

## Profiling with the GPU dashboard

Every launch reports where the issue slots went. Use it as a decision tree:

| Dominant stall | Meaning | Try |
|---|---|---|
| **memory** | SGs wait for global memory | Better coalescing, local-memory reuse, more occupancy to hide latency |
| **scoreboard** | SGs wait for results of their own earlier instructions | More independent instructions per thread (unrolling, several elements per thread), more SGs |
| **pipeline** | A functional unit is saturated | Fewer SFU operations (`div`, `sqrt`, `sin`), cheaper instruction choices |
| **mem_throttle** | Memory back-pressure: the CU's load/store unit is held by an earlier request waiting for a free L1 MSHR or cache port | Fewer, wider or better coalesced accesses, more reuse in local memory; or more `l1.mshrs` in the configuration |
| **barrier** | SGs wait at `bar.sync` | Balance work between SGs, fewer barriers, SG shuffles instead of local memory |
| **idle**, **drained** | Schedulers have no SGs (idle includes the 200-cycle launch overhead) | A larger grid, smaller WGs for better load balance; fewer, larger launches |

The GUI's GPU Dashboard shows the same breakdown as a bar, together with occupancy, SIMD efficiency, coalescing, cache hit rates, a per-CU timeline (set `timeline_interval`) and IPC per CU. Compare SG schedulers with `-s scheduler=lrr`, `gto` or `two_level`.

### Which instruction? The per-instruction profile

The breakdown says *why* slots are lost; the per-instruction profile says *where*. Every instruction of the kernel gets its executions, active lanes, global sectors and transactions, local-memory bank conflicts, and the stalled slots charged to it: when a scheduler cannot issue, the slots are charged to the instruction its first waiting SG is stuck at, so the stall columns of all instructions add up exactly to the breakdown above. Print it with `--profile` (the 20 most expensive instructions; `--profile 0` lists all):

```shell
simpipe gpu matmul_matrix_unit.simt --grid 4,4 --block 32 \
    --buffer u32:2048:ones --buffer u32:2048:ones --buffer f32:4096:zero --scalar 64 --profile
```

The same report starts with the operations by precision (fp32, fp16, bf16, 8-bit, matrix), the bytes moved at each memory level and a **roofline** summary: achieved operations per second and DRAM bandwidth against the configured peaks (`clock_ghz` turns cycles into seconds), the arithmetic intensity (operations per DRAM byte) and whether the kernel sits left of the ridge point (memory bound) or right of it (compute bound). The GPU Dashboard draws the roofline and lists the instructions in a table; Python gets the same data in `stats.pc_profile`, `stats.flops` and `stats.roofline`.

DRAM traffic includes the write-back of the L2's dirty lines when the launch ends (`l2_flush_lines`, `l2_flush_cycles`), so a kernel's output is counted even if it would still sit in the L2. Kernels that overlap on [streams](#streams-timed-copies-and-launch-plans) share the L2: the last one to end writes back the lines of all of them.
## L2 slices and the crossbar

By default the L2 is one cache shared by all CUs. Real GPUs cut it into slices, each in front of part of the memory, with an on-chip network between the CUs and the slices. Turn that on with two settings:

```bash
simpipe gpu vector_add.simt --grid 64 --block 256 \
    --buffer f32:16384:iota --buffer f32:16384:ones --buffer f32:16384:zero --scalar 16384 \
    -s l2_slices=4 -s 'xbar={"latency":8,"port_bytes":32,"interleave_bytes":256}'
```

* `l2_slices = N` makes N address-interleaved slices. Consecutive `xbar.interleave_bytes` (256) bytes belong to one slice, the next 256 to the next slice, and so on. `l2.size_kb`, `l2.ports` and `l2.mshrs` stay totals: each slice gets a share and has its own ports and miss registers.
* `xbar` is the crossbar between the CUs and the slices. Each CU and each slice has a port per direction that moves `port_bytes` per cycle (0 = unlimited), and a packet takes `latency` cycles between ports. A load miss sends an 8-byte request and gets its 32-byte sector back; a store carries its sector and is not acknowledged over the network.

The summary then shows the accesses per slice, and `LaunchStats.l2_slices` and `LaunchStats.xbar` hold the details. Two effects to try:

| Experiment | What you see |
|---|---|
| Spread accesses: consecutive SGs touch consecutive 256-byte chunks | Every slice does a quarter of the work; bandwidth grows with the number of slices |
| A hot spot: a stride of `slices x 256` bytes between SGs | Every access lands in slice 0: its ports are the bottleneck and the kernel slows down by up to the number of slices |
| A narrow crossbar: `port_bytes = 16` | A CU needs two cycles per 32-byte sector; streaming kernels become crossbar-bound (`xbar.contention_cycles`) |

The presets keep one slice and an ideal crossbar, so their results are the same as before.

## Streams, timed copies and launch plans

`simpipe gpu kernel` measures the kernel alone: buffers appear in device memory for free. To include the host-device copies, add `--copy-timing`. Every buffer is uploaded over the host link, the kernel runs and every buffer is downloaded, one after another:

```bash
simpipe gpu vector_add.simt --grid 4 --block 256 --copy-timing \
    --buffer f32:1024:iota --buffer f32:1024:ones --buffer f32:1024:zero --scalar 1024
```

A copy of `b` bytes takes `host_link.latency + ceil(b / host_link.bytes_per_cycle)` cycles (defaults: 1400 cycles and 11.4 bytes per cycle, about 1 microsecond and 16 GB/s at 1.4 GHz). Copies in the same direction wait for each other; uploads and downloads overlap unless `host_link.full_duplex = false`.

To overlap copies with kernels, or kernels with each other, write a **launch plan**: buffers, kernels and a list of commands on **streams**. Commands of one stream run in order; different streams overlap. `record` marks a point of a stream and `wait` holds another stream until that point.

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
args = [4096, 2.0, "x", "y"]
[[command]]
stream = 1
download = "y"
```

```bash
simpipe gpu --plan overlap.toml
```

The output lists every command with its stream, start and end cycle, then the first values of every downloaded buffer. `--json FILE` writes the whole result, with the statistics of every kernel. A buffer's `init` is its host data (`zero`, `iota`, `ones`, `rand` with an optional `seed`, a number, or a list); device buffers start at zero until an `upload`. Launch arguments are buffer names, integers or floats.

How concurrent kernels share the GPU: a CU runs the WGs of one kernel at a time. Every cycle the running kernels are visited oldest first, and each may start WGs on the CUs that hold no WGs of another kernel. An older kernel keeps every CU it can fill; a younger kernel starts on the CUs left free (when the older one has fewer WGs than CUs, or none left to start) and takes over CUs as they drain. Two small kernels therefore run side by side, on different CUs. Running kernels share the L2, the crossbar and the DRAM, so each kernel's memory statistics include the others' traffic.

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

## ISA quick reference

`T` is a type suffix: `.u32`, `.s32`, `.f32`, `.b32`, and the packed 16-bit floats `.f16x2 .bf16x2`; memory accesses also accept `.u8 .s8 .u16 .s16 .f16 .bf16`. Vector operands name consecutive registers: `{r4, r5, r6, r7}` or `{r4..r7}`. Operands are registers `r0`-`r255`, predicates `p0`-`p7`, special registers, or immediates (decimal, `0x` hex, `0b` binary, floats such as `1.5` for `.f32`).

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
| `setp.CMP.T pD, a, b` | `CMP` is `eq ne lt le gt ge` | ALU |
| `selp.T d, a, b, [!]p` | `d = p ? a : b` | ALU |
| `rcp`, `sqrt`, `rsqrt`, `sin`, `cos`, `ex2`, `lg2.f32 d, a` | Transcendentals | SFU |
| `cvt[.rni/.rzi/.rmi/.rpi].DT.ST d, a` | Type conversion | ALU |
| `ld.{global,shared}.T d, [addr]`; `st.{global,shared}.T [addr], a` | Load and store; `[rN]`, `[rN+imm]`, `[imm]` | LDST |
| `ld/st.{global,shared}.{v2,v4}.T` | Vector load and store of 2 or 4 consecutive registers | LDST |
| `ld.param d, [i]` | Launch parameter `i` | ALU |
| `atom.{global,shared}.OP.T d, [addr], b [, c]` | Atomic read-modify-write; returns the old value | LDST |
| `red.{global,shared}.OP.T [addr], b` | Atomic without a result: the SG does not wait for it | LDST |
| `vote.{any,all}.pred pD, [!]p`; `vote.ballot.b32 d, [!]p` | SG votes | ALU |
| `shfl.{idx,up,down,xor}.b32 d, a, b [, w]` | SG shuffles, optionally within segments of `w` lanes | ALU |
| `sgreduce.OP.T d, a`; `sgscan[.excl].OP.T d, a` | SG-wide reduction and prefix scan (`add min max`) | ALU |
| `popc`, `clz`, `brev.b32 d, a`; `bfe`, `bfi`, `perm` | Bit counting, bit reverse, bit-field extract and insert, byte permute | ALU |
| `dot4.s32.s8 d, a, b, c` | `c` plus the dot product of the four bytes of `a` and `b` | ALU |
| `add`, `mul`, `fma`, ... `.f16x2` / `.bf16x2` | Two 16-bit floats per register, correctly rounded | ALU |
| `tmac.m16n16k16.f32.f16 D, A, B, C` | SG-wide tile multiply-accumulate on the matrix unit | MATRIX |
| `bra label` | Branch; diverges when guarded and lanes disagree | CTRL |
| `bar.sync [id [, n]]`; `bar.arrive id [, n]` | WG barrier `id` (0 to 15), optionally for `n` threads; `arrive` does not wait | CTRL |
| `membar` | Wait for this SG's outstanding memory operations (and, under `memory_model = "relaxed"`, invalidate the CU's L1) | CTRL |
| `exit`, `ret` | End the executing lanes | CTRL |
| `nop` | | CTRL |

Directives: `.kernel name` starts a kernel (a file may contain several; select one with `--kernel`), `.shared BYTES` reserves local memory per WG, `.reg N` reserves registers. Comments start with `//` or `#`. Every kernel ends with an implicit `exit`.

The complete reference, including 16-bit floating point, the matrix unit and its fragment layout, the memory models, the timing model, the GPU presets and the known simplifications, is in [`examples/gpu/README.md`](https://github.com/leondavi/simpipe/blob/master/examples/gpu/README.md). Prefer to write C-like code? See [OpenCL kernels](opencl.html).

## Example kernels

| File | What it shows |
|---|---|
| `vector_add.simt` | Indexing, bounds checks, perfectly coalesced loads |
| `saxpy.simt` | A memory-bound kernel, `fma`, `f32` parameters |
| `reduce_shared.simt` | Local memory, `bar.sync`, tree reduction, divergence inside a loop |
| `matmul_naive.simt` | 2-D grids, broadcast and coalesced loads |
| `matmul_tiled.simt` | Local-memory tiling: 8 times fewer global transactions |
| `histogram_atomic.simt` | Global atomics and contention |
| `divergence_demo.simt` | Branch divergence and automatic reconvergence |
| `warp_shuffle_reduce.simt` | SG shuffles: a reduction without local memory |
| `matmul_matrix_unit.simt` | The matrix unit with f16 inputs and vector loads, about 10 times faster than `matmul_tiled` |
| `message_passing.simt` | The relaxed memory model: why a consumer needs a fence |

All are in [`examples/gpu`](https://github.com/leondavi/simpipe/tree/master/examples/gpu). The three kernels written for this page are in [`docs/guide/kernels`](https://github.com/leondavi/simpipe/tree/master/docs/guide/kernels).

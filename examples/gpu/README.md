# Simpipe SIMT GPU

> Prefer OpenCL C? See [`opencl/`](opencl/README.md): simpipe compiles OpenCL kernels to SPIR-V with an open-source clang and translates them to SIMT.

An open GPU model for research and teaching. It resembles contemporary
NVIDIA-style GPUs (warps, SIMT execution, streaming multiprocessors, shared
memory, a cache hierarchy) but it is **not** a model of any specific product.
Every parameter is visible and configurable.

The kernels in this directory are commented for students:

| File | What it shows |
|------|---------------|
| `vector_add.simt` | indexing, bounds checks, perfectly coalesced loads |
| `saxpy.simt` | a memory-bound kernel, `fma`, f32 parameters |
| `reduce_shared.simt` | shared memory, `bar.sync`, tree reduction, divergence inside a loop |
| `matmul_naive.simt` | 2-D grids, broadcast vs. coalesced loads |
| `matmul_tiled.simt` | shared-memory tiling: ~8x fewer global transactions than naive |
| `histogram_atomic.simt` | global atomics and contention |
| `divergence_demo.simt` | branch divergence and automatic reconvergence |
| `warp_shuffle_reduce.simt` | warp shuffles: a reduction without shared memory |

## Quick start (Rust)

```rust
use simpipe_core::gpu::{Gpu, preset};

let mut gpu = Gpu::new(preset("edu-small").unwrap())?;
let k = Gpu::assemble(include_str!("vector_add.simt"))?;
let n = 1000u32;
let (a, b, c) = (gpu.alloc(4 * n as u64), gpu.alloc(4 * n as u64), gpu.alloc(4 * n as u64));
gpu.write_f32s(a, &vec![1.0; n as usize]);
gpu.write_f32s(b, &vec![2.0; n as usize]);
let stats = gpu.launch(&k, [n.div_ceil(256), 1, 1], [256, 1, 1], &[a as u32, b as u32, c as u32, n])?;
println!("{}", stats.summary());
println!("{}", k.disasm());            // shows the computed reconvergence points
```

## The SIMT ISA

### Execution model

* A **kernel** runs on a **grid** of **thread blocks** (up to 3-D each). A block
  runs on one SM and is split into **warps** of `warp_size` threads (default 32).
* A warp executes one instruction at a time for all of its **active lanes**.
  When lanes disagree on a branch, the warp runs both paths one after the
  other with lanes masked off. It continues with all lanes once the paths meet
  (see *Reconvergence*).

### Registers

| Name | Description |
|------|-------------|
| `r0` .. `r255` | 32-bit general registers, private to each thread. A kernel's register count is its highest register + 1 (or `.reg N`); it limits occupancy. |
| `p0` .. `p7` | 1-bit predicates, private to each thread. |
| `%tid.{x,y,z}` | thread index within the block |
| `%ntid.{x,y,z}` | block dimensions |
| `%ctaid.{x,y,z}` | block index within the grid |
| `%nctaid.{x,y,z}` | grid dimensions |
| `%laneid` | lane within the warp |
| `%warpid` | warp slot on the SM |
| `%smid` | SM index |
| `%warpsize` | threads per warp |
| `%clock` | current cycle (low 32 bits) |

Registers hold raw 32-bit values. The instruction type says how to interpret
them: `.u32`, `.s32`, `.f32` (IEEE single) or `.b32` (untyped). Memory
accesses can also use `.u8 .s8 .u16 .s16`, which are zero- or sign-extended
on load. When the type is omitted it is `.u32`.

### Syntax

```
.kernel name          // starts a kernel; a file may contain several
.shared 2048          // static shared memory per block, in bytes
.reg 32               // optional: reserve registers per thread
label:
    @p0  add.s32 r1, r2, 5      // guarded: only lanes with p0 true execute
    @!p1 bra label              // negated guard
// comment      # comment
```

Immediates can be decimal, `0x` hex or `0b` binary. Float immediates
(`1.5`, `2e-3`, `inf`) are accepted for `.f32` instructions. `0fXXXXXXXX` gives
raw float bits. Memory operands are `[rN]`, `[rN+imm]`, `[rN-imm]` or `[imm]`;
the offset must fit in 32 bits and the address wraps around 32 bits.

The assembler is strict: a type or modifier an instruction does not support
(for example `add.u64`, `add.f16` or `ld.global.v4.f32`) is an error that
names the line, the token and what the instruction accepts. A few PTX-style
modifiers are accepted everywhere and **ignored on purpose**, because they do
not change results in this model: `.lo .rn .approx .sync .pred .nc .ca .cg .uni`.

`mad.f32` is a fused multiply-add (one rounding), like `fma.f32`. `cvt`
takes an optional rounding modifier: `.rzi` (toward zero), `.rni` (nearest,
ties to even), `.rmi` (toward -inf) and `.rpi` (toward +inf). Without one,
float-to-int conversion truncates and float-to-float conversion is exact.

### Parameters

A launch passes a list of 32-bit words. `ld.param rD, [i]` reads word `i`.
Device pointers are passed as words (`addr as u32`) and floats as their bit
patterns (`x.to_bits()`).

### Memory spaces

* **global**: 32-bit device addresses returned by `Gpu::alloc`. Every access is
  checked: an access outside a live allocation, or a misaligned one, stops the
  launch with an error that names the kernel line, block and thread.
  Allocations are separated by 256 unmapped guard bytes, so an access just
  past the end of one buffer is reported instead of landing in the next.
* **shared**: per-block scratchpad, addresses `0 .. .shared`. Organised in
  `shared_banks` banks of `shared_bank_bytes` bytes.
* **param**: read-only launch parameters.

### Instructions

| Instruction | Semantics | Unit |
|-------------|-----------|------|
| `mov.T d, a` | d = a (register, immediate or special register) | ALU |
| `add/sub/mul.T d, a, b` | arithmetic (`.u32/.s32` wrap around, `.f32` IEEE) | ALU |
| `mul.hi.{u32,s32} d, a, b` | high 32 bits of the 64-bit product | ALU |
| `mad.T d, a, b, c` | d = a*b + c (`mad.lo` for integers) | ALU |
| `fma.f32 d, a, b, c` | fused multiply-add, single rounding | ALU |
| `div/rem.T d, a, b` | integer division by 0 gives all ones (div) or `a` (rem); `INT_MIN / -1` wraps to `INT_MIN` (rem 0) | SFU |
| `neg/abs.T d, a`, `min/max.T d, a, b` | | ALU |
| `and/or/xor d, a, b`, `not d, a` | bitwise | ALU |
| `shl d, a, b`, `shr.{u32,s32} d, a, b` | shifts (logical/arithmetic; a shift of 32 or more gives 0, or all sign bits for `shr.s32`) | ALU |
| `setp.CMP.T pD, a, b` | CMP is `eq ne lt le gt ge`; f32 comparisons with NaN are false except `ne`. For `.f32` only: the unordered `equ neu ltu leu gtu geu` (true when an operand is NaN), `num` (neither is NaN) and `nan` (either is) | ALU |
| `selp.T d, a, b, [!]p` | d = p ? a : b | ALU |
| `rcp/sqrt/rsqrt/sin/cos/ex2/lg2.f32 d, a` | transcendental functions (see *Floating point*) | SFU |
| `cvt[.rni/.rzi/.rmi/.rpi].DT.ST d, a` | convert between types (float to int truncates by default and saturates) | ALU |
| `ld.{global,shared}.T d, [addr]` | load | LDST |
| `st.{global,shared}.T [addr], a` | store | LDST |
| `ld.param d, [i]` | read launch parameter `i` | ALU |
| `atom.{global,shared}.OP.T d, [addr], b [, c]` | OP is `add min max exch cas and or xor`; d = old value; `cas` stores c if old == b | LDST |
| `vote.{any,all}.pred pD, [!]p` | warp-wide OR / AND over the active lanes | ALU |
| `vote.ballot.b32 d, [!]p` | bit mask of active lanes with p true | ALU |
| `shfl.{idx,up,down,xor}.b32 d, a, b` | read `a` from another lane (`idx`: lane b modulo the warp size, `up`: lane-b, `down`: lane+b, `xor`: lane^b); an out-of-range (`up`/`down`/`xor`) or inactive source lane gives the caller's own value | ALU |
| `bra label` | branch (diverges when guarded and lanes disagree) | CTRL |
| `bar.sync [id]` | block-wide barrier (the id is ignored) | CTRL |
| `membar` | wait until this warp's outstanding memory operations are done | CTRL |
| `exit` / `ret` | terminate the executing lanes | CTRL |
| `nop` | | CTRL |

Modifiers that only matter on real hardware (`.lo`, `.rn`, `.approx`,
`.sync`, `.pred`) are accepted and ignored. Every kernel ends with an implicit
`exit`.

### Floating point

`.f32` arithmetic is IEEE single precision with round-to-nearest-even and
no flush of denormals. Results are bit-identical on every host:

* `add sub mul div sqrt rcp fma mad` are correctly rounded (`rcp` is
  `1 / a`, `rsqrt` is `1 / sqrt(a)`, two roundings).
* `sin cos ex2 lg2` use a portable implementation (a Rust port of musl's
  libm, not the host's), accurate to within 1 ulp.
* Every operation that produces a NaN returns the canonical NaN
  `0x7fffffff`, as NVIDIA GPUs do. `neg` and `abs` only change the sign
  bit, also of a NaN.
* `min`/`max` return the other operand when one is NaN and treat -0 as
  smaller than +0.

### Reconvergence

The assembler builds the control-flow graph and computes the **immediate
post-dominator** of every guarded branch: the first instruction that every
path from the branch must pass through. When a warp diverges, the hardware
**SIMT stack** pushes one entry per path. Each entry holds a PC, the lanes on
that path and the reconvergence PC. The warp executes the paths in turn and
pops an entry when it reaches the reconvergence PC. Real compilers make the
same analysis when they insert their reconvergence markers.
`Kernel::disasm()` prints each branch's reconvergence point:

```
     8  @p0 bra EVEN                                // reconverge at JOIN (pc 26)
```

Barriers count warps. All live warps of the block must arrive; warps that
have exited do not count, so an early `exit` cannot deadlock a barrier.

## Execution models: SIMT, ITS and MIMD

GPUs trade flexibility for efficiency by issuing one instruction for many
threads at once. simpipe lets you move along that spectrum with one setting,
`exec_model`, and run the *same* kernel (hand-written or OpenCL) under each
model. The results in memory are identical; the timing and the statistics
show what each design costs.

```text
              one instruction issues for ...         divergence             memory requests
simt   (default)  all active lanes of a warp      paths run one after      coalesced per warp
                  (one PC per warp)               the other (SIMT stack)   instruction
its    (Volta)    the lanes of a warp that share  paths interleave,        coalesced per group
                  a PC (one PC per thread)        reconverge at barriers
mimd              one thread (one PC per thread,  free: each thread runs   one per thread
                  on its own core slot)           only its own path        (optional window)
```

### simt: lockstep warps

This is the model described above. A warp has one PC and an active mask;
a divergent branch pushes both paths on the reconvergence stack and the warp
executes them one after the other, then pops back to the full mask at the
immediate post-dominator.

```text
lanes 0-31   ████████ if ████████████████████ join ████████
taken (16)            ████████                   (waits)
not taken (16)                  ████████████     (waits)
                      ^ divergent: SIMD efficiency 50% until join
```

### its: independent thread scheduling

`exec_model = "its"` models Volta-style independent thread scheduling. Every
lane has its own PC. At each issue opportunity the scheduler groups the
lanes of a warp by PC and issues one group, the oldest ready one first, so
divergent paths **interleave** instead of running back to back.
Reconvergence uses **convergence barriers** instead of a stack. A divergent
branch registers a barrier at its reconvergence point for the lanes that
took it; this is where a compiler would put `BSSY`/`BSYNC`. A lane that
reaches the barrier waits until every live participant has arrived, then
they continue together. Lanes that happen to reach the same PC also issue
together.

```text
warp PCs:   lane 0..15 -> pc 12   lane 16..31 -> pc 20
issue:      [0-15]@12  [16-31]@20  [0-15]@13  [16-31]@21 ...   (interleaved)
join (pc 30): convergence barrier {0..31}: first arrivals wait, last arrival releases
```

Waiting at a convergence barrier must not block a warp forever. In an
intra-warp spin lock, the lane holding the lock waits at the barrier while
the other lanes spin, waiting for the lock. Under SIMT that kernel never
finishes: the spinning lanes are on top of the stack, so the holder never
runs again (set `max_cycles` to stop such a launch). Under ITS, when the running lanes take
`its.yield_backedges` backward branches (default 64) while other lanes wait,
the waiting lanes are released to continue on their own (a *yield*,
counted in `its_yields`). The lock holder then leaves the critical section
and the lock passes on. The price is that lanes released this way no longer
reconverge at that barrier; a lower setting makes spin locks faster and
loops with divergent trip counts less efficient.

`bar.sync` counts threads under ITS: a warp arrives once all of its live
lanes wait at a barrier. The scoreboard stays per warp, so interleaved
groups wait for each other's in-flight registers, as on real hardware.

### mimd: an array of scalar cores

`exec_model = "mimd"` turns every SM into an array of simple in-order cores:

```text
SM ┌─ core 0 ─ threads 0, 32, 64, ...  (threads_per_core contexts, one issue slot)
   ├─ core 1 ─ threads 1, 33, 65, ...
   │   ...                                  shared: scalar ALU/SFU/LDST units,
   └─ core N-1                              L1, shared memory, barrier unit
```

* `mimd.cores_per_sm` cores (default 0 = one per ALU lane, `alu.units * alu.lanes`)
  each issue `issue_width` instructions per cycle, from different threads;
* each core holds `mimd.threads_per_core` hardware thread contexts (default
  0 = the SIMT thread capacity of the SM spread over the cores) and picks one
  with `mimd.thread_policy`: `rr` (fine-grained round robin) or `gto`
  (switch on stall);
* every SIMD lane of a pipeline becomes a scalar unit, so the SM's
  arithmetic throughput is unchanged. Units are split among the cores when
  there are at least as many units as cores, otherwise they are shared;
* every thread has its own PC and scoreboard, so divergence costs nothing,
  and every memory access is a request of its own: nothing is coalesced
  across threads. `mimd.coalesce_window = N` merges a global load or store
  into a request for the same sector that a core of the SM made within the
  last N cycles, to study how much a coalescer buys back;
* warp collectives (`shfl`, `vote`) still act on the threads of a logical
  warp of `warp_size` threads (`%laneid` and `%warpsize` keep their meaning).
  A thread that reaches one waits until every other live thread of its
  logical warp waits at a collective or a barrier, or has exited.

Under MIMD the "warp" counters of `LaunchStats` count threads: `warp_insts`
is the number of issue slots used (one thread each), `warps_per_block` is
the block size, and SIMD efficiency is 100% by construction. Use
`issue_utilization` (the fraction of core issue slots used) and `thread_ipc`
instead.

### Comparing the models

```bash
simpipe gpu examples/gpu/divergence_demo.simt --grid 2 --block 128 \
    --buffer u32:256:zero --model all          # side-by-side table
simpipe gpu examples/gpu/vector_add.simt --grid 4 --block 256 \
    --buffer f32:1024:iota --buffer f32:1024:ones --buffer f32:1024:zero \
    --scalar 1024 --model mimd --set mimd.coalesce_window=4
python examples/python/gpu_exec_models.py 8    # 8-way divergence + strided copy
```

The GUI has the same selector in the Launch tab, and the dashboard shows the
model's counters, the histogram of active lanes per issued instruction and a
heatmap of every scheduler's (or core's) issue utilization.

What the validation tests measure (`gpu/exec_model_tests.rs`, edu-small, one
warp or one SM):

| Experiment | simt | its | mimd |
|------------|------|-----|------|
| k-way divergence, 96 instructions per path: cycles of the paths | 2·k·96 (sum of paths) | 2·k·96 | 96 (longest path) |
| intra-warp spin lock, 32 lanes | never finishes | completes (31 yields) | completes |
| unit-stride load, 2048 threads: transactions | 256 | 256 | 2048 (256 with a 4-cycle window) |
| independent adds: thread IPC per SM | | | `cores x issue_width` |

### Teaching guidance

* **Divergence.** Run `divergence_demo.simt` or the k-way kernel of
  `gpu_exec_models.py` under all three models. SIMT and ITS issue the same
  number of warp instructions (the paths are serialized or interleaved, but
  every path is issued once per warp), so their SIMD efficiency is the same.
  MIMD needs many more issue slots, but each thread issues only its own path,
  so with enough cores it finishes in the time of the longest path.
* **Why warps at all?** Run `vector_add.simt` or `saxpy.simt` under MIMD:
  every thread makes its own memory request, so transactions grow 8x
  (coalescing efficiency 12.5% for 4-byte elements). Then raise
  `mimd.coalesce_window` and watch the transactions come back down. Compare
  the issue slots used: a SIMT scheduler issues 32 threads' work per slot.
* **Forward progress.** The spin-lock kernel in `exec_model_tests.rs`
  shows why Volta introduced independent thread scheduling. Vary
  `its.yield_backedges` and watch `its_yields` and the cycle count.
* **Collectives.** `warp_shuffle_reduce.simt` gives the same sum under every
  model. Under MIMD the `collectives` counter shows how often the threads of
  a logical warp had to wait for each other.
* **Latency hiding.** Under MIMD, vary `mimd.threads_per_core` (fewer
  contexts per core means less latency hiding) and `mimd.thread_policy`, and
  look at the per-core issue-slot breakdown (`scheduler_stalls`).

### Simplifications of the alternative models

* ITS keeps one convergence barrier per reconvergence PC and warp. When a
  yield releases waiting lanes, the barrier is given up for all of them.
  Collectives under ITS act on the lanes of the issuing group, exactly as
  under SIMT for structured code.
* MIMD collectives in divergent code evaluate the collective at the lowest
  waiting PC first. For structured code this gives the SIMT result; for
  unstructured code the participants may differ, just as `__shfl_sync`
  requires an explicit mask on real hardware.
* A MIMD thread waiting at a collective polls every cycle (the SM cannot skip
  idle cycles while it waits), so such kernels simulate more slowly.
* Instruction fetch is ideal under every model, so the extra instruction
  bandwidth MIMD would need is not charged.

## Timing model

Warps issue in order, so each instruction is executed functionally at the
moment it issues. Its effects on time are then modelled:

* **SM partitions**: each SM has `schedulers_per_sm` warp schedulers. Warp
  slot `w` belongs to scheduler `w % schedulers_per_sm`. A scheduler issues up
  to `issue_width` instructions per cycle, from different warps.
* **Scheduling policies**: `lrr` (loose round-robin), `gto` (greedy-then-oldest)
  and `two_level` (an active set of `two_level_active` live warps; a warp
  that stalls on memory or waits at a barrier is demoted to the pending pool).
* **Scoreboard**: a warp cannot issue while any source or destination register
  or predicate still has a write in flight (RAW and WAW). `exit` and `membar`
  also wait for the warp's outstanding memory operations.
* **Pipelines** (`alu`, `sfu`, `ldst`): `units` per SM, split among the
  schedulers. A warp instruction occupies a pipeline for
  `warp_size / lanes` cycles (its initiation interval). Its result arrives
  after `latency` cycles. Integer `div`/`rem` take `int_div_latency`; shuffles
  and votes take `shfl_latency`.
* **Global memory**: the active lanes' addresses are **coalesced** into
  `sector_bytes` (32-byte) sectors grouped by 128-byte segment. Each segment
  costs one cycle on the LDST unit, and only the touched sectors move through
  the memory system: the caches are sectored (tags and allocation per 32-byte
  sector), so a strided access pattern really transfers 32 bytes per lane, not
  whole lines. Loads go through the per-SM L1. Stores go to the shared L2 (the
  L1 is write-through, no-write-allocate); the L2 is write-back and
  *write-validate*, so a store allocates its sector without reading DRAM.
  Below the L2 sits the same DRAM controller as the CPU models: banked
  channels with tRCD/tRP/tCAS/tRAS/tRRD/tFAW timing and per-channel
  bandwidth, FR-FCFS-Cap scheduling (row hits are served ahead of an older
  request to another row, at most `frfcfs_cap` times), all-bank refresh
  (`t_refi`, `t_rfc`), read/write turnarounds (`t_wtr`, `t_rtw`), a write
  queue drained in batches, a page policy (`page_policy`: `open`, `closed`
  or `timeout`, the default) and an address mapping (`mapping`: `linear`,
  `bank_hash` or `wide`, the default). The caches model MSHRs,
  hit-on-miss merging, port contention and replacement policies (the same
  `MemSystem` the CPU models use).
* **Memory back-pressure**: each SM has `l1.mshrs` miss registers (one per
  sector in flight). A load whose sector misses the L1 waits in the LDST unit
  until one is free, and a request also waits there for a free port of the
  first cache it uses (the L1 for loads, the L2 for stores and atomics).
  While a request waits, the unit stays busy, so later memory instructions
  of that scheduler cannot issue: those slots are counted as `mem_throttle`.
  An SM therefore never has more than `l1.mshrs` misses in flight, and a
  streaming kernel obeys Little's law: at most `l1.mshrs / L` sectors per
  cycle per SM for a miss latency `L`.
* **Atomics** are read-modify-write operations at the L2. Each one takes
  passes of `atomic_serialize_cycles` at a serialization point: lanes of a
  warp on the same address take one pass each, lanes on distinct addresses of
  a sector share a pass. With `atomic_unit = "sector"` (default) there is one
  point per 32-byte sector, so atomics from all warps and SMs to any address
  of a sector take turns; `atomic_unit = "address"` gives every address its
  own point, so only same-address atomics wait for each other. One contended
  address sustains one atomic per `atomic_serialize_cycles` (default 4).
  For comparison, NVIDIA quotes one same-address atomic per clock for Kepler
  and about one per nine clocks for Fermi; real compilers also aggregate a
  warp's same-address atomics, which this model does not do (write a warp
  reduction, as `warp_shuffle_reduce.simt` does, to see the effect).
* **Shared memory**: accesses are serialized by the worst-case number of
  distinct words that map to the same bank (the conflict degree). Lanes that
  read the same word get a broadcast for free. The banks are one per-SM
  resource that serves one wavefront per cycle: an access of degree `d`
  occupies them for `d` cycles, whichever scheduler issued it, and waits for
  them if another access is in progress. Its latency is
  `shared_latency + d - 1` from the cycle the banks take it. Shared atomics
  add `atomic_serialize_cycles` per extra lane on the same address, both to
  the latency and to the bank occupancy.
* **Occupancy**: blocks per SM is the minimum allowed by warp slots, block
  slots, registers (allocated per thread in multiples of
  `reg_alloc_granularity`) and shared memory. New blocks are dispatched as soon
  as a block retires; they start after `block_launch_latency` cycles. Each SM
  accepts at most `cta_dispatch_per_cycle` new blocks per cycle (default 1),
  and every launch pays a fixed `kernel_launch_latency` (default 200 cycles),
  so a kernel of `B` blocks on `S` SMs takes at least
  `kernel_launch_latency + ceil(B / S)` cycles.
* **Barriers** count warps, not threads: a warp arrives at `bar.sync` when its
  active lanes reach it, so a barrier inside divergent code releases once every
  warp of the block has arrived on some path.
* **Speed**: per-warp and per-SM event caching lets the simulator skip cycles
  in which nothing can change, and SMs without warps are not visited. Their
  statistics are replicated exactly (a test compares every statistic with a
  run that evaluates every warp every cycle), so memory-bound kernels
  simulate quickly. With several host threads (`host_threads`, or
  `simpipe gpu -t N`; 0 chooses automatically), a cycle is simulated in
  parallel only when enough SMs have work in it; results never depend on
  the number of threads.
* **Caches between launches**: every launch starts with cold caches by
  default. Set `warm_caches = true` to keep the cache contents (and DRAM open
  rows) between launches on the same `Gpu`, as when kernels run back to back.

### Statistics (`LaunchStats`)

The statistics include:

* cycles and IPC (whole GPU and per SM)
* achieved vs. theoretical occupancy, with the limiting resource
* SIMD efficiency, branches and divergent branches
* a breakdown of every issue slot: issued, scoreboard, memory, pipeline,
  mem_throttle, barrier, idle, drained
* global transactions and coalescing efficiency of loads and stores
  (atomics are counted separately, as `global_atomic_transactions`, and are
  not part of the coalescing efficiency)
* shared-memory bank conflicts, atomics and barriers
* L1, L2 and DRAM statistics
* an optional per-SM timeline, sampled every `timeline_interval` cycles
* per execution model: thread IPC, issue-slot utilization, a histogram of
  active lanes per issued instruction, the issue-slot breakdown of every
  scheduler (or MIMD core), ITS reconvergences and yields, MIMD collectives
  and coalescing-window merges (see *Execution models* above)

### Presets

| Preset | SMs | warp | max warps/SM | schedulers | L1 / L2 |
|--------|-----|------|--------------|------------|---------|
| `edu-tiny` | 1 | 8 | 32 | 1 | 8 KB / 64 KB |
| `edu-small` | 4 | 32 | 32 | 2 | 32 KB / 512 KB |
| `research-medium` | 16 | 32 | 64 | 4 | 128 KB / 4 MB |
| `research-large` | 80 | 32 | 64 | 4 | 192 KB / 40 MB |

All presets are starting points: `GpuConfig` is plain serde data, so any
field can be changed from Rust, Python, JSON or TOML.

### Known simplifications

* The instruction cache and instruction fetch are ideal: no instruction
  cache misses, fetch bandwidth or branch redirect bubbles.
* There is no constant cache. `ld.param` takes ALU latency, which matches
  real code, where the compiler folds kernel parameters into instruction
  operands from the constant bank; divergent constant-memory accesses are
  not modelled.
* The default execution model is the classic SIMT stack. Independent thread
  scheduling and MIMD execution are available as alternative models (see
  *Execution models* above).
* The interconnect between the SMs and the L2 is not modelled beyond L2 port
  contention. The L2 is a single cache with `ports` accesses per cycle, not
  sliced into memory partitions, so partition camping and crossbar
  contention do not appear. `research-large` has 256 L2 sector ports
  (8 KB per cycle), about 1.6 times an A100's L2 bandwidth.
* The L1 and shared memory are separate structures: there is no unified
  L1/shared carve-out (`research-large` has both a 192 KB L1 and 164 KB of
  shared memory per SM).
* Stores and atomics do not take L1 miss registers; they are limited by the
  L2 ports. A warp's `exit` and `membar` wait for its stores to be
  acknowledged by the L2.
* The DRAM controller returns each request's completion time when the
  request arrives: it books row openings per bank instead of keeping a queue
  (it is checked against a cycle-by-cycle reference controller in the
  tests). Refresh is all-bank, and there are no bank groups (one `t_ccd`).
* There are no register-file bank conflicts or operand collectors, and a
  barrier costs only the issue slots of the `bar.sync` instructions.
* The L1 is write-through and does not invalidate lines on stores. That only
  matters for timing, never for functional results.
* Caches start cold at every launch unless `warm_caches` is set, so results
  are deterministic and reproducible.
* `vote.ballot` returns the low 32 lanes when `warp_size` is 64.

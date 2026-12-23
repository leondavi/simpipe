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
raw float bits. Memory operands are `[rN]`, `[rN+imm]`, `[rN-imm]` or `[imm]`.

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
| `div/rem.T d, a, b` | integer division by 0 gives all ones (div) or `a` (rem) | SFU |
| `neg/abs.T d, a`, `min/max.T d, a, b` | | ALU |
| `and/or/xor d, a, b`, `not d, a` | bitwise | ALU |
| `shl d, a, b`, `shr.{u32,s32} d, a, b` | shifts (logical/arithmetic; shift >= 32 saturates) | ALU |
| `setp.CMP.T pD, a, b` | CMP is `eq ne lt le gt ge`; f32 comparisons with NaN are false except `ne` | ALU |
| `selp.T d, a, b, [!]p` | d = p ? a : b | ALU |
| `rcp/sqrt/rsqrt/sin/cos/ex2/lg2.f32 d, a` | transcendental functions | SFU |
| `cvt[.rni/.rzi/.rmi/.rpi].DT.ST d, a` | convert between types (float to int truncates by default and saturates) | ALU |
| `ld.{global,shared}.T d, [addr]` | load | LDST |
| `st.{global,shared}.T [addr], a` | store | LDST |
| `ld.param d, [i]` | read launch parameter `i` | ALU |
| `atom.{global,shared}.OP.T d, [addr], b [, c]` | OP is `add min max exch cas and or xor`; d = old value; `cas` stores c if old == b | LDST |
| `vote.{any,all}.pred pD, [!]p` | warp-wide OR / AND over the active lanes | ALU |
| `vote.ballot.b32 d, [!]p` | bit mask of active lanes with p true | ALU |
| `shfl.{idx,up,down,xor}.b32 d, a, b` | read `a` from another lane (`idx`: lane b, `up`: lane-b, `down`: lane+b, `xor`: lane^b); an out-of-range or inactive source lane gives the caller's own value | ALU |
| `bra label` | branch (diverges when guarded and lanes disagree) | CTRL |
| `bar.sync [id]` | block-wide barrier (the id is ignored) | CTRL |
| `membar` | wait until this warp's outstanding memory operations are done | CTRL |
| `exit` / `ret` | terminate the executing lanes | CTRL |
| `nop` | | CTRL |

Modifiers that only matter on real hardware (`.lo`, `.rn`, `.approx`,
`.sync`, `.pred`) are accepted and ignored. Every kernel ends with an implicit
`exit`.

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
     8  @p0 bra EVEN                               // reconverge at JOIN (pc 18)
```

Barriers count warps. All live warps of the block must arrive; warps that
have exited do not count, so an early `exit` cannot deadlock a barrier.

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
  Atomics are read-modify-write operations at the L2: same-sector atomics from
  all warps and SMs serialize there at `atomic_serialize_cycles` per operation.
  Below the L2 sits a banked open-page DRAM model (tRCD/tRP/tCAS/tRAS/tRRD/
  tFAW, per-channel bandwidth, a write queue). The caches model MSHRs,
  hit-on-miss merging, port contention and replacement policies (the same
  `MemSystem` the CPU models use).
* **Shared memory**: accesses are serialized by the worst-case number of
  distinct words that map to the same bank. Lanes that read the same word get
  a broadcast for free. Latency is `shared_latency + degree - 1`.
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
  in which nothing can change. Their statistics are replicated exactly, so
  memory-bound kernels simulate quickly.

### Statistics (`LaunchStats`)

The statistics include:

* cycles and IPC (whole GPU and per SM)
* achieved vs. theoretical occupancy, with the limiting resource
* SIMD efficiency, branches and divergent branches
* a breakdown of every issue slot: issued, scoreboard, memory, pipeline,
  barrier, idle, drained
* global transactions and coalescing efficiency (atomics are counted
  separately, as `global_atomic_transactions`)
* shared-memory bank conflicts, atomics and barriers
* L1, L2 and DRAM statistics
* an optional per-SM timeline, sampled every `timeline_interval` cycles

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

* The instruction cache and instruction fetch are ideal, and there is no
  constant cache. Parameters are read with ALU latency.
* There is no independent thread scheduling (Volta-style per-thread PCs). The
  classic SIMT stack is used.
* The interconnect between the SMs and the L2 is not modelled beyond L2 port
  contention. The L2 is a single cache with `ports` accesses per cycle, not
  sliced.
* The L1 is write-through and does not invalidate lines on stores. That only
  matters for timing, never for functional results.
* Caches start cold at every launch, so results are deterministic and
  reproducible.
* `vote.ballot` returns the low 32 lanes when `warp_size` is 64.

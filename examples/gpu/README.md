# simpipe SIMT GPU

> Prefer OpenCL C? See [`opencl/`](opencl/README.md): simpipe compiles OpenCL kernels to SPIR-V with an open-source clang and translates them to SIMT.

This is an open GPU model for research and teaching. It works like
contemporary GPUs (compute units, sub-groups, SIMT execution, local memory,
a cache hierarchy), but it is **not** a model of any specific product: every
parameter is visible, documented here and configurable.

This page is the reference for its instruction set, its synchronization and
memory models and its timing model. If you'd like a guided tour with worked
examples first, start with the
[GPU programming guide](https://leondavi.github.io/simpipe/guide/gpu-simt.html).

simpipe uses vendor-neutral names that OpenCL programmers will recognise:

| simpipe term | Meaning | OpenCL |
|--------------|---------|--------|
| **Compute Unit (CU)** | a processor core of the GPU with its own schedulers, pipelines, registers, local memory and L1 | compute unit |
| **Work-Group (WG)** | the threads of one launch that run on one CU and can share local memory and barriers | work-group |
| **Sub-Group (SG)** | `warp_size` threads that issue one instruction together in lockstep | sub-group |
| **thread** | one instance of the kernel, running in one lane of an SG | work-item |
| **local memory** | per-WG scratchpad memory, banked per CU (`.local` in `.simt`) | `__local` memory |

Here "local memory" follows OpenCL: it is the on-chip memory shared by the
threads of a WG, not per-thread spill memory. The `.simt` syntax uses the
same terms (`.local`, `%sgid`, `%wgid`, `barrier.wait` ...; the older
spellings are still accepted, see *Legacy spellings*). Configuration keys and
statistics fields keep their historical names (`num_sms`, `warp_size`,
`max_blocks_per_sm`, `warp_insts` ...); this page explains each one in the
terms above.

Every kernel in this directory is commented for students:

| File | What it shows |
|------|---------------|
| `vector_add.simt` | indexing, bounds checks, perfectly coalesced loads |
| `saxpy.simt` | a memory-bound kernel, `fma`, f32 parameters |
| `reduce_shared.simt` | local memory, `barrier.wait`, tree reduction, divergence inside a loop |
| `matmul_naive.simt` | 2-D grids, broadcast vs. coalesced loads |
| `matmul_tiled.simt` | local-memory tiling: ~8x fewer global transactions than naive |
| `histogram_atomic.simt` | global atomics and contention |
| `divergence_demo.simt` | branch divergence and automatic reconvergence |
| `sg_shuffle_reduce.simt` | SG shuffles: a reduction without local memory |
| `matmul_matrix_unit.simt` | the matrix unit (`tmac`) with f16 inputs, vector loads and stores: about 10x faster than `matmul_tiled` |
| `message_passing.simt` | the relaxed memory model: a stale read without a fence, the right value with one |
| `barrier_imbalance.simt` | what a WG barrier costs, and load imbalance between the SGs of a WG |
| `grid_reduce.simt` | WG collectives (`wgreduce`) and a grid-wide barrier (`grid.sync`): a whole reduction in one cooperative launch |

Larger programs: [`opencl/suite/`](opencl/suite/README.md) has nine
benchmark kernels written for simpipe, and [`thirdparty/`](thirdparty/README.md)
eleven from open-source GPU benchmark suites (Rodinia, SHOC, Parboil, the
Khronos OpenCL SDK), each with a launch plan in [`plans/`](plans) and a
verified result.

## Quick start

From the command line, run a kernel with its grid, WG size and parameters
(the buffers bind to the buffer parameters and the scalars to the others,
each in the order given):

```bash
simpipe gpu examples/gpu/vector_add.simt --grid 4 --block 256 \
    --buffer f32:1024:iota --buffer f32:1024:ones --buffer f32:1024:zero --scalar 1024
```

Add `--listing` to see the reconvergence points, `--profile` for the
per-instruction profile and the roofline, `--model all` to compare the
execution models. From Python:

```python
from simpipe import gpu

dev = gpu.Device("edu-small")
k = gpu.Kernel.from_file("examples/gpu/vector_add.simt")
a = dev.array([float(i) for i in range(1024)], "f32")
b = dev.array([1.0] * 1024, "f32")
c = dev.zeros(1024, "f32")
stats = dev.launch(k, grid=4, block=256, args=[a, b, c, 1024])
print(stats.cycles, c.read(4))
```

And from Rust:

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

* A **kernel** runs on a **grid** of **WGs** (up to 3-D each). A WG runs on
  one CU and is split into **SGs** of `warp_size` threads (default 32).
* An SG executes one instruction at a time for all of its **active lanes**.
  When lanes disagree on a branch, the SG runs both paths one after the
  other with lanes masked off. It continues with all lanes once the paths meet
  (see *Reconvergence*).

### Registers

| Name | Description |
|------|-------------|
| `r0` .. `r254` | 32-bit general registers, private to each thread. A kernel's register count is its highest register + 1 (or `.reg N`); it limits occupancy. The presets allow 255 registers per thread (`max_regs_per_thread`), so `r254` is the highest usable register; the ISA names go up to `r255`, which needs `max_regs_per_thread = 256`. |
| `p0` .. `p7` | 1-bit predicates, private to each thread. |
| `%lid.{x,y,z}` | thread index within the WG |
| `%wgsize.{x,y,z}` | WG dimensions |
| `%wgid.{x,y,z}` | WG index within the grid |
| `%nwg.{x,y,z}` | grid dimensions, in WGs |
| `%gid.{x,y,z}` | global index, `%wgid * %wgsize + %lid` (wrapping at 32 bits); read with one `mov` like the others, it saves the three `mov`s and the `mad` of the usual idiom |
| `%lane` | lane within the SG |
| `%sgid` | SG slot on the CU |
| `%cuid` | CU index |
| `%sgsize` | threads per SG (the SG size) |
| `%clock` | current cycle (low 32 bits) |

Registers hold raw 32-bit values. The instruction type says how to interpret
them: `.u32`, `.s32`, `.f32` (IEEE single) or `.b32` (untyped). Memory
accesses can also use `.u8 .s8 .u16 .s16`, which are zero- or sign-extended
on load. When the type is omitted it is `.u32`.

### Syntax

```
.kernel name          // starts a kernel; a file may contain several
.local 2048           // static local memory per WG, in bytes
.reg 32               // optional: reserve registers per thread
label:
    @p0  add.s32 r1, r2, 5      // guarded: only lanes with p0 true execute
    @!p1 bra label              // negated guard
// comment      # comment
```

Immediates can be decimal, `0x` hex or `0b` binary. Float immediates
(`1.5`, `2e-3`, `inf`) are accepted for `.f32` instructions. `0fXXXXXXXX` gives
raw float bits. For `.f16x2` and `.bf16x2` a number is rounded to the 16-bit
format and put in both elements (`mov.f16x2 r1, 1.5`); a `0x` immediate is the
bit pattern. Memory operands are `[rN]`, `[rN+imm]`, `[rN-imm]` or `[imm]`;
the offset must fit in 32 bits and the address wraps around 32 bits.
Vector operands name consecutive registers: `{r4, r5, r6, r7}` or `{r4..r7}`
(a single register is a one-element vector).

The assembler is strict, so that mistakes surface early. A type or modifier
that an instruction does not support (for example `add.u64`, `add.f16` or
`ld.global.v8.f32`) is an error that names the line, the token and what the
instruction accepts. A few modifiers common in other GPU assembly languages
are accepted everywhere and **ignored on purpose**, because they do not
change results in this model: `.rn .approx .nc .ca .cg` (and the legacy
no-ops `.lo .sync .pred .uni`, which listings leave out).
(Under the relaxed memory model `.cg` on a global load means "read at the
L2"; see *Memory model*.)

`mad.f32` is a fused multiply-add (one rounding), like `fma.f32`. `cvt`
takes an optional rounding modifier: `.rzi` (toward zero), `.rni` (nearest,
ties to even), `.rmi` (toward -inf) and `.rpi` (toward +inf). Without one,
float-to-int conversion truncates and float-to-float conversion is exact.

### Parameters

A launch passes a list of 32-bit words. `ld.arg rD, [i]` reads word `i`.
Device pointers are passed as words (`addr as u32`) and floats as their bit
patterns (`x.to_bits()`).

### Memory spaces

* **global**: 32-bit device addresses returned by `Gpu::alloc`. Every access is
  checked: an access outside a live allocation, or a misaligned one, stops the
  launch with an error that names the kernel line, WG and thread.
  Allocations are separated by 256 unmapped guard bytes, so an access just
  past the end of one buffer is reported instead of landing in the next.
* **local** (local memory): per-WG scratchpad, addresses `0 .. .local`.
  Organised in `shared_banks` banks of `shared_bank_bytes` bytes.
* **arg**: read-only launch arguments (`ld.arg`).

### Instructions

| Instruction | Semantics | Unit |
|-------------|-----------|------|
| `mov.T d, a` | d = a (register, immediate or special register) | ALU |
| `add/sub/mul.T d, a, b` | arithmetic (`.u32/.s32` wrap around, `.f32` IEEE) | ALU |
| `mul.hi.{u32,s32} d, a, b` | high 32 bits of the 64-bit product | ALU |
| `mad.T d, a, b, c` | d = a*b + c (`mad` for integers) | ALU |
| `fma.f32 d, a, b, c` | fused multiply-add, single rounding | ALU |
| `div/rem.T d, a, b` | integer division by 0 gives all ones (div) or `a` (rem); `INT_MIN / -1` wraps to `INT_MIN` (rem 0) | SFU |
| `neg/abs.T d, a`, `min/max.T d, a, b` | | ALU |
| `and/or/xor d, a, b`, `not d, a` | bitwise | ALU |
| `shl d, a, b`, `shr.{u32,s32} d, a, b` | shifts (logical/arithmetic; a shift of 32 or more gives 0, or all sign bits for `shr.s32`) | ALU |
| `cmp.CMP.T pD, a, b` | CMP is `eq ne lt le gt ge`; f32 comparisons with NaN are false except `ne`. For `.f32` only: the unordered `equ neu ltu leu gtu geu` (true when an operand is NaN), `num` (neither is NaN) and `nan` (either is) | ALU |
| `sel.T d, a, b, [!]p` | d = p ? a : b | ALU |
| `rcp/sqrt/rsqrt/sin/cos/exp2/log2.f32 d, a` | transcendental functions (see *Floating point*) | SFU |
| `cvt[.rni/.rzi/.rmi/.rpi].DT.ST d, a` | convert between types (float to int truncates by default and saturates) | ALU |
| `ld.{global,local}.T d, [addr]` | load | LDST |
| `st.{global,local}.T [addr], a` | store | LDST |
| `ld/st.{global,local}.{v2,v4}.T {regs}, [addr]` | vector load / store of 2 or 4 consecutive 32-bit registers (`T` is a 32-bit type); the address must be aligned to the access size | LDST |
| `ld.arg d, [i]` | read launch argument `i` | ALU |
| `atom.{global,local}.OP.T d, [addr], b [, c]` | OP is `add min max exch cas and or xor`; d = old value; `cas` stores c if old == b | LDST |
| `atom.noret.{global,local}.OP.T [addr], b` | reduction to memory: the atomic `OP` (`add min max and or xor`) without a result, so the SG does not wait for it | LDST |
| `sgvote.{any,all} pD, [!]p` | SG-wide OR / AND over the active lanes | ALU |
| `sgvote.ballot.b32 d, [!]p` | bit mask of active lanes with p true | ALU |
| `sgshuffle.{idx,up,down,xor}.b32 d, a, b [, w]` | read `a` from another lane (`idx`: lane b modulo the SG size, `up`: lane-b, `down`: lane+b, `xor`: lane^b); an out-of-range (`up`/`down`/`xor`) or inactive source lane gives the caller's own value. With `w` (a power of two) the SG is split into segments of `w` lanes: sources outside the lane's segment are out of range and `idx` reads lane `b mod w` of the segment | ALU |
| `sgreduce.{add,min,max}.T d, a` | SG-wide reduction of `a` over the active lanes, the result in every active lane (`.u32 .s32 .f32`; f32 sums are taken in lane order) | ALU |
| `sgscan[.excl].{add,min,max}.T d, a` | prefix scan over the active lanes in lane order, inclusive (default) or exclusive (the first lane gets 0, the type's largest value for min, smallest for max) | ALU |
| `popcount/clz/bitrev.b32 d, a` | population count, count of leading zeros, bit reverse | ALU |
| `bfe.{u32,s32} d, a, pos, len` | bit-field extract: `len` bits of `a` from bit `pos`, zero- or sign-extended (`pos` and `len` use their low 8 bits; the field is clipped at bit 31; a field starting past bit 31 gives 0, or the sign of `a` for `.s32`) | ALU |
| `bfi.b32 d, a, b, pos, len` | bit-field insert: `b` with bits `pos..pos+len` replaced by the low bits of `a` | ALU |
| `perm.b32 d, a, b, sel` | byte permute: result byte i is byte `sel[4i+2:4i]` of the 8 bytes `{b, a}` (a is bytes 0-3), or zero when `sel` bit `4i+3` is set | ALU |
| `dot4.{s32.s8,u32.u8} d, a, b, c` | d = c + the four products of corresponding bytes of a and b (wrapping 32-bit) | ALU |
| `add/sub/mul/min/max/neg/abs.{f16x2,bf16x2}`, `fma.{f16x2,bf16x2} d, a, b, c` | element-wise on two packed 16-bit floats (see *16-bit floating point*) | ALU |
| `cvt.f32.{f16,bf16} d, a` / `cvt[.rn/.rz/.rm/.rp].{f16,bf16}.f32 d, a` / `cvt.rn.{f16x2,bf16x2}.f32 d, a, b` | widen element 0 to f32 (exact), narrow f32 with rounding, or pack two f32 (a into element 0) | ALU |
| `tmac.SHAPE.ACC.IN D, A, B, C` | SG-wide tile multiply-accumulate D = A x B + C on the matrix unit (see *The matrix unit*) | MATRIX |
| `bra label` | branch (diverges when guarded and lanes disagree) | CTRL |
| `barrier.wait[.SCOPE] [id [, n]]` | WG barrier `id` (0..15, default 0). Without `n` every live SG of the WG takes part; with `n` threads (a multiple of the SG size) the barrier releases when `n / SG size` SGs have arrived. With a scope (`.wg`, `.dev`, `.sys`) it is also a memory fence: it completes only once the global memory operations the arriving SGs issued before arriving have completed (see *Synchronization* and *Barrier timing*) | CTRL |
| `barrier.arrive[.SCOPE] id [, n]` | arrive at barrier `id` without waiting (producer side of a producer/consumer pair); with a scope its earlier accesses are part of the barrier's fence | CTRL |
| `fence[.ORDER][.SCOPE]` | memory fence: wait until this SG's outstanding memory operations are done; under the relaxed memory model an acquire beyond the CU also invalidates the CU's L1 (see *Synchronization*) | CTRL |
| `wgreduce.{add,min,max}.T d, a` | WG-wide reduction over the active lanes of every SG of the WG, the result in every contributing lane (`.u32 .s32 .f32`); the SG waits for the WG as at `barrier.wait` | CTRL |
| `wgscan[.excl].{add,min,max}.T d, a` | WG-wide prefix scan in work-item order (linear local id), inclusive or exclusive | CTRL |
| `wgbcast.b32 d, a, id` | every contributing lane receives `a` of the work-item with linear local id `id` | CTRL |
| `grid.sync` | grid-wide barrier of a cooperative launch | CTRL |
| `exit` / `ret` | terminate the executing lanes | CTRL |
| `nop` | | CTRL |

Memory orderings (`ORDER`) are `.relaxed .acquire .release .acq_rel .sc` and
scopes (`SCOPE`) `.sg .wg .dev .sys`. `atom` takes both (default relaxed, device scope),
`atom.noret` takes `.relaxed` or `.release`, `ld.global.acquire` and
`st.global.release` take a scope (default `.dev`), and `fence` without an
ordering is `.sc` at the device scope. Barriers cannot be guarded: every SG
that reaches one takes part, whatever its predicate, so a guard is an
assembly error (branch around the barrier instead).

Every kernel ends with an implicit `exit`.

### Legacy spellings

The ISA is simpipe's own. Its first releases spelled some names after an
existing GPU virtual assembly language; the names on this page replaced them
in v0.1.8. The older spellings stay accepted with no warning (until a
documented major version), assemble to exactly the same program, and listings,
the profile and error messages show the primary names:

| Legacy | Primary |
|--------|---------|
| `%tid %ntid %ctaid %nctaid` | `%lid %wgsize %wgid %nwg` |
| `%laneid %warpid %warpsize %smid` | `%lane %sgid %sgsize %cuid` |
| `setp`, `selp` | `cmp`, `sel` |
| `mad.lo`, `mul.lo` | `mad`, `mul` |
| `ld.param`, `.param` | `ld.arg`, `.arg` |
| `.shared` (state space and directive) | `.local` |
| `bar.sync` (or `bar`), `bar.arrive` | `barrier.wait`, `barrier.arrive` |
| `membar` | `fence` |
| `red` | `atom.noret` |
| `vote`, `shfl` (mode `.bfly`) | `sgvote`, `sgshuffle` (mode `.xor`) |
| `ex2`, `lg2`, `popc`, `brev` | `exp2`, `log2`, `popcount`, `bitrev` |
| scopes `.cta`, `.gl` | `.wg`, `.dev` |
| `.sync`, `.pred`, `.uni` (and `.lo`) | no effect; left out of listings |

The new names follow two rules: the ISA's own terms (WG, SG, CU, local
memory) and descriptive words where the old name was an abbreviation of
another language (`cmp`, `sel`, `fence`, `popcount`). Generic names stay:
the arithmetic, `cvt` and its IEEE rounding suffixes, `fma`, the type
suffixes, `bra`, `atom`, the cache hints, and simpipe's own `sgreduce`,
`wgreduce`, `dot4`, `tmac`, `xop`, `grid.sync` and `.params`.

### Floating point

`.f32` arithmetic is IEEE single precision with round-to-nearest-even and
no flush of denormals. Results are bit-identical on every host:

* `add sub mul div sqrt rcp fma mad` are correctly rounded (`rcp` is
  `1 / a`, `rsqrt` is `1 / sqrt(a)`, two roundings).
* `sin cos exp2 log2` use a portable implementation (a Rust port of musl's
  libm, not the host's), accurate to within 1 ulp.
* Every operation that produces a NaN returns the canonical NaN
  `0x7fffffff`, as many GPUs do. `neg` and `abs` only change the sign
  bit, also of a NaN.
* `min`/`max` return the other operand when one is NaN and treat -0 as
  smaller than +0.

### 16-bit floating point

`.f16` is IEEE 754 binary16 (5 exponent and 10 fraction bits) and `.bf16`
is bfloat16 (8 exponent and 7 fraction bits, the upper half of an f32).
In memory they take 2 bytes (`ld.global.f16` loads the bits zero-extended,
`st.global.f16` stores the low half). Arithmetic works on *packed* registers,
`.f16x2` and `.bf16x2`: element 0 in bits 0..15, element 1 in bits 16..31, and
every operation acts on both elements.

Every operation is correctly rounded (round to nearest, ties to even): the
result is the exact result rounded once to the 16-bit format, `fma` included
(a single rounding of `a * b + c`). Subnormals are kept, NaN results are the
canonical NaN `0x7fff`, and `min`/`max` follow the f32 rules. Narrowing
conversions from f32 take a rounding modifier (`.rn` default, `.rz`, `.rm`,
`.rp`); overflow gives infinity, or the largest finite value when the mode
rounds toward zero. Widening to f32 is exact. The tests check every rounding
against independent integer arithmetic.

### The matrix unit

Each CU has `matrix.units` matrix units (by default one per scheduler
partition, split among the schedulers like the other pipelines). They
execute `tmac` (tile multiply-accumulate), which one SG issues as a whole:

```
tmac.m16n16k16.f32.f16 {r16..r23}, {r24..r27}, {r28..r31}, {r16..r23}
     shape      acc in   D           A           B           C
```

`D = A x B + C` for an M x K tile A, a K x N tile B and M x N tiles C and D.
Shapes are `m8n8k8` and `m16n16k16`; the type pairs are `.f32.f16` and
`.f32.bf16` (f32 accumulation) and `.s32.s8` and `.s32.u8` (32-bit integer
accumulation). Every lane of the SG must be active (a WG size that is a
multiple of the SG size, no divergence). Accumulation is defined exactly:
for each element, starting from C, the K products are added in order of k
with one f32 fused multiply-add each (or wrapping integer arithmetic), so
results are bit-exact and reproducible.

**Fragment layout.** A tile lives in the registers of the SG as a
*fragment*. Take the tile's elements in row-major order and pack them into
32-bit words (two 16-bit or four 8-bit inputs per word, element 0 in the low
bits; one 32-bit accumulator per word). With `W` words and an SG of `S`
lanes, each lane holds `R = ceil(W / S)` consecutive words, in `R`
consecutive registers: word `w` is in lane `w / R`, register `base + w % R`.
The fragment is the tile's row-major memory image, cut into `S` equal pieces:

```
 A: 16 x 16 f16 tile = 128 words, SG of 32 lanes -> R = 4 registers per lane

            columns 0..7        columns 8..15
          +-----------------+-----------------+
  row  0  | lane  0 r0..r3  | lane  1 r0..r3  |
  row  1  | lane  2         | lane  3         |
  row  2  | lane  4         | lane  5         |
   ...    |       ...       |       ...       |
  row 15  | lane 30         | lane 31         |
          +-----------------+-----------------+
  each cell: 8 f16 values = 4 words = one 16-byte vector load

 C, D: 16 x 16 f32 = 256 words -> R = 8: lane L holds row L/2,
       columns (L%2)*8 .. +7, one f32 per register
```

| Fragment registers per lane | SG 8 | SG 32 | SG 64 |
|------------------------------|------|-------|-------|
| `m8n8k8` A or B, f16/bf16 (32 words) | 4 | 1 | 1 (lanes 32..63 hold nothing) |
| `m8n8k8` A or B, 8-bit (16 words) | 2 | 1 | 1 |
| `m8n8k8` C or D (64 words) | 8 | 2 | 1 |
| `m16n16k16` A or B, f16/bf16 (128 words) | 16 | 4 | 2 |
| `m16n16k16` A or B, 8-bit (64 words) | 8 | 2 | 1 |
| `m16n16k16` C or D (256 words) | 32 | 8 | 4 |

The register counts depend on the SG size, so a launch checks every `tmac`
against the configured `warp_size` and reports the expected count.
`matmul_matrix_unit.simt` loads each fragment with one `ld.global.v4` per
lane, straight from row-major matrices.

**Timing.** A tile occupies a matrix unit for `ceil(M*N*K / rate)` cycles,
with `rate = matrix.macs_per_cycle` for 16-bit inputs and
`matrix.int8_macs_per_cycle` for 8-bit ones; D is ready `matrix.latency`
cycles after that. The scoreboard tracks every register of the fragments, so
an SG waits for its A, B and C registers before issuing and for D before
using it; independent `tmac`s of one SG issue back to back at the unit's
rate. `tmac` is not available under `exec_model = "mimd"`.

### Reconvergence

The assembler builds the control-flow graph and computes the **immediate
post-dominator** of every guarded branch: the first instruction that every
path from the branch must pass through (lanes that take a guarded `exit`, or
a branch to an `exit`, leave the SG and do not count). When an SG diverges,
the hardware **SIMT stack** pushes one entry per path. Each entry holds a
PC, the lanes on that path and the reconvergence PC. The SG executes the paths in turn and
pops an entry when it reaches the reconvergence PC. Real compilers make the
same analysis when they insert their reconvergence markers.
`Kernel::disasm()` prints each branch's reconvergence point:

```
     8  @p0 bra EVEN                                // reconverge at JOIN (pc 26)
```

Barriers count SGs. All live SGs of the WG must arrive; SGs that have
exited do not count, so an early `exit` cannot deadlock a barrier.

### Synchronization

Threads cooperate through barriers, fences, collectives and atomics. This
section defines exactly what each one guarantees and what it waits for; the
next one, *Barrier timing*, says what it costs.

**Named barriers.** Each WG has barriers 0 to 15. A phase of a barrier ends
when the SGs it waits for have arrived (every live SG, or `n / SG size` SGs
with a thread count); then it starts over. Every arrival in one phase must
give the same thread count, and an SG arrives at most once per phase (a
second `barrier.arrive` before the barrier completed is an error that names the
SG). Under `exec_model = "mimd"` every thread is its own SG, so barriers
count threads. A thread count must be a multiple of the SG size (the
logical one under MIMD) and at most the WG size under every model.

**Divergent barriers.** What a barrier inside divergent code does depends on
the execution model. simpipe defines each case exactly:

| Model | A `barrier.wait` reached by some lanes of an SG |
|---|---|
| `simt` | The SG arrives when its first path reaches a `barrier.wait`; all of its lanes wait. Its other path's `barrier.wait` is a second arrival, in the next phase. An if/else with a barrier on each side therefore takes two phases. |
| `its` | Lanes that reach a `barrier.wait` wait there; the SG arrives once all of its live lanes wait at barrier `id`, at the same instruction or at different ones: the if/else takes one phase. Lanes waiting at different barrier ids, or mixing `barrier.arrive` and `barrier.wait` in one phase, are an error. A `barrier.arrive` counts the SG once all of its live lanes have executed it. |
| `mimd` | Every thread arrives on its own: one phase, as in OpenCL. |

**Fences, orderings and scopes.** A fence, an ordering on a load, store or
atomic, and a barrier with a fence all act at a *scope*: the set of threads
that must see the effect. A narrower scope is cheaper, because it has less
to wait for or invalidate. The scopes are the SG (`.sg`), the WG (`.wg`,
whose SGs share a CU and its L1), the device (`.dev`) and the system
(`.sys`, the device and the host). Under the default `coherent` memory model every access takes
effect at issue, so all of these are functionally no-ops; they still cost
what they wait for. Under the relaxed model they decide what other CUs see:

| Instruction | Waits for the SG's earlier accesses | Under `relaxed` |
|---|---|---|
| `fence.sg` (any ordering) | no | nothing to do: an SG sees its own accesses in order |
| `fence.wg`, `fence.wg` | yes | nothing more: the WG's SGs share the CU's L1 and see each other's stores at once |
| `fence.release.dev` | yes | the SG's stores have reached the L2: visible to every CU |
| `fence.acquire.dev`, `.acq_rel`, `.sc`, plain `fence`, `fence.dev`, `.sys` | yes | also invalidates the CU's L1, so later loads read the current data at the L2 |
| `ld.global.acquire[.dev]` | no (it is a load) | reads at the L2, then invalidates the L1 |
| `ld.global.acquire.wg` | no | an ordinary L1 load (WG scope needs no more) |
| `st.global.release[.dev]` | yes (relaxed only) | the store follows the SG's earlier accesses to the L2 |
| `st.global.release.wg` | no | WG scope needs no wait |
| `atom`/`atom.noret` with `.release`/`.acq_rel`/`.sc` beyond the WG | yes (relaxed only) | as `st.global.release` |
| `atom` with `.acquire`/`.acq_rel`/`.sc` beyond the WG | no | invalidates the L1 after it |
| `barrier.wait.wg` | yes: the barrier completes once they have (see *Barrier timing*) | nothing more |
| `barrier.wait.dev`, `.sys` | yes: the barrier completes once they have | invalidates the CU's L1 when the barrier releases |
| `grid.sync` | yes, before arriving | invalidates every CU's L1 when the grid continues |

Atomics are always performed at the L2 (their scope only decides what their
ordering reaches), and `.sc` orders like `.acq_rel`: the L2 already gives
all atomics one order. A plain `barrier.wait` orders local memory, and, between
the SGs of its WG, global memory too (they share the CU's L1), without
waiting for outstanding accesses.

**WG collectives.** `wgreduce`, `wgscan` and `wgbcast` replace a common
pattern (SG collectives, a round trip through local memory and a barrier)
with one instruction that computes the same result. Every lane that
executes one records its value under its linear local id, and the SG waits,
as at `barrier.wait` (also under ITS and MIMD). When every live SG of the WG has
arrived, the results are computed in two levels: each logical SG in lane
order, then the SG partials in SG order. Floating-point results are
therefore reproducible and equal those of that composition. Lanes that
exited, diverged or have a false guard do not
contribute and receive nothing; the WG size need not be a multiple of the SG
size. An exclusive scan gives the first contributing work-item the identity
(0, the type's largest value for min, smallest for max). `wgbcast` reading a
work-item that did not execute it, or outside the WG, is an error. The
results are ready

    2 * shared_latency + shfl_latency * (log2(SG size) + log2(SGs per WG))

cycles after the last SG arrived (logarithms rounded up, at least 1): an SG
step, the partials through local memory, a step over the partials and the
result read back. `wg_collectives` counts them (one per WG and collective).
SGs reaching different collectives are an error, under every model. That
includes lanes of one SG that reach a collective after other lanes of the
SG took part in a different one without them (a collective in divergent
code, such as one on each side of an if/else, or one inside an if followed
by another after it): under ITS and MIMD the lanes that took part still wait
at theirs, and SIMT, which would complete one collective per path, rejects
the same programs. A collective that only some lanes reach is fine when the
others exit or reach no other collective.

**Grid barrier.** `grid.sync` synchronizes every WG of a *cooperative*
launch (`Gpu::launch_cooperative`, `simpipe gpu --cooperative`,
`Device.launch(..., cooperative=True)`), in which every WG is resident at
once; a grid larger than the device holds is rejected, and a kernel with
`grid.sync` cannot be launched otherwise. An SG that reaches it waits for its
own outstanding accesses (a device-scope release). When every live SG of its
WG has arrived, the WG increments an arrival counter at the L2, which serves
one arrival every `atomic_serialize_cycles` (arrival order, CU order within a
cycle):

    served = max(arrival + L, previous served) + atomic_serialize_cycles
    L = l1.hit_latency + 2 * xbar.latency + l2.hit_latency

Once the last live WG has been served every WG observes the count (an L2
read) and continues at `last served + L`; under the relaxed memory model
every CU's L1 is invalidated then (a device-scope acquire). WGs that exited
do not count. `grid_syncs` counts completed grid barriers.
`grid_reduce.simt` is a whole reduction in one launch.

**Deadlocks.** A real GPU would hang; simpipe explains. When no SG can make
progress, the error names every WG with waiting SGs: what each group of SGs
waits at (barrier id and line, WG collective, grid barrier), how many SGs the barrier waits for and how many
arrived, which SGs passed with `barrier.arrive`, and which SGs are not at a
barrier. A launch that exceeds `max_cycles` with SGs waiting (for example
while another SG spins) lists them too.

### Barrier timing

Each WG has 16 barriers. An *instance* of barrier `id` collects arrivals:
an SG arrives when it issues `barrier.wait id` (and waits) or `barrier.arrive id`
(and runs on). The instance completes at cycle `t`, when the last SG it
waits for arrives, or when an SG exits and leaves only arrived SGs behind.
The SGs waiting at it resume at

```
resume = max(t, drain) + 1 + barrier.release_latency
```

* `drain` counts only for a barrier with a fence (`barrier.wait.wg`, `.dev`,
  `.sys`, and `barrier.arrive` with a scope): the cycle at which every global
  memory operation that the arriving SGs issued before they arrived has
  completed (stores acknowledged by the L2, loads returned). It is exactly
  when a `fence` after those operations could issue, so the release is as
  late as if every SG had fenced before arriving; but the SGs arrive at
  once, a fenced `barrier.arrive` does not wait, and the wait is reported as the
  barrier's fence drain. Local memory needs no fence: the SGs of a CU see
  its accesses in order.
* `barrier.release_latency` (default 0) models the barrier unit's release
  signal; it is added once per instance. With the defaults an SG resumes the
  cycle after the last arrival, as in earlier versions.
* While it waits, an SG is not a candidate for issue: a scheduler's unused
  slots are charged to `barrier` only when every SG it could have issued from
  waits at a barrier (another stall reason of any candidate takes
  precedence). Those slots are attributed to the first barrier-waiting SG in
  the scheduler's order and to the PC of its barrier.
* Under SIMT an SG arrives when its active lanes issue the barrier; under ITS
  when the last of its live lanes reaches it (lanes that pass a `barrier.arrive`
  on different paths make one arrival); under MIMD every thread is a
  one-lane SG and arrives on its own, so the counts are thread counts.
* WG collectives and the grid barrier are timed the same way: their SGs
  wait at them (as at `barrier.wait`), leave the ready pool, and resume
  `barrier.release_latency` cycles after the cycle following the completion
  (for the grid barrier, the WG's release; the collective's results are
  ready `2 * shared_latency + ...` after the last arrival as described
  above). `grid.sync` keeps its own fence: an SG waits for its earlier
  accesses before arriving.

`LaunchStats::barrier` reports the instances, the arrivals at `barrier.wait`
and `barrier.arrive`, the *arrival skew* of each instance (cycles from the first
to the last arrival: mean, maximum and total), the release latency added
(`release_latency * (executed + sync_releases)`, where `sync_releases`
counts collectives and WG releases at the grid barrier) and the fence
drain, and the SG-cycles spent waiting (from the cycle after an SG's
arrival to the cycle before it resumes), in total, by SG index in the WG
(`wait_by_sg`) and per barrier id; the SG wait includes the collectives and
the grid barrier. `slots_by_sg` splits the `barrier` issue slots by SG
index. In the per-instruction profile, `barrier_wait` gives the
SG-cycles at each barrier PC and `stalls.barrier` its issue slots (they sum
exactly to the issue-slot breakdown). Timeline samples carry
`barrier_warps`, the average number of SGs at a barrier in the window.
`LaunchRun::barrier_waits` lists the SGs waiting at a barrier during a
stepped launch. `simpipe gpu` prints a `barriers` summary line, and
`--profile` adds the barrier section with a table of the barrier
instructions. The arrival skew, `executed` and `by_id` cover the named
barriers; collectives and the grid barrier are counted in `wg_collectives`
and `grid_syncs`.

## Execution models: SIMT, ITS and MIMD

GPUs trade flexibility for efficiency by issuing one instruction for many
threads at once. How much flexibility is that worth? simpipe lets you move
along that spectrum with one setting, `exec_model`, and run the *same*
kernel (hand-written or OpenCL) under each model. The results in memory are identical; the timing and the statistics
show what each design costs.

```text
              one instruction issues for ...         divergence             memory requests
simt   (default)  all active lanes of an SG       paths run one after      coalesced per SG
                  (one PC per SG)                 the other (SIMT stack)   instruction
its               the lanes of an SG that share   paths interleave,        coalesced per group
                  a PC (one PC per thread)        reconverge at barriers
mimd              one thread (one PC per thread,  free: each thread runs   one per thread
                  on its own core slot)           only its own path        (optional window)
```

### simt: lockstep SGs

This is the model described above. An SG has one PC and an active mask;
a divergent branch pushes both paths on the reconvergence stack and the SG
executes them one after the other, then pops back to the full mask at the
immediate post-dominator.

```text
lanes 0-31   ████████ if ████████████████████ join ████████
taken (16)            ████████                   (waits)
not taken (16)                  ████████████     (waits)
                      ^ divergent: SIMD efficiency 50% until join
```

### its: independent thread scheduling

`exec_model = "its"` models independent thread scheduling, as found in
recent GPUs. Every lane has its own PC. At each issue opportunity the
scheduler groups the lanes of an SG by PC and issues one group, the oldest
ready one first, so divergent paths **interleave** instead of running back
to back.

Reconvergence uses **convergence barriers** instead of a stack. A divergent
branch registers a barrier at its reconvergence point for the lanes that
took it; this is where a compiler would put explicit reconvergence
instructions. A lane that reaches the barrier waits until every live
participant has arrived, then they continue together. Lanes that happen to
reach the same PC also issue together.

```text
SG PCs:     lane 0..15 -> pc 12   lane 16..31 -> pc 20
issue:      [0-15]@12  [16-31]@20  [0-15]@13  [16-31]@21 ...   (interleaved)
join (pc 30): convergence barrier {0..31}: first arrivals wait, last arrival releases
```

Waiting at a convergence barrier must not block an SG forever. In an
intra-SG spin lock, the lane holding the lock waits at the barrier while
the other lanes spin, waiting for the lock. Under SIMT that kernel never
finishes: the spinning lanes are on top of the stack, so the holder never
runs again (set `max_cycles` to stop such a launch).

Under ITS, the waiting lanes are released to continue on their own when the
running lanes spin. This release is a *yield*, counted in `its_yields`. The
running lanes count as spinning when they take `its.yield_backedges`
backward branches (default 2) of a loop whose exit depends on a value it
reads from memory (`ld.global`, `ld.local` or an atomic), with the loop's
*watched* state unchanged from one iteration to the next, while other lanes
wait and no lane arrives at a convergence barrier in between. The watched
state is what can end the loop: the
predicates of its branches and exits, the registers they are computed from
within the loop (address registers included), and the results of its loads
and atomics. The lock holder then leaves the critical section and the lock
passes on: it waits for at most `yield_backedges` iterations of the
spinning lanes, whatever their loop costs. A register the exit does not
depend on is not watched, so a spin that also counts its attempts is still
a spin. A loop whose watched state keeps changing (a poll whose exit also
tests a timeout counter, a walk down a list) is released after
`its.drift_backedges` back edges (default 64).

Ordinary loops never yield. Running lanes can only wait for the waiting
ones through memory, so a loop whose exit does not depend on memory (one
that computes in registers, or a loop over a counter whose body loads
data) has its trip count set when it starts and ends on its own: it never
yields, and its lanes reconverge at its exit as under SIMT, issuing the
same SG instructions, however far apart they leave. A loop whose exit
depends on memory and whose lanes leave at different iterations
reconverges the same way unless its running lanes take
`its.drift_backedges` back edges after the last lane left. The price of a
yield is that the lanes released no longer reconverge at that barrier.

SG collectives (`sgshuffle`, `sgvote`, `sgreduce`, `sgscan`) wait for the SG
under ITS as they do under MIMD: lanes that reach one issue it only once
every other live lane of the SG waits (at a collective, a convergence
barrier or `barrier.wait`) or has exited, so lanes released by a yield meet
the others at the collective again and it combines the same lanes as under
SIMT.

`barrier.wait` counts threads under ITS: an SG arrives once all of its live
lanes wait at a barrier. The scoreboard stays per SG, so interleaved
groups wait for each other's in-flight registers, as on real hardware.

### mimd: an array of scalar cores

`exec_model = "mimd"` turns every CU into an array of simple in-order cores:

```text
CU ┌─ core 0 ─ threads 0, 32, 64, ...  (threads_per_core contexts, one issue slot)
   ├─ core 1 ─ threads 1, 33, 65, ...
   │   ...                                  shared: scalar ALU/SFU/LDST units,
   └─ core N-1                              L1, local memory, barrier unit
```

* `mimd.cores_per_sm` cores (default 0 = one per ALU lane, `alu.units * alu.lanes`)
  each issue `issue_width` instructions per cycle, from different threads;
* each core holds `mimd.threads_per_core` hardware thread contexts (default
  0 = the SIMT thread capacity of the CU spread over the cores) and picks one
  with `mimd.thread_policy`: `rr` (fine-grained round robin) or `gto`
  (switch on stall);
* every SIMD lane of a pipeline becomes a scalar unit, so the CU's
  arithmetic throughput is unchanged. Units are split among the cores when
  there are at least as many units as cores, otherwise they are shared in
  round robin: each cycle the cores are visited starting after the last core
  that was granted a shared unit, so every core gets its share (edu-tiny's 2
  scalar SFU units serve its 8 cores one instruction each every 4 cycles);
* every thread has its own PC and scoreboard, so divergence costs nothing,
  and every memory access is a request of its own: nothing is coalesced
  across threads. `mimd.coalesce_window = N` merges a global load or store
  into a request for the same sector that a core of the CU made within the
  last N cycles, to study how much a coalescer buys back;
* SG collectives (`sgshuffle`, `sgvote`) still act on the threads of a logical
  SG of `warp_size` threads (`%lane` and `%sgsize` keep their meaning).
  A thread that reaches one waits until every other live thread of its
  logical SG waits at a collective or a barrier, or has exited.

Under MIMD the SG counters of `LaunchStats` count threads: `warp_insts`
is the number of issue slots used (one thread each), `warps_per_block` is
the WG size, and SIMD efficiency is 100% by construction. Use
`issue_utilization` (the fraction of core issue slots used) and `thread_ipc`
instead.

### Comparing the models

```bash
simpipe gpu examples/gpu/divergence_demo.simt --grid 2 --wg 128 \
    --buffer u32:256:zero --model all          # side-by-side table
simpipe gpu examples/gpu/vector_add.simt --grid 4 --wg 256 \
    --buffer f32:1024:iota --buffer f32:1024:ones --buffer f32:1024:zero \
    --scalar 1024 --model mimd --set mimd.coalesce_window=4
python examples/python/gpu_exec_models.py 8    # 8-way divergence + strided copy
```

The GUI has the same selector in the Launch tab, and the dashboard shows the
model's counters, the histogram of active lanes per issued instruction and a
heatmap of every scheduler's (or core's) issue utilization.

What the validation tests measure (`gpu/exec_model_tests.rs`, edu-small, one
SG or one CU):

| Experiment | simt | its | mimd |
|------------|------|-----|------|
| k-way divergence, 96 instructions per path: cycles of the paths | 2·k·96 (sum of paths) | 2·k·96 | 96 (longest path) |
| intra-SG spin lock, 32 lanes | never finishes | completes (31 yields, within 6x the MIMD cycles) | completes |
| unit-stride load, 2048 threads: transactions | 256 | 256 | 2048 (256 with a 4-cycle window) |
| independent adds: thread IPC per CU | | | `cores x issue_width` |

### Teaching guidance

* **Divergence.** Run `divergence_demo.simt` or the k-way kernel of
  `gpu_exec_models.py` under all three models. SIMT and ITS issue the same
  number of SG instructions (the paths are serialized or interleaved, but
  every path is issued once per SG), so their SIMD efficiency is the same.
  MIMD needs many more issue slots, but each thread issues only its own path,
  so with enough cores it finishes in the time of the longest path.
* **Why SGs at all?** Run `vector_add.simt` or `saxpy.simt` under MIMD:
  every thread makes its own memory request, so transactions grow 8x
  (coalescing efficiency 12.5% for 4-byte elements). Then raise
  `mimd.coalesce_window` and watch the transactions come back down. Compare
  the issue slots used: a SIMT scheduler issues 32 threads' work per slot.
* **Forward progress.** The spin-lock kernel in `exec_model_tests.rs`
  shows why GPUs introduced independent thread scheduling. Vary
  `its.yield_backedges` and watch `its_yields` and the cycle count.
* **Collectives.** `sg_shuffle_reduce.simt` gives the same sum under every
  model. Under MIMD the `collectives` counter shows how often the threads of
  a logical SG had to wait for each other.
* **Latency hiding.** Under MIMD, vary `mimd.threads_per_core` (fewer
  contexts per core means less latency hiding) and `mimd.thread_policy`, and
  look at the per-core issue-slot breakdown (`scheduler_stalls`).

### Simplifications of the alternative models

* ITS keeps one convergence barrier per reconvergence PC and SG. When a
  yield releases waiting lanes, the barrier is given up for all of them.
  Collectives under ITS act on the lanes of the issuing group, exactly as
  under SIMT for structured code.
* MIMD collectives in divergent code evaluate the collective at the lowest
  waiting PC first. For structured code this gives the SIMT result; for
  unstructured code the participants may differ, which is why real
  hardware asks for an explicit lane mask on shuffles in divergent code.
* A MIMD thread waiting at a collective polls every cycle (the CU cannot skip
  idle cycles while it waits), so such kernels simulate more slowly.
* Instruction fetch is ideal under every model, so the extra instruction
  bandwidth MIMD would need is not charged.

## Timing model

SGs issue in order, so simpipe executes each instruction functionally at
the moment it issues and then models what it costs in time:

* **CU partitions**: each CU has `schedulers_per_sm` SG schedulers. SG
  slot `w` belongs to scheduler `w % schedulers_per_sm`. A scheduler issues up
  to `issue_width` instructions per cycle, from different SGs.
* **Scheduling policies**: `lrr` (loose round-robin), `gto` (greedy-then-oldest)
  and `two_level` (an active set of `two_level_active` live SGs; an SG
  that stalls on memory or waits at a barrier is demoted to the pending pool).
* **Scoreboard**: an SG cannot issue while any source or destination register
  or predicate still has a write in flight (RAW and WAW). `exit`, `fence`
  (except at SG scope), barriers with a fence and `grid.sync` also wait for
  the SG's outstanding memory operations.
* **Pipelines** (`alu`, `sfu`, `ldst`, and the matrix units): `units` per
  CU, split among the schedulers. An SG instruction occupies a pipeline for
  `warp_size / lanes` cycles (its initiation interval). Its result arrives
  after `latency` cycles. Integer `div`/`rem` take `int_div_latency`; shuffles
  and votes take `shfl_latency`.
* **Global memory**: the active lanes' addresses are **coalesced** into
  `sector_bytes` (32-byte) sectors grouped by 128-byte segment. Each segment
  costs one cycle on the LDST unit, and only the touched sectors move through
  the memory system: the caches are sectored (tags and allocation per 32-byte
  sector), so a strided access pattern really transfers 32 bytes per lane, not
  whole lines. Loads go through the per-CU L1. Stores go to the shared L2 (the
  L1 is write-through, no-write-allocate); the L2 is write-back and
  *write-validate*, so a store allocates its sector without reading DRAM.
  The L2 keeps a mask of the bytes written: a load of a sector that stores
  wrote only in part misses and reads the sector from DRAM (once; the sector
  is then complete), while a sector written whole by one or more stores is
  read without a DRAM access.
  Below the L2 sits the same DRAM controller as the CPU models: banked
  channels with tRCD/tRP/tCAS/tRAS/tRRD/tFAW timing, bank groups and
  per-channel bandwidth, FR-FCFS-Cap scheduling (row hits are served ahead of an older
  request to another row, at most `frfcfs_cap` times), all-bank refresh
  (`t_refi`, `t_rfc`), read/write turnarounds (`t_wtr`, `t_rtw`), a write
  queue drained in batches, a page policy (`page_policy`: `open`, `closed`
  or `timeout`, the default) and an address mapping (`mapping`: `linear`,
  `bank_hash` or `wide`, the default). The caches model MSHRs,
  hit-on-miss merging, port contention and replacement policies (the same
  `MemSystem` the CPU models use).
* **Memory back-pressure**: each CU has `l1.mshrs` miss registers (one per
  sector in flight). A load whose sector misses the L1 waits in the LDST unit
  until one is free, and a request also waits there for a free port of the
  first cache it uses (the L1 for loads, the L2 for stores and atomics).
  While a request waits, the unit stays busy, so later memory instructions
  of that scheduler cannot issue: those slots are counted as `mem_throttle`.
  A CU therefore never has more than `l1.mshrs` misses in flight, and a
  streaming kernel obeys Little's law: at most `l1.mshrs / L` sectors per
  cycle per CU for a miss latency `L`.
* **Atomics** are read-modify-write operations at the L2. Each one takes
  passes of `atomic_serialize_cycles` at a serialization point: lanes of an
  SG on the same address take one pass each, lanes on distinct addresses of
  a sector share a pass. With `atomic_unit = "sector"` (default) there is one
  point per 32-byte sector, so atomics from all SGs and CUs to any address
  of a sector take turns; `atomic_unit = "address"` gives every address its
  own point, so only same-address atomics wait for each other. One contended
  address sustains one atomic per `atomic_serialize_cycles` (default 4).
  For comparison, published figures for real GPUs range from about one
  same-address atomic per clock to one per nine clocks; real compilers also
  aggregate an SG's same-address atomics, which this model does not do (write
  an SG reduction, as `sg_shuffle_reduce.simt` does, to see the effect).
* **Local memory** (`.local`): accesses are serialized by the worst-case
  number of distinct words that map to the same bank (the conflict degree).
  Lanes that read the same word get a broadcast for free. The banks are one
  per-CU resource that serves one pass per cycle: an access of degree `d`
  occupies them for `d` cycles, whichever scheduler issued it, and waits for
  them if another access is in progress. Its latency is
  `shared_latency + d - 1` from the cycle the banks take it. Local-memory
  atomics add `atomic_serialize_cycles` per extra lane on the same address,
  both to the latency and to the bank occupancy.
* **Occupancy**: WGs per CU is the minimum allowed by SG slots
  (`max_warps_per_sm`), WG slots (`max_blocks_per_sm`), registers (allocated
  per thread in multiples of `reg_alloc_granularity`) and local memory
  (`shared_mem_per_sm`). New WGs are dispatched as soon as a WG retires; they
  start after `block_launch_latency` cycles. Each CU accepts at most
  `cta_dispatch_per_cycle` new WGs per cycle (default 1), and every launch
  pays a fixed `kernel_launch_latency` (default 200 cycles), so a kernel of
  `B` WGs on `S` CUs takes at least `kernel_launch_latency + ceil(B / S)`
  cycles.
* **Barriers** count SGs, not threads: under SIMT an SG arrives at `barrier.wait`
  when its active lanes reach it, so a barrier inside divergent code releases
  once every SG of the WG has arrived on some path (see *Synchronization* for
  ITS and MIMD). Waiting SGs resume the cycle after
  the last arrival plus `barrier.release_latency` (and, with a fence, once
  the fenced memory operations have completed; see *Barrier timing*).
* **Speed**: per-SG and per-CU event caching lets the simulator skip cycles
  in which nothing can change, and CUs without SGs are not visited. Their
  statistics are replicated exactly (a test compares every statistic with a
  run that evaluates every SG every cycle), so memory-bound kernels
  simulate quickly. With several host threads (`host_threads`, or
  `simpipe gpu -t N`; 0 chooses automatically), a cycle is simulated in
  parallel only when enough CUs have work in it; results never depend on
  the number of threads. In automatic mode (GPUs with 16 or more CUs) the
  launch compares the wall time of parallel and serial cycles from time to
  time and uses the threads only while they are at least 1.2x faster:
  memory-bound kernels, whose time goes to the sequential memory system,
  then run on one thread instead of spending a core per thread for
  nothing. Idle threads park.
* **Vector accesses** (`.v2`, `.v4`) move 8 or 16 bytes per lane: coalescing
  counts every sector they touch, and a local-memory vector access needs at
  least `bytes / (banks x bank width)` passes of the banks (a `.v4` by 32
  lanes on 32 four-byte banks takes four), which are not counted as bank
  conflicts.
* **End of the launch**: when the last SG retires, the dirty lines of the L2
  are written back to DRAM and the DRAM serves every write still queued. The
  launch's `cycles` end at the retirement; the write-back's duration is
  reported as `l2_flush_cycles` (and its lines as `l2_flush_lines`), and its
  writes, bytes and bus time are part of the DRAM statistics. Atomics and
  `atom.noret` mark the sectors they modify at the L2 dirty, like stores. Every byte a
  kernel launched on its own stores is therefore counted in the DRAM traffic
  of that launch, even when it would still sit in the L2. The lines stay
  valid (clean), so `warm_caches` keeps them. Kernels running concurrently
  on streams share the L2: only the one that ends with no other kernel
  running writes it back, with the dirty lines of every kernel that
  overlapped it. In heterogeneous mode the write-back is queued at the DRAM
  shared with the CPU without draining it (`l2_flush_cycles` is 0).
* **Caches between launches**: every launch starts with cold caches by
  default. Set `warm_caches = true` to keep the cache contents (and DRAM open
  rows) between launches on the same `Gpu`, as when kernels run back to back.
* **L2 slices and the crossbar**: with `l2_slices = N` (default 1) the L2 is
  cut into N address-interleaved slices. Slice `s` holds the addresses with
  `(addr / xbar.interleave_bytes) mod N = s` and gets `1/N` of `l2.size_kb`,
  `l2.ports` and `l2.mshrs` (these stay totals), with its own sets, ports and
  MSHRs. Every L1 miss, store and atomic crosses a crossbar to its slice: each
  CU and each slice has one port per direction moving `xbar.port_bytes` per
  cycle (0 = unlimited), and a packet takes `xbar.latency` cycles between
  ports. A read request is one 8-byte control packet, the response and a
  store carry the sector; stores are posted. An atomic request carries the
  control word and the operands of its lanes on the sector (4 bytes per
  lane for 32-bit atomics, twice that for `cas`), and its response the old
  values (`atom.noret`: an 8-byte acknowledgement). Uncontended, a packet of `b`
  bytes arrives `latency + ceil(b / port_bytes) - 1` cycles after it was
  sent. Accesses that all fall in one slice (a stride of
  `N x interleave_bytes`) are limited by that slice's ports: a slice hot
  spot. With the interleave equal to `dram.interleave_bytes`, N a
  multiple of `dram.channels` and `dram.mapping = "linear"` or
  `"bank_hash"`, each slice talks to one DRAM channel; the default `wide`
  mapping hashes the higher address bits into the channel, so every slice
  spreads its misses over all channels.
  `LaunchStats.l2` sums the slices; `l2_slices` has per-slice accesses,
  misses and port stalls, and `xbar` the bytes through every port and the
  cycles packets waited for a busy port. The defaults (one slice, an ideal
  crossbar) are exactly the hierarchy of earlier versions; the presets keep
  them.
* **Streams and timed copies** (`gpu::stream`, `simpipe gpu --plan` or
  `--copy-timing`, `Device.run_plan` in Python): host-device copies take
  `host_link.latency + ceil(bytes * clock_ghz / host_link.bandwidth_gbs)`
  cycles (the bandwidth is in GB/s, so the transfer takes the same time
  at any GPU clock; the latency counts GPU cycles), and copies in one
  direction queue for the link (`host_link.full_duplex` lets
  uploads and downloads overlap). Commands of one stream run in order,
  streams overlap, and `record`/`wait` events order streams. Concurrent
  kernels share the CUs at CU granularity with a left-over policy: every
  cycle the kernels are visited oldest first and each may dispatch WGs to
  the CUs that hold no WGs of another kernel, so a younger kernel runs on
  the CUs older kernels leave free and takes over CUs as they drain. A
  younger kernel spreads its WGs as on an idle GPU: a CU takes at most
  `ceil(WGs / CUs)` of them and at most an even share of the WGs still to
  start over the CUs that hold none of its WGs yet, instead of filling the
  first CUs to drain up to the occupancy limit. They share the L2, crossbar
  and DRAM. See the GPU guide for plan files.

### Memory model

By default (`memory_model = "coherent"`) every global access takes effect in
memory when it issues: all CUs see one memory and an L1 never returns stale
data. Timing still goes through the caches.

`memory_model = "relaxed"` models what that hides:

* A store becomes **visible to other CUs** only when it reaches the L2 (the
  cycle the L2 accepts it). Its own CU sees it at once: the CU's SGs share
  the L1, which the store writes through.
* A load that **hits in the L1** returns the data the line was filled with,
  which is stale if another CU's store became visible after the fill. A miss
  reads the current data at the L2. `stale_loads` counts loads whose value
  differed from memory.
* `fence` waits for the SG's earlier accesses (as always) and **invalidates
  the CU's L1**, so later loads read the current data. `ld.global.acquire`
  reads at the L2 and invalidates the L1 after it; `st.global.release` waits
  for the SG's earlier accesses before it stores; `ld.global.cg` reads at the
  L2 (use it to poll a flag). These are the device-scope forms: a WG-scope
  fence (`fence.wg`, `fence.wg`) or ordering does not invalidate the L1,
  since the WG's SGs share it (see *Synchronization* for every scope).
* Atomics and `atom.noret` are performed at the L2, after the CU's own pending
  stores to the same word.
* A launch boundary acts as a fence: every store is visible when a launch
  ends, and the next launch starts without stale copies (with `warm_caches`
  its L1 lines are kept, but they hold the current data).

The results are deterministic. `message_passing.simt` is the classic
example: the consumer, which read the message once before, waits for the
producer's flag and then reads the message again. Without a fence the read
hits its stale L1 line and returns 0; with `fence` it returns 42; under the
coherent model it is 42 either way.

### Statistics (`LaunchStats`)

Every launch returns a `LaunchStats` (Python: `GpuStats`; `--json` on the
command line). It includes:

* cycles and IPC (whole GPU and per CU)
* achieved vs. theoretical occupancy, with the limiting resource
* SIMD efficiency, branches and divergent branches
* a breakdown of every issue slot: issued, scoreboard, memory, pipeline,
  mem_throttle, barrier, idle, drained
* global transactions and coalescing efficiency of loads and stores
  (atomics are counted separately, as `global_atomic_transactions`, and are
  not part of the coalescing efficiency)
* local-memory bank conflicts (`shared_bank_conflicts`), atomics and barriers,
  WG collectives (`wg_collectives`) and grid barriers (`grid_syncs`)
* barrier timing (`barrier`): instances, arrival skew, release latency,
  fence drain and SG wait cycles, by SG index and barrier id (see *Barrier
  timing*)
* L1, L2 and DRAM statistics
* an optional per-CU timeline, sampled every `timeline_interval` cycles
* a **per-instruction profile** (`pc_profile`): for every instruction, SG
  and thread executions, the issue slots lost while the first waiting SG of a
  scheduler was stalled at it (by reason: scoreboard, memory, pipeline,
  mem_throttle, barrier), global sectors and 128-byte transactions, and
  local-memory bank conflicts. The stall columns add up exactly to the
  launch's issue-slot breakdown
* operations by precision (`flops`: fp32, fp16, bf16, 8-bit `dot4`, matrix
  fp16 and int8, and special-function operations), bytes at each memory
  level (`mem_bytes`: local, L1, L2, DRAM) and a **roofline** summary
  (`roofline`): achieved operations and DRAM bandwidth per cycle and per
  second (at `clock_ghz`) against the configured peaks (the fp32 peak is
  two operations per ALU lane operation a CU sustains: the lanes its ALU
  pipelines keep busy, at most `schedulers_per_sm x issue_width x
  warp_size` per cycle, what its schedulers issue), the arithmetic
  intensity, the ridge point and whether the kernel is memory or compute
  bound. Rates are taken over the launch plus its L2 write-back, whose
  bytes the DRAM count includes. `simpipe gpu --profile` prints all of it,
  and the GUI's GPU dashboard shows the roofline and the instruction table
* the L2 write-back at the end (`l2_flush_lines`, `l2_flush_cycles`) and,
  under the relaxed memory model, `stale_loads`
* per execution model: thread IPC, issue-slot utilization, a histogram of
  active lanes per issued instruction, the issue-slot breakdown of every
  scheduler (or MIMD core), ITS reconvergences and yields, MIMD collectives
  and coalescing-window merges (see *Execution models* above)

Between the steps of a stepped launch (`Gpu::begin_launch`, Python
`Device.begin`), `LaunchRun::cores_snapshot()` (`cores_snapshot_for(&[cu])`
for the detail of some CUs; Python `LaunchRun.cores()`) reads the state of
every CU without changing the launch: its resident WGs and the
synchronization point each one gathers at, its SGs with their PC, lanes,
state, stall reason and recent PCs, its pipelines, local memory, registers,
L1 and issue slots. The GUI's Cores tab draws it.

### Presets

| Preset | CUs | SG size | max SGs/CU | schedulers/CU | L1 / L2 |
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
* There is no constant cache. `ld.arg` takes ALU latency, which matches
  real code, where the compiler folds kernel parameters into instruction
  operands from the constant bank; divergent constant-memory accesses are
  not modelled.
* The default execution model is the classic SIMT stack. Independent thread
  scheduling and MIMD execution are available as alternative models (see
  *Execution models* above).
* The presets use one L2 (with `ports` accesses per cycle; `research-large`
  has 256 sector ports, 8 KB per cycle) and an ideal crossbar, so slice hot
  spots and crossbar contention appear only when `l2_slices` and `xbar` are
  set. The crossbar is a single stage with per-port bandwidth: no virtual
  channels, routers or credit flow control.
* Concurrent kernels share CUs one kernel per CU at a time; WGs of two
  kernels never share a CU. Timed copies are limited by the host link only:
  their device-memory traffic is not simulated.
* The L1 and local memory are separate structures: there is no unified
  L1/local-memory carve-out (`research-large` has both a 192 KB L1 and
  164 KB of local memory per CU).
* Stores and atomics do not take L1 miss registers; they are limited by the
  L2 ports. An SG's `exit` and fences wait for its stores to be
  acknowledged by the L2.
* The DRAM controller returns each request's completion time when the
  request arrives: it books row openings per bank instead of keeping a queue
  (it is checked against a cycle-by-cycle reference controller in the
  tests). A request that finds its bank booked more than 4096 cycles ahead
  opens its row in an idle stretch between those bookings. Refresh is
  all-bank (no per-bank refresh). Bank groups (`bank_groups`, with
  `t_ccd_l`, `t_rrd_l` and `t_wtr_l`) are modelled, as for the CPU models.
* There are no register-file bank conflicts or operand collectors. A
  barrier's release costs `barrier.release_latency` cycles (0 by default)
  after its last arrival, plus the fence drain of a barrier with a scope; the
  barrier unit has no limit on concurrent barrier instances.
* The L1 is write-through and does not invalidate lines on stores. Under
  the default coherent memory model that only matters for timing, never for
  functional results.
* The matrix unit's operands come straight from the register file (no
  operand staging or swizzling), and accumulation through the same D
  registers waits for the full unit latency (no accumulator forwarding).
* Caches start cold at every launch unless `warm_caches` is set, so results
  are deterministic and reproducible.
* `sgvote.ballot` returns the low 32 lanes when `warp_size` is 64.

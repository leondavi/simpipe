---
title: OpenCL kernels
badge: new
description: Write GPU kernels for simpipe in OpenCL C, including sub-group and work-group functions, barriers, fences and atomics with memory scopes. Kernels are compiled with the open-source clang to SPIR-V and translated into simpipe's SIMT ISA, with no vendor tools.
lede: Hand-written assembly is the best way to see how a GPU works, but not the fastest way to write a parallel algorithm. For that, write your simpipe kernels in OpenCL C, the open, C-based kernel language. simpipe compiles them with the open-source clang to SPIR-V, the Khronos Group's open intermediate format, and translates the SPIR-V into its own SIMT ISA. You don't need a vendor driver, a vendor toolkit or even a GPU.
---

:::new Work-group functions and memory scopes
OpenCL kernels can now use the work-group functions (`work_group_reduce_add` and friends), `work_group_barrier` with a memory scope, `mem_fence` and `atomic_work_item_fence`, and SPIR-V atomics keep their ordering and scope. The translator keeps growing. If a kernel doesn't compile or translate as you expect, please report it on the [issue tracker](https://github.com/leondavi/simpipe/issues).
:::

## How it works

<figure class="diagram">
<svg viewBox="0 0 760 170" role="img" aria-labelledby="cl-t cl-d" class="archsvg">
<title id="cl-t">From OpenCL C to the simulated GPU</title>
<desc id="cl-d">An OpenCL C kernel (.cl) is compiled by open-source clang to SPIR-V (.spv), the Khronos open intermediate format. simpipe translates SPIR-V into SIMT assembly, assembles it with automatic reconvergence analysis, and runs it on the simulated GPU. Precompiled SPIR-V can enter directly at the second step.</desc>
<rect x="1" y="40" width="130" height="70" rx="10" class="a-box a-box--soft"/>
<text x="66" y="70" text-anchor="middle" class="a-t a-b">kernel.cl</text>
<text x="66" y="90" text-anchor="middle" class="a-m">OpenCL C</text>
<path d="M133 75H165" class="a-line"/><path d="M159 70l7 5-7 5" class="a-line"/>
<rect x="168" y="40" width="130" height="70" rx="10" class="a-box"/>
<text x="233" y="70" text-anchor="middle" class="a-t a-b">clang</text>
<text x="233" y="90" text-anchor="middle" class="a-m">open source</text>
<path d="M300 75H332" class="a-line"/><path d="M326 70l7 5-7 5" class="a-line"/>
<rect x="335" y="40" width="130" height="70" rx="10" class="a-box"/>
<text x="400" y="70" text-anchor="middle" class="a-t a-b">SPIR-V</text>
<text x="400" y="90" text-anchor="middle" class="a-m">Khronos, open</text>
<path d="M467 75H499" class="a-line"/><path d="M493 70l7 5-7 5" class="a-line"/>
<rect x="502" y="40" width="120" height="70" rx="10" class="a-box a-box--acc"/>
<text x="562" y="70" text-anchor="middle" class="a-t a-b">SIMT</text>
<text x="562" y="90" text-anchor="middle" class="a-m">translated</text>
<path d="M624 75H656" class="a-line"/><path d="M650 70l7 5-7 5" class="a-line"/>
<rect x="659" y="40" width="100" height="70" rx="10" class="a-box a-box--gpu"/>
<text x="709" y="70" text-anchor="middle" class="a-t a-b">GPU</text>
<text x="709" y="90" text-anchor="middle" class="a-m">model</text>
<text x="400" y="140" text-anchor="middle" class="a-m">kernel.spv (precompiled) enters here</text>
<path d="M400 128V114" class="a-line"/><path d="M395 119l5-7 5 7" class="a-line"/>
<text x="233" y="28" text-anchor="middle" class="a-m">step 1: compile</text>
<text x="562" y="28" text-anchor="middle" class="a-m">step 2: translate and run</text>
</svg>
<figcaption>Everything in the chain is open: OpenCL C and SPIR-V are Khronos standards, clang is open source, and the SIMT ISA is documented.</figcaption>
</figure>

1. **Compile.** simpipe runs clang with the `spirv64` target to turn your OpenCL C kernel into a SPIR-V module.
2. **Translate.** simpipe reads the SPIR-V and emits an equivalent kernel in its SIMT assembly language.
3. **Assemble and run.** The SIMT assembler computes reconvergence points and the kernel runs on the GPU model exactly like a hand-written `.simt` kernel, with the same statistics.

:::note What is SPIR-V?
SPIR-V is a binary intermediate language for GPU programs, defined by the Khronos Group (the consortium behind OpenCL and Vulkan). Compilers translate kernels written in high-level languages into SPIR-V, and drivers or tools translate SPIR-V into the instructions of a specific GPU. simpipe's "SPIR-V front end" is exactly that last step, for simpipe's own GPU.
:::

## Setup

OpenCL C kernels are compiled to SPIR-V by clang, so simpipe needs a clang with the SPIR-V backend. It uses the open-source `ziglang` Python package, which bundles one (about 100 MB to download, 400 MB on disk). There are three easy ways to get it, and you only need one.

**Let simpipe set it up.** It asks first, then creates a private Python environment with `ziglang` 0.17.1 in the simpipe home. Nothing else on your computer changes.

- In the desktop app, open an OpenCL kernel and choose **Install OpenCL support** on the sheet that appears, or turn on **Settings > OpenCL support**. Once the setup is done, the kernel opens and launches.
- On the command line:

```shell
simpipe opencl enable      # shows what it installs, where and the size, then asks
simpipe opencl status      # which compiler simpipe uses, and where it came from
simpipe opencl disable --remove
```

- With the installers: add `--with-opencl` to `install.sh` (or `-WithOpenCL` to `install.ps1`, or set `SIMPIPE_WITH_OPENCL=1`). It is off by default.

**Install it yourself.** Any Python 3.9 or newer works:

```shell
python3 -m venv ~/.simpipe-opencl && ~/.simpipe-opencl/bin/pip install ziglang==0.17.1
simpipe opencl enable --use ~/.simpipe-opencl
```

On Windows (PowerShell):

```powershell
py -3 -m venv $HOME\.simpipe-opencl; & $HOME\.simpipe-opencl\Scripts\pip.exe install ziglang==0.17.1
simpipe opencl enable --use $HOME\.simpipe-opencl
```

`--use` also takes a Python interpreter that has `ziglang`, or a clang executable. In the app, the same is **Settings > OpenCL support > Use a compiler you have**.

**Already have one?** simpipe finds `pip install ziglang` in the Python you run simpipe from, and a clang with the SPIR-V target on your `PATH`, by itself. The Settings switch then reads on, marked *Found*, and nothing needs installing.

simpipe looks for a compiler in this order and uses the first one that compiles a test kernel:

1. the `SIMPIPE_CLANG` environment variable: a clang executable, or a command such as `python3 -m ziglang clang`;
2. OpenCL support set up by simpipe (`simpipe opencl enable`, or the compiler chosen with `--use`);
3. `clang` on your `PATH`, if it can target SPIR-V;
4. `zig clang`, if `zig` is on your `PATH`;
5. `python -m ziglang clang` with the Python running simpipe (from Python), then `python3 -m ziglang clang`.

```shell
export SIMPIPE_CLANG=/opt/llvm/bin/clang        # any clang built with the SPIR-V target
```

Without a compiler, simpipe says why one is needed and gives both ways to get it, on the command line, in Python (the exception's message) and in the app.

:::warning Apple's clang has no SPIR-V target
The `clang` that ships with Xcode on macOS cannot produce SPIR-V. simpipe skips it, so on a Mac use OpenCL support (or `ziglang`). On Linux, an LLVM release from your distribution or llvm.org works as well.
:::

Already have a `.spv` file? Precompiled SPIR-V needs no compiler at all.

## Your first OpenCL kernel

This is `examples/gpu/opencl/vector_add.cl`:

```opencl title="vector_add.cl"
// vector_add.cl -- c[i] = a[i] + b[i]
// The OpenCL "hello world". Each work-item handles one element.
__kernel void vector_add(__global const float *a, __global const float *b,
                         __global float *c, int n) {
    int i = get_global_id(0);
    if (i < n)
        c[i] = a[i] + b[i];
}
```

Launch it exactly like a SIMT kernel, and simpipe compiles it on the fly. The buffers map to the `__global` pointer parameters in order, and the scalar to `n`:

```shell
simpipe gpu examples/gpu/opencl/vector_add.cl --grid 4 --block 256 \
    --buffer f32:1024:iota --buffer f32:1024:ones --buffer f32:1024:zero --scalar 1024
```

```output
kernel vector_add  grid [4, 1, 1] WG [256, 1, 1]
cycles 965  SG-insts 480  IPC 0.497  SIMD eff 100.0%
occupancy achieved 22.2% / theoretical 100.0% (limited by SGs, 4 WGs/CU)
global ld/st 64/32  transactions 256/128  coalescing 100.0%  local bank conflicts 0
L1 hit 0.0%  L2 hit 0.0%  DRAM reads 256 writes 128
L2 write-back at end: 128 lines in 222 cycles (not in the cycle count)
issue slots: issued 6.2% scoreboard 2.5% memory 63.4% pipeline 2.9% mem_throttle 0.0% barrier 0.0% idle 21.7% drained 3.3%

buffer 0 (f32[1024]): [0, 1, 2, 3, 4, 5, 6, 7, ...]
buffer 1 (f32[1024]): [1, 1, 1, 1, 1, 1, 1, 1, ...]
buffer 2 (f32[1024]): [1, 2, 3, 4, 5, 6, 7, 8, ...]
```

`buffer 2` holds `a + b`. The output has the same form as for `.simt` kernels: cycles, IPC, SIMD efficiency, occupancy and its limiter, coalescing, cache statistics, the issue-slot breakdown and the first elements of each buffer. The [GPU guide](gpu-simt.html) explains every number. The compiled kernel even beats the hand-written `vector_add.simt` slightly (965 cycles against 998): its translation reads the special registers directly as operands and computes each address with one `mad`, so it issues 480 SG instructions instead of 608.

simpipe uses OpenCL's names for the execution hierarchy. `--grid` is the number of **Work-Groups (WGs)** and `--block` (or `--wg`) the **WG size** (the local size); the global size is their product. Each **work-item** is a simpipe thread, the threads of a WG run in **Sub-Groups (SGs)** of `warp_size` lanes, each WG runs on one **Compute Unit (CU)**, and its `__local` arrays live in the CU's **local memory**.

## Seeing the generated SIMT

Curious what the compiler made of your kernel? `simpipe opencl` shows what the GPU will run:

```shell
simpipe opencl examples/gpu/opencl/vector_add.cl                 # print the SIMT assembly
simpipe opencl examples/gpu/opencl/vector_add.cl -o vector_add.simt
simpipe opencl examples/gpu/opencl/vector_add.cl --listing       # assembled listing with reconvergence points
simpipe opencl kernels.cl --kernel matmul_tiled                  # pick one kernel from a file
```

For `vector_add`, the translation looks like this (with comments added on the right). The exact registers, block labels and instruction choices depend on the clang version and on the translator, so yours may differ slightly.

```simt title="vector_add.simt (generated)"
// Generated by simpipe from SPIR-V (OpenCL C kernel `vector_add`).
// Parameters (ld.arg index):
//   [0] __global pointer (buffer address)
//   [1] __global pointer (buffer address)
//   [2] __global pointer (buffer address)
//   [3] int
.kernel vector_add
.params buffer, buffer, buffer, scalar
BB0:
    ld.arg r0, [0]
    ld.arg r1, [1]
    ld.arg r2, [2]
    ld.arg r3, [3]
    mad.u32 r4, %wgid.x, %wgsize.x, %lid.x      // get_global_id(0)
    cmp.gt.s32 p7, r3, r4                       // i < n
    @!p7 bra BB2
BB1:
    mad.u32 r0, r4, 4, r0                       // &a[i]
    ld.global.f32 r0, [r0]
    mad.u32 r1, r4, 4, r1                       // &b[i]
    ld.global.f32 r1, [r1]
    add.f32 r0, r0, r1
    mad.u32 r1, r4, 4, r2                       // &c[i]
    st.global.f32 [r1], r0
BB2:
    exit
```

Compare it with the hand-written [`vector_add.simt`](gpu-simt.html#your-first-kernel-vector-add): the structure is the same. Each SPIR-V basic block becomes a labelled block, `get_global_id(0)` becomes one `mad`, and the `if` becomes a guarded branch whose reconvergence point (`BB2`) the assembler computes. Save the output with `-o`, edit it by hand and run the `.simt` file: it is a good way to learn what a compiler does.

## Using OpenCL from Python

```python
from simpipe import gpu

src = open("examples/gpu/opencl/vector_add.cl").read()
k = gpu.Kernel.from_opencl(src)                 # or name="vector_add" to pick one kernel
print(k.simt_source)                            # the generated SIMT assembly

dev = gpu.Device("edu-small")
a = dev.array([float(i) for i in range(1024)], "f32")
b = dev.array([1.0] * 1024, "f32")
c = dev.zeros(1024, "f32")
st = dev.launch(k, grid=4, block=256, args=[a, b, c, 1024])
print(st.cycles, c.read(4))
```

| API | What it does |
|---|---|
| `gpu.Kernel.from_opencl(source, name=None)` | Compile OpenCL C source text; `name` selects a kernel when the source defines several |
| `gpu.Kernel.from_spirv(data, name=None)` | Translate a SPIR-V module given as bytes |
| `gpu.Kernel.from_file(path, name=None)` | Load `.simt`, `.cl` or `.spv`, chosen by the file extension; `name` selects one of several kernels |
| `kernel.simt_source` | The SIMT assembly the kernel was assembled from |

In Python, arguments are passed in the kernel's parameter order and can be mixed freely: buffers for `__global` pointers, `int` for integer parameters, `float` for `float` parameters. That makes kernels such as `saxpy.cl`, whose parameters start with scalars (`int n, float a, __global const float *x, __global float *y`), easy to launch:

```python
k = gpu.Kernel.from_file("examples/gpu/opencl/saxpy.cl")
st = dev.launch(k, grid=16, block=256, args=[4096, 2.0, x, y])
st = dev.launch(k, grid=16, block=256, args=k.bind([x, y], [4096, 2.0]))   # the same, buffers and scalars apart
```

`kernel.param_kinds` lists each parameter's kind (`"buffer"` or `"scalar"`). `launch` rejects a buffer passed to a scalar parameter, a float passed to a buffer parameter, or a wrong number of arguments.

The command line and the app take the buffers (`--buffer`) and the scalars (`--scalar`) separately and bind them by kind. The buffers go to the `__global` pointer parameters and the scalars to the others, each in the order given, whatever order the kernel declares its parameters in. So `saxpy.cl` runs like `saxpy.simt`, buffers first:

```shell
simpipe gpu examples/gpu/opencl/saxpy.cl --grid 4 --block 256 \
    --buffer f32:1024:iota --buffer f32:1024:ones --scalar 1024 --scalar 2.0
```

The translator records the kinds in the generated SIMT as a `.params buffer, scalar, ...` directive, which hand-written SIMT kernels may use too (`examples/gpu/saxpy.simt` does); a kernel without it takes its buffers first and its scalars after them. A kernel gives either `.params N` (a count) or the kinds, once. When the kinds are known, the numbers of buffers and scalars must match the parameters, and a launch plan's `args` (`simpipe gpu --plan`) must give a buffer name for every buffer parameter and a number for every scalar one: `args = [1024, 2.0, "x", "y"]` for `saxpy.simt` fails with `kernel saxpy: parameter 0 is a buffer, got the scalar 1024`.

## Parameter mapping

| OpenCL parameter | Pass | CLI | Python |
|---|---|---|---|
| `__global T *p` | A device buffer | `--buffer TYPE:COUNT:INIT` | a `Buffer` from `dev.array` or `dev.zeros` |
| `int`, `uint` | A 32-bit integer | `--scalar 1024` | `int` |
| `float` | A 32-bit float | `--scalar 2.0` (with a decimal point) | `float` |
| `__local T *p` | Not supported as a parameter: declare `__local` arrays inside the kernel | | |

On the command line and in the app, the buffers fill the kernel's pointer parameters and the scalars its other parameters, each in the order given, so a kernel can declare its parameters in any order. A SIMT kernel without a `.params` list of kinds takes its buffers first, then its scalars.

## Supported OpenCL C

The translator covers the subset of OpenCL C 1.2 that classic GPU kernels use.

| Supported | |
|---|---|
| Work-item functions | `get_global_id`, `get_local_id`, `get_group_id`, `get_local_size`, `get_num_groups`, `get_global_size`, `get_global_offset` (always 0), `get_work_dim` (the highest dimension with more than one work-item: a launch has no explicit dimension count) |
| Types | `int`, `uint`, `float`, `bool`, `long` and `ulong` in registers (see [64-bit integers](#64-bit-integers)), narrower integers (`char`, `uchar`, `short`, `ushort`), and vectors of them (`float4` and so on, split into components) |
| Arithmetic | Integer and float arithmetic, comparisons, bitwise operations, shifts, conversions, including saturating `convert_T_sat` between any integer types and from `float` |
| Math builtins | `fabs`, `fmin`, `fmax`, `fdim`, `clamp`, `mix`, `step`, `sign`, `copysign`, `floor`, `ceil`, `trunc`, `rint`, `round`, `fmod` (exact), `ldexp` (exact), `sqrt`, `rsqrt`, `sin`, `cos`, `tan`, `exp`, `exp2`, `exp10`, `log`, `log2`, `log10`, `pow`, `pown`, `powr`, `mad`, `fma`, and their `native_` and `half_` forms |
| Relational builtins | `isnan`, `isinf`, `isfinite`, `isnormal`, `signbit`, `select`, `bitselect` (on 8- to 32-bit integers and `float`) |
| Integer builtins | `abs`, `abs_diff`, `min`, `max`, `clamp`, `mul_hi`, `mad24`, `mul24`, `clz`, `ctz`, `popcount`, `rotate`, and on 8- to 32-bit integers `add_sat`, `sub_sat`, `hadd`, `rhadd`, `mad_sat` and `upsample` (`upsample` of `int` values gives a `long`) |
| Vector loads and stores | `vload2`, `vload3`, `vload4`, ... and `vstore2`, `vstore3`, `vstore4`, ... on `__global` and `__local` pointers |
| Control flow | `if`/`else`, loops, `break`, `continue` |
| Memory | `__global` buffers and `__local` arrays declared inside the kernel; private scalar variables live in registers |
| Sub-groups | The `cl_khr_subgroups`, `cl_khr_subgroup_shuffle` and `cl_khr_subgroup_shuffle_relative` functions on `int`, `uint` and `float` (see [Sub-groups](#sub-groups)) |
| Work-groups | `work_group_reduce_*`, `work_group_scan_inclusive_*`, `work_group_scan_exclusive_*` (`add`, `min`, `max`), `work_group_broadcast` (1 to 3 ids), `work_group_any` and `work_group_all`, on `int`, `uint` and `float` (see [Work-group functions](#work-group-functions)) |
| Synchronization | `barrier` and `work_group_barrier` (with a memory scope), `mem_fence`, `read_mem_fence`, `write_mem_fence`, `atomic_work_item_fence` (see [Fences and memory scopes](#fences-and-memory-scopes)) |
| Atomics | `atomic_add`, `atomic_sub`, `atomic_inc`, `atomic_dec`, `atomic_min`, `atomic_max`, `atomic_xchg`, `atomic_cmpxchg`, `atomic_and`, `atomic_or`, `atomic_xor` on `__global` and `__local` 32-bit integers |

| Not supported | Why |
|---|---|
| `double` | The SIMT ISA has 32-bit registers only |
| 64-bit integers in memory (`long` buffers) and in atomics, 64-bit division of values beyond 32 bits | Registers are 32 bits wide; see [64-bit integers](#64-bit-integers) |
| Images and samplers | The GPU model has no texture units |
| `printf` | No device-side output; read results from buffers instead |
| Private arrays, `__constant` program-scope data other than lookup tables | Use `__local` memory or registers, and pass constants as a `__global` buffer. The lookup tables clang makes of a `switch` that picks constants (program-scope constant arrays of up to 64 elements of 8 to 32 bits) are supported: a load from one is a chain of selects, about two instructions per element |
| `remainder`, `remquo`, `nextafter`, `fract`, `modf`, `frexp`, `smoothstep`, geometric functions (`length`, `dot` ...), `any`/`all` on vectors | Not implemented; the translator names the built-in in its error |
| `select`, `bitselect`, `add_sat`, `sub_sat`, `hadd`, `rhadd`, `mad_sat` and `upsample` on `long` and `ulong`; integer `convert_T_sat_rte` (and the other rounding forms) | Rejected with an error; the rounding forms mean nothing for integer sources, use `convert_T_sat` |

When a kernel uses something outside the subset, the translator stops with an error that names the unsupported operation, with one exception, which is computed without an error:

| Known limitation | Example | What to do |
|---|---|---|
| A 64-bit loop counter stepped by a constant or a signed value, and a sum or difference with one, is assumed to stay within 32 bits, as clang's widened `int` loop counters do | A `long` counter `for (long j = ...; ...; j += k)` that leaves the `int` range | Keep 64-bit loop counters within the `int` range, or step them by a genuine 64-bit value. Sums, differences and negations of `int` and `uint` values cast to `long` are exact. See [64-bit integers](#64-bit-integers) |

### Bit operations

`popcount`, `clz`, `ctz` and `rotate` work on `char`, `uchar`, `short`, `ushort`, `int` and `uint` and on their vectors. Each is one or a few SIMT instructions:

| Built-in | SIMT | Notes |
|---|---|---|
| `popcount(x)` | `popcount.b32` | On the zero-extended value |
| `clz(x)` | `clz.b32` | Counted from the type's top bit: `clz((uchar)1)` is 7 |
| `ctz(x)` | `bitrev.b32`, `clz.b32` | `ctz` of zero is the type's width (8, 16 or 32) |
| `rotate(x, n)` | `shl`, `shr`, `or` | `n` is taken modulo the width, so a negative `n` rotates right |

`ctz` is an OpenCL C 2.0 built-in. simpipe declares it for OpenCL C 1.2, so `ctz` works in any kernel.

### 64-bit integers

Registers are 32 bits wide and device addresses are 32-bit, so a `long` or `ulong` value lives in one register (its low half) plus, where the high half can matter, a second register for it. clang writes `size_t` arithmetic (work-item ids, indices, pointer offsets) in 64 bits. Such values only feed addresses and truncations and compile to the same 32-bit instructions as `int` code. The high half is computed only where something reads it.

| On `long` and `ulong` | Result |
|---|---|
| `+`, `-`, `*`, unary `-`, `~`, `&`, `\|`, `^`, `<<` and `>>` (by a constant or a variable), comparisons, `?:`, casts to and from `int`, `uint` and `float` | Exact. Products, shifts, 64-bit constants and sums that can leave the 32-bit range get a high half: `mul.hi`, an add with carry, a two-word shift or comparison |
| `abs`, `abs_diff`, `min`, `max`, `clamp`, `popcount`, `clz`, `ctz`, `rotate` | Exact |
| `/` and `%` | Exact when both operands are 32-bit values of one signedness cast to 64 bits (`(ulong)a / (ulong)b`, `(long)x % (long)y`); otherwise rejected with an error |
| `long` buffers, 64-bit atomics, sub-group and work-group functions, `mul_hi`, `select`, the saturating and halving built-ins | Rejected with an error |

Sums, differences and negations of 32-bit values cast to 64 bits are exact: `(long)x - (long)y` for two `int` values `x = 2000000000` and `y = -2000000000` gives 4000000000, and `(long)x + 1`, `-(long)x` and `(long)x + (long)u` with `u` a `uint` keep their 33rd bit. The translator knows the range of such operands; where the result fits in 32 bits it stays one register, and otherwise it gets a high half (an add with carry), computed only where something reads it, so index arithmetic that clang widens to 64 bits costs nothing more.

One assumption remains, the one OpenCL C makes for `int`, whose overflow is undefined. A 64-bit loop counter stepped by a constant or by a signed value, and a sum or difference with such a counter, are assumed to stay within 32 bits. clang widens `int` loop counters and loop bounds to 64 bits, and the assumption keeps them on their 32-bit code. A genuine `long` counter that leaves the `int` range is computed in 32 bits without an error, so keep such a counter in range, or step it by a genuine 64-bit value (a product with a run-time value). A `long` kernel parameter takes a 32-bit value from the host, sign-extended.

### Math precision

`exp2`, `log2`, `sin`, `cos`, `sqrt` and `rsqrt` are one SFU instruction each, and the SFU instructions are modelled as correctly rounded or nearly so. `exp`, `exp10` and the `pow` functions need more: `exp2(x * log2(e))` drops the low bits of the product, which costs tens of ulp for large arguments. Their full-precision forms reduce the argument first, and `pow` computes the logarithm of the base in two floats, so they meet OpenCL 1.2's bounds (3 ulp for `exp` and `exp10`, 16 for `pow`, `pown` and `powr`; below 1 ulp as measured). That takes instructions: about 25 for `exp` and `exp10` (one `exp2`), and about 90 for `pow` (one `log2`, two `exp2` and two divisions). The `native_` and `half_` forms keep the single SFU sequence; use them where speed matters more than the last bits.

`fmod` is exact for all operands, as IEEE 754 defines it: it reduces the integer significands 8 bits per step with `rem.u32` in a short loop, which runs once per 8 bits of exponent difference (not at all when the exponents are equal).

`ldexp(x, k)` is exact too (one rounding, subnormal and overflowing results included): it multiplies by powers of two as musl's `scalbnf` does, in about 20 instructions. `fdim`, `step` and `sign` are a compare and a select or two; `sign` gives 0.0 for a NaN, and `fdim` a NaN when either operand is one. `isnan`, `isinf`, `isfinite`, `isnormal` and `signbit` test the bits of their operand.

## Sub-groups

The work-items of a WG run in **Sub-Groups (SGs)** of `warp_size` lanes (32 on the presets, any value from 1 to 64 through the configuration). SG functions exchange values between the lanes of an SG without local memory or a barrier. simpipe supports the functions of the Khronos extensions `cl_khr_subgroups`, `cl_khr_subgroup_shuffle` and `cl_khr_subgroup_shuffle_relative` in OpenCL C 1.2 kernels; no `#pragma` is needed, and the extension macros are defined so that `#ifdef cl_khr_subgroups` works.

```opencl title="Sum of a WG with one local slot per SG"
__kernel void wg_sum(__global const float *in, __global float *out) {
    __local float part[64];
    float s = sub_group_reduce_add(in[get_global_id(0)]);
    if (get_sub_group_local_id() == 0)
        part[get_sub_group_id()] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (get_local_id(0) == 0) {
        float t = 0.0f;
        for (uint i = 0; i < get_num_sub_groups(); i++)
            t += part[i];
        out[get_group_id(0)] = t;
    }
}
```

clang turns the calls into SPIR-V group instructions, which simpipe translates as follows. `T` is `int`, `uint` or `float`.

| Function | SIMT |
|---|---|
| `get_sub_group_local_id()` | `%lane` |
| `get_sub_group_id()` | Linear local id / `%sgsize` (computed once per kernel) |
| `get_sub_group_size()` | `min(%sgsize, WG size - first linear id of the SG)` |
| `get_max_sub_group_size()` | `min(%sgsize, WG size)` |
| `get_num_sub_groups()` | `ceil(WG size / %sgsize)` |
| `sub_group_reduce_{add,min,max}(T x)` | `sgreduce.{add,min,max}` |
| `sub_group_scan_inclusive_{add,min,max}(T x)` | `sgscan.{add,min,max}` |
| `sub_group_scan_exclusive_{add,min,max}(T x)` | `sgscan.excl.{add,min,max}` |
| `sub_group_broadcast(T x, uint id)`, `sub_group_shuffle(T x, uint id)` | `sgshuffle.idx` |
| `sub_group_shuffle_xor(T x, uint mask)` | `sgshuffle.xor` |
| `sub_group_shuffle_up(T x, uint delta)`, `sub_group_shuffle_down(T x, uint delta)` | `sgshuffle.up`, `sgshuffle.down` |
| `sub_group_any(int p)`, `sub_group_all(int p)` | `sgvote.any`, `sgvote.all` (result 1 or 0) |
| `sub_group_barrier(flags [, scope])` | `sgvote.any` on a dead predicate, plus `fence.acq_rel.sg` for `CLK_GLOBAL_MEM_FENCE` (or at `scope`) |

The details:

* **Numbering.** Work-items are numbered linearly within the WG (`x` fastest, then `y`, then `z`), and SG `s` holds the work-items `s * warp_size` to `(s + 1) * warp_size - 1`. When the WG size is not a multiple of `warp_size`, the last SG is partial: `get_sub_group_size()` returns its real size and the collectives see only its work-items.
* **Results.** Reductions and scans run in lane order, so a `float` sum is the same on every run. The exclusive scans start from the identity: 0 for `add`, the type's largest value for `min` (`+INFINITY` for `float`) and its smallest for `max` (`-INFINITY`).
* **Shuffles.** A source lane outside the SG, or one that is not in the partial last SG, returns the caller's own value (the OpenCL result is undefined there).
* **`sub_group_barrier`.** Under SIMT the lanes of an SG run in lockstep, but under the `its` and `mimd` [execution models](gpu-simt.html#divergence-and-automatic-reconvergence) they do not. The barrier is therefore a cheap SG collective, at which every thread of the SG waits under `mimd`. Local memory needs no fence: the SGs of a CU see its accesses in order.
* **Types.** Values must be `int`, `uint` or `float`. A 64-bit value such as `get_local_id(0)` (a `size_t`) is rejected with an error: cast it to `uint` first.

The SG size is not fixed at compile time: one translated kernel runs with any `warp_size`, and `get_sub_group_size()` follows the configuration.

## Work-group functions

Written by hand, a sum, a maximum or a prefix sum over a whole work-group takes local memory, a loop and a barrier per step. The OpenCL C 2.0 work-group functions do it in one call, and simpipe accepts them in OpenCL C 1.2 kernels too (it declares them for you). Each call becomes a single WG collective instruction. Every work-item contributes its value, and its SG waits until every SG of the WG has arrived, as at a barrier. The results are then computed as SG reductions followed by a reduction of the SG partials.

Save this kernel as `normalize.cl`:

```opencl title="normalize.cl: divide by the WG's maximum"
__kernel void normalize(__global float *x) {
    size_t i = get_global_id(0);
    float m = work_group_reduce_max(x[i]);
    x[i] = x[i] / m;
}
```

and run it on two WGs of 100 work-items, which is deliberately not a multiple of the SG size:

```shell
simpipe gpu normalize.cl --grid 2 --block 100 --buffer f32:200:iota
```

```output
buffer 0 (f32[200]): [0, 0.01010101, 0.02020202, 0.030303031, 0.04040404, 0.05050505, 0.060606062, 0.07070707, ...]
```

The first WG holds 0 to 99, so each value is divided by 99. `simpipe opencl normalize.cl` shows the single `wgreduce.max.f32` it became. The functions and their instructions:

| Function | SIMT |
|---|---|
| `work_group_reduce_{add,min,max}(T x)` | `wgreduce.{add,min,max}` |
| `work_group_scan_inclusive_{add,min,max}(T x)` | `wgscan.{add,min,max}` |
| `work_group_scan_exclusive_{add,min,max}(T x)` | `wgscan.excl.{add,min,max}` |
| `work_group_broadcast(T x, size_t id [, id_y [, id_z]])` | the linear id `x + size_x * (y + size_y * z)`, then `wgbcast` |
| `work_group_any(int p)`, `work_group_all(int p)` | `wgreduce.max` / `wgreduce.min` of `p != 0` (result 1 or 0) |

What to know:

* **Any WG size.** The WG size need not be a multiple of the SG size, and the WG may be 2-D or 3-D: work-items are ordered by their linear local id.
* **Results.** Each SG combines its work-items in order, then the SG partials are combined in SG order, so a `float` sum is the same on every run and on every execution model. The exclusive scans start from the identity, as for sub-groups.
* **Cost.** The SGs wait for each other as at `barrier()`; the results are ready `2 * shared_latency + shfl_latency * (log2(SG size) + log2(SGs per WG))` cycles after the last SG arrived, the latency of the composition they replace. `wg_collectives` in the statistics counts them.
* **Rules.** As OpenCL requires, every work-item of the WG must reach the same work-group function: SGs at different ones stop the kernel with an error. `work_group_broadcast` from a work-item outside the WG, or one that exited before the call, is an error.

## Fences and memory scopes

A barrier, a fence and an atomic each order memory for some set of work-items: their **scope**, which is the SG, the WG, the device, or the device and the host. simpipe keeps the scope through the translation, so each one costs what it should. For example, a WG-scope fence waits for the work-item's earlier memory operations and nothing more. Under `memory_model = "relaxed"`, only an acquire at device scope also discards the CU's L1 copies, since the SGs of a WG share one L1. Under the default coherent model, the fences change no results, but they still cost the wait. The [GPU guide](gpu-simt.html) explains the scopes from the hardware side.

| OpenCL C | SIMT |
|---|---|
| `barrier(CLK_LOCAL_MEM_FENCE)` | `barrier.wait` |
| `barrier(CLK_GLOBAL_MEM_FENCE)` (with or without the local flag) | `barrier.wait.wg`: the barrier completes once the WG's outstanding accesses have |
| `work_group_barrier(flags, memory_scope_device)` with the global flag | `barrier.wait.dev`: under `relaxed` also invalidates the L1 when it releases |
| `mem_fence(flags)`, `read_mem_fence(flags)`, `write_mem_fence(flags)` | `fence.acq_rel.wg`, `fence.acquire.wg`, `fence.release.wg` |
| `atomic_work_item_fence(flags, order, scope)` | `fence.ORDER.SCOPE` (local memory alone: at most `.wg`) |
| OpenCL 1.2 atomics (`atomic_add`, ...) | relaxed: `atom.OP` (performed at the L2) |
| SPIR-V atomics with an ordering (OpenCL C 2.0) | `atom.OP.ORDER.SCOPE`; an atomic load becomes `ld.global.acquire.SCOPE`, or `ld.global.cg` when relaxed at device scope; an atomic store `st.global.release.SCOPE` |

One practical consequence: `barrier(CLK_GLOBAL_MEM_FENCE)` waits for the WG's outstanding global accesses before it releases, so it can cost more than `barrier(CLK_LOCAL_MEM_FENCE)`. Use the local flag when the work-items only share `__local` memory.

Here's what release and acquire through a flag look like between WGs, which may run on different CUs:

```opencl title="Publish a value to another WG"
// producer
data[0] = 42;
atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_device);
atomic_xchg(flag, 1);
// consumer
while (atomic_add(flag, 0) == 0) {}
atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_device);
int v = data[0];
```

Under the relaxed model the consumer's acquire fence matters: without it, a copy of `data[0]` read earlier can still sit in its CU's L1. The hand-written [`message_passing.simt`](gpu-simt.html#fences-and-memory-scopes) shows exactly that stale read.

The OpenCL C 2.0 explicit atomics (`atomic_load_explicit` and so on) need OpenCL C 2.0, which simpipe's compiler front end does not use; a `.spv` file compiled elsewhere is translated with its orderings and scopes.

## The examples

| File | What it shows |
|---|---|
| [`vector_add.cl`](https://github.com/leondavi/simpipe/blob/master/examples/gpu/opencl/vector_add.cl) | The OpenCL "hello world" (with a precompiled `vector_add.spv`) |
| [`saxpy.cl`](https://github.com/leondavi/simpipe/blob/master/examples/gpu/opencl/saxpy.cl) | A memory-bound kernel with scalar parameters first |
| [`reduce_local.cl`](https://github.com/leondavi/simpipe/blob/master/examples/gpu/opencl/reduce_local.cl) | `__local` memory, `barrier()`, a tree reduction |
| [`histogram.cl`](https://github.com/leondavi/simpipe/blob/master/examples/gpu/opencl/histogram.cl) | Byte data and `atomic_inc` contention |
| [`divergence.cl`](https://github.com/leondavi/simpipe/blob/master/examples/gpu/opencl/divergence.cl) | `if`/`else` with loops on both paths: divergence and reconvergence |
| [`matmul_tiled.cl`](https://github.com/leondavi/simpipe/blob/master/examples/gpu/opencl/matmul_tiled.cl) | Tiled and naive matrix multiplication in one file; select with `--kernel` |

For the 2-D matrix kernels, launch a 2-D grid, for example `--grid 4,4 --block 16,16` for 64 x 64 matrices.

## The benchmark suite

[`examples/gpu/opencl/suite`](https://github.com/leondavi/simpipe/tree/master/examples/gpu/opencl/suite) holds nine larger kernels written for simpipe: breadth-first search, a 2-D heat-diffusion stencil, the k-means assignment step, a histogram, a prefix sum, sparse matrix-vector multiplication (CSR), an n-body force step, a dense neural-network layer (forward and weight update) and a Needleman-Wunsch dynamic-programming wavefront. Each one has host code that builds its input, runs it and checks the result bit for bit against a CPU reference. To run them all on several GPU presets and get a table of cycles, IPC, L2 hit rate and DRAM traffic, use:

```shell
python3 examples/gpu/opencl/suite/run_suite.py edu-tiny edu-small research-medium
```

The same checks run in the Rust tests (`cargo test --release -p simpipe-core --test gpu_suite`). The suite's README lists every kernel's launch shape and the expected results.

## Third-party benchmarks

[`examples/gpu/thirdparty`](https://github.com/leondavi/simpipe/tree/master/examples/gpu/thirdparty) holds eleven kernels from four open-source GPU benchmark suites, adapted to the OpenCL C subset above (single precision, local arrays instead of `__local` pointer arguments, buffers before scalars). Each one keeps its suite's copyright notice and license and lists its changes at the top of the source. It also comes with its SIMT translation (so it runs without a compiler) and a launch plan, `examples/gpu/plans/tp-<name>.toml`, that holds the inputs and replays the launches of the upstream host program:

| Benchmark | Suite | What it exercises | License |
|---|---|---|---|
| `hotspot` | Rodinia 3.1 | 2-D stencil with ghost zones in local memory, barriers in a loop | Rodinia (BSD-style) |
| `bfs` | Rodinia 3.1 | graph traversal: divergence, irregular gathers, 20 short launches | Rodinia (BSD-style) |
| `pathfinder` | Rodinia 3.1 | dynamic programming row by row in local memory | Rodinia (BSD-style) |
| `lud` | Rodinia 3.1 | blocked dense LU decomposition, three kernels | Rodinia (BSD-style) |
| `reduction` | SHOC | tree reduction in local memory | BSD-3-Clause |
| `scan` | SHOC | Kogge-Stone prefix sum in local memory, three kernels | BSD-3-Clause |
| `md` | SHOC | Lennard-Jones forces from a neighbour list: uncoalesced gathers, a divergent cutoff | BSD-3-Clause |
| `spmv` | Parboil 2.5 | sparse matrix-vector product in JDS form | NCSA |
| `tpacf` | Parboil 2.5 | correlation histogram with local-memory atomics and a binary search | NCSA |
| `mri_q` | Parboil 2.5 | compute-bound sine and cosine (the SFU) | NCSA |
| `convolution` | Khronos OpenCL SDK | 3 x 3 convolution of an image held in a buffer | Apache-2.0 |

```shell
simpipe gpu --plan examples/gpu/plans/tp-tpacf.toml -p research-medium --model mimd
python3 examples/gpu/thirdparty/check.py -p edu-small research-medium -m simt its mimd
```

`check.py` runs the plans and compares every result with a NumPy reference (integers exactly, floats within a stated tolerance); `cargo test --release -p simpipe-core --test gpu_thirdparty` runs the same checks in Rust. The directory's README has the sources and versions, the changes made, the cycle counts under SIMT, ITS and MIMD, and the candidates that were left out and why.

## SIMT or OpenCL: when to use which

Both run on the same GPU model and produce the same statistics, so choose by what you want to learn or measure.

| Use `.simt` when | Use OpenCL C when |
|---|---|
| You are learning how a GPU executes: SGs, predicates, the SIMT stack | You want to write kernels quickly, in a familiar C-like language |
| You want exact control over every instruction and register | You want to run existing OpenCL kernels, or compare against code written for other GPUs |
| You are studying an instruction-level effect (bank conflicts, a shuffle pattern) | You are teaching parallel algorithms rather than assembly |
| You want the smallest, most readable listing for a lecture slide | You want the compiler to handle address arithmetic and loops |

A productive workflow combines them: write the kernel in OpenCL C, look at the generated SIMT with `simpipe opencl`, and hand-tune the `.simt` version where the statistics show a problem. The [GPU programming guide](gpu-simt.html) explains what to look for.

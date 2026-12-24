---
title: OpenCL kernels
badge: New
description: Write GPU kernels for simpipe in OpenCL C. Kernels are compiled with the open-source clang to SPIR-V and translated into simpipe's SIMT ISA - no CUDA or vendor tools.
lede: You can write simpipe GPU kernels in OpenCL C, the open, C-based kernel language. simpipe compiles them with the open-source clang to SPIR-V, the Khronos Group's open intermediate format, and translates the SPIR-V into its own SIMT ISA. No CUDA, no vendor driver and no GPU are needed.
---

:::new This feature is new
OpenCL support is new in simpipe and is being completed right now. This page documents the agreed interface; details of the generated code may still change. Please report kernels that do not compile or translate as you expect on the [issue tracker](https://github.com/leondavi/simpipe/issues).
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
SPIR-V is a binary intermediate language for GPU programs, defined by the Khronos Group (the consortium behind OpenCL and Vulkan). Compilers translate kernels written in high-level languages into SPIR-V, and drivers or tools translate SPIR-V into the instructions of a specific GPU. The "SPIR-V front end" of simpipe is exactly that last step, for simpipe's own GPU.
:::

## Setup

simpipe needs a clang that can produce SPIR-V. The simplest way to get one on any platform is the `ziglang` Python package, which bundles a full clang:

```shell
pip install ziglang
```

simpipe finds it automatically (it runs `python3 -m ziglang clang`). It looks for a compiler in this order, and the first match wins:

1. the `SIMPIPE_CLANG` environment variable: a clang executable, or a command such as `python3 -m ziglang clang`;
2. `clang` on your `PATH`, if it can target SPIR-V;
3. `zig clang`, if `zig` is on your `PATH`;
4. `python3 -m ziglang clang`.

```shell
export SIMPIPE_CLANG=/opt/llvm/bin/clang        # any clang built with the SPIR-V target
```

:::warning Apple's clang has no SPIR-V target
The `clang` that ships with Xcode on macOS cannot produce SPIR-V. simpipe skips it and uses zig instead, so on a Mac `pip install ziglang` is all you need. On Linux, an LLVM release from your distribution or llvm.org works as well.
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

Launch it exactly like a SIMT kernel. The buffers map to the `__global` pointer parameters in order, and the scalar to `n`:

```shell
simpipe gpu examples/gpu/opencl/vector_add.cl --grid 4 --block 256 \
    --buffer f32:1024:iota --buffer f32:1024:ones --buffer f32:1024:zero --scalar 1024
```

```text
kernel vector_add  grid [4, 1, 1] WG [256, 1, 1]
cycles 965  SG-insts 480  IPC 0.497  SIMD eff 100.0%
occupancy achieved 22.5% / theoretical 100.0% (limited by SGs, 4 WGs/CU)
global ld/st 64/32  transactions 256/128  coalescing 100.0%  local bank conflicts 0
L1 hit 0.0%  L2 hit 0.0%  DRAM reads 256 writes 0
issue slots: issued 6.2% scoreboard 2.1% memory 62.3% pipeline 2.8% mem_throttle 0.0% barrier 0.0% idle 21.7% drained 5.0%

buffer 0 (f32[1024]): [0, 1, 2, 3, 4, 5, 6, 7, ...]
buffer 1 (f32[1024]): [1, 1, 1, 1, 1, 1, 1, 1, ...]
buffer 2 (f32[1024]): [1, 2, 3, 4, 5, 6, 7, 8, ...]
```

`buffer 2` holds `a + b`. The output has the same form as for `.simt` kernels: cycles, IPC, SIMD efficiency, occupancy and its limiter, coalescing, cache statistics, the issue-slot breakdown and the first elements of each buffer. The [GPU guide](gpu-simt.html) explains every number.

simpipe uses OpenCL's names for the execution hierarchy. `--grid` is the number of **Work-Groups (WGs)** and `--block` (or `--wg`) the **WG size** (the local size); the global size is their product. Each **work-item** is a simpipe thread, the threads of a WG run in **Sub-Groups (SGs)** of `warp_size` lanes, each WG runs on one **Compute Unit (CU)**, and its `__local` arrays live in the CU's **local memory**.

## Seeing the generated SIMT

`simpipe opencl` shows what the GPU will run:

```shell
simpipe opencl examples/gpu/opencl/vector_add.cl                 # print the SIMT assembly
simpipe opencl examples/gpu/opencl/vector_add.cl -o vector_add.simt
simpipe opencl examples/gpu/opencl/vector_add.cl --listing       # assembled listing with reconvergence points
simpipe opencl kernels.cl --kernel matmul_tiled                  # pick one kernel from a file
```

For `vector_add`, the translation looks like this. It is **illustrative**: the exact registers, block labels and instruction choices depend on the clang version and on the translator, which is still evolving.

```simt title="vector_add.simt (generated, illustrative)"
// Generated by simpipe from SPIR-V (OpenCL C kernel `vector_add`).
// Parameters (ld.param index):
//   [0] __global pointer (buffer address)
//   [1] __global pointer (buffer address)
//   [2] __global pointer (buffer address)
//   [3] int
.kernel vector_add
BB0:
    ld.param r0, [0]
    ld.param r1, [1]
    ld.param r2, [2]
    ld.param r3, [3]
    mad.lo.u32 r4, %ctaid.x, %ntid.x, %tid.x    // get_global_id(0)
    setp.gt.s32 p7, r3, r4                      // i < n
    @!p7 bra BB2
BB1:
    mad.lo.u32 r0, r4, 4, r0                    // &a[i]
    ld.global.f32 r0, [r0]
    mad.lo.u32 r1, r4, 4, r1                    // &b[i]
    ld.global.f32 r1, [r1]
    add.f32 r0, r0, r1
    mad.lo.u32 r1, r4, 4, r2                    // &c[i]
    st.global.f32 [r1], r0
BB2:
    exit
```

Compare it with the hand-written [`vector_add.simt`](gpu-simt.html#your-first-kernel-vector-add): the structure is the same. Each SPIR-V basic block becomes a labelled block, `get_global_id(0)` becomes one `mad`, and the `if` becomes a guarded branch whose reconvergence point (`BB2`) the assembler computes. You can save the output with `-o`, edit it by hand, and run the `.simt` file: a good way to learn what a compiler does.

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
```

## Parameter mapping

| OpenCL parameter | Pass | CLI | Python |
|---|---|---|---|
| `__global T *p` | A device buffer | `--buffer TYPE:COUNT:INIT` | a `Buffer` from `dev.array` or `dev.zeros` |
| `int`, `uint` | A 32-bit integer | `--scalar 1024` | `int` |
| `float` | A 32-bit float | `--scalar 2.0` (with a decimal point) | `float` |
| `__local T *p` | Not supported as a parameter: declare `__local` arrays inside the kernel | | |

On the command line, the parameter list is built as all buffers first, then all scalars, in the order given. Write kernels with pointer parameters first (like `vector_add.cl`), or use Python for any other order.

## Supported OpenCL C

The translator covers the subset of OpenCL C 1.2 that classic GPU kernels use.

| Supported | |
|---|---|
| Work-item functions | `get_global_id`, `get_local_id`, `get_group_id`, `get_local_size`, `get_num_groups`, `get_global_size` |
| Types | `int`, `uint`, `float`, and narrower integers in memory (`char`, `uchar`, `short`, `ushort`) |
| Arithmetic | Integer and float arithmetic, comparisons, bitwise operations, shifts, conversions |
| Math builtins | `fabs`, `fmin`, `fmax`, `clamp`, `mix`, `copysign`, `floor`, `ceil`, `trunc`, `rint`, `round`, `fmod`, `sqrt`, `rsqrt`, `sin`, `cos`, `tan`, `exp`, `exp2`, `exp10`, `log`, `log2`, `log10`, `pow`, `pown`, `powr`, `mad`, `fma`, and their `native_` and `half_` forms |
| Integer builtins | `abs`, `abs_diff`, `min`, `max`, `clamp`, `mul_hi`, `mad24`, `mul24`, `clz`, `popcount` |
| Control flow | `if`/`else`, loops, `break`, `continue` |
| Memory | `__global` buffers and `__local` arrays declared inside the kernel; private scalar variables live in registers |
| Synchronization | `barrier(CLK_LOCAL_MEM_FENCE)` and `barrier(CLK_GLOBAL_MEM_FENCE)` |
| Atomics | `atomic_add`, `atomic_sub`, `atomic_inc`, `atomic_dec`, `atomic_min`, `atomic_max`, `atomic_xchg`, `atomic_cmpxchg` on `__global` and `__local` 32-bit integers |

| Not supported | Why |
|---|---|
| `double` | The SIMT ISA has 32-bit registers only |
| 64-bit integer arithmetic (`long`, `ulong`) | Same reason. Pointers are 32-bit device addresses |
| Images and samplers | The GPU model has no texture units |
| `printf` | No device-side output; read results from buffers instead |
| Private arrays, `__constant` program-scope data | Use `__local` memory or registers, and pass constants as a `__global` buffer |

When a kernel uses something outside the subset, the translator stops with an error that names the unsupported operation.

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

## SIMT or OpenCL: when to use which

Both run on the same GPU model and produce the same statistics. Choose by what you want to learn or measure.

| Use `.simt` when | Use OpenCL C when |
|---|---|
| You are learning how a GPU executes: SGs, predicates, the SIMT stack | You want to write kernels quickly, in a familiar C-like language |
| You want exact control over every instruction and register | You want to run existing OpenCL kernels, or compare against code written for other GPUs |
| You are studying an instruction-level effect (bank conflicts, a shuffle pattern) | You are teaching parallel algorithms rather than assembly |
| You want the smallest, most readable listing for a lecture slide | You want the compiler to handle address arithmetic and loops |

A productive workflow combines them: write the kernel in OpenCL C, look at the generated SIMT with `simpipe opencl`, and hand-tune the `.simt` version where the statistics show a problem. The [GPU programming guide](gpu-simt.html) explains what to look for.

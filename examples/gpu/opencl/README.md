# OpenCL C kernels on the simpipe GPU

simpipe's GPU runs its own open SIMT ISA (see [`../README.md`](../README.md)).
Assembly is the best way to see what the GPU does, but for writing parallel
algorithms you will usually want a C-like language. So simpipe also accepts
kernels in **OpenCL C**, the open, vendor-neutral standard, and compiles them
through **SPIR-V**:

```text
kernel.cl  --clang (open source)-->  kernel.spv  --simpipe-->  SIMT assembly  -->  simulated GPU
 OpenCL C                            SPIR-V (Khronos)           (.simt text)
```

1. An open-source clang compiles the OpenCL C kernel to SPIR-V, Khronos'
   standard intermediate representation.
2. simpipe translates the SPIR-V into SIMT assembly. Basic blocks become
   labels, SSA values get registers through a register allocator (so the
   register count and occupancy are realistic), and `OpPhi` becomes moves on
   the incoming edges.
3. The normal assembler takes over. It computes the reconvergence point of
   every divergent branch, and the kernel then runs with every timing
   feature of hand-written `.simt` kernels.

You can always look at step 2's output: it is ordinary SIMT assembly, which
you can read, edit and run. The
[OpenCL guide](https://leondavi.github.io/simpipe/guide/opencl.html) walks
through all of this with examples.

## Quick start

```bash
pip install ziglang          # an open-source clang with the SPIR-V backend

# run a kernel
simpipe gpu examples/gpu/opencl/vector_add.cl --grid 4 --block 256 \
    --buffer f32:1024:iota --buffer f32:1024:ones --buffer f32:1024:zero --scalar 1024

# see the SIMT assembly it becomes
simpipe opencl examples/gpu/opencl/vector_add.cl
simpipe opencl examples/gpu/opencl/matmul_tiled.cl --kernel matmul_tiled -o tiled.simt
simpipe opencl examples/gpu/opencl/divergence.cl --listing   # with reconvergence points
```

From Python:

```python
from simpipe import gpu

k = gpu.Kernel.from_file("examples/gpu/opencl/saxpy.cl")      # or Kernel.from_opencl(source)
print(k.simt_source)                                          # the translated SIMT assembly
dev = gpu.Device("edu-small")
x = dev.array([float(i) for i in range(4096)], "f32")
y = dev.array([1.0] * 4096, "f32")
stats = dev.launch(k, grid=16, block=256, args=[4096, 2.0, x, y])
```

Kernel arguments are passed in order. Buffers map to `__global T*`
parameters, and Python ints and floats map to scalar parameters. If you'd
rather give the buffers and scalars separately, `k.bind([x, y], [4096, 2.0])`
builds the same list. `simpipe gpu` and the app bind `--buffer` and
`--scalar` values by kind in the same way: the buffers go to the pointer
parameters and the scalars to the others, whatever order the kernel declares
them in. So `saxpy.cl` (`int n, float a, x, y`) runs with its buffers given
first, like `saxpy.simt`:

```bash
simpipe gpu examples/gpu/opencl/saxpy.cl --grid 4 --block 256 \
    --buffer f32:1024:iota --buffer f32:1024:ones --scalar 1024 --scalar 2.0
```

OpenCL's execution terms carry over directly: `--grid` counts work-groups
(WGs), `--block` (alias `--wg`) and `block=` give the work-group size, a
work-item is a thread, and a sub-group is an SG, the threads that issue
together (`warp_size` of them). `__local` memory is simpipe's local memory.

### Choosing the compiler

simpipe looks for a clang that can target `spirv64`, in this order:

1. `SIMPIPE_CLANG`: a clang executable, or a command such as
   `python3 -m ziglang clang`;
2. `clang` on `PATH` (LLVM's clang works; Apple's Xcode clang has no SPIR-V
   backend);
3. `zig clang`;
4. `python3 -m ziglang clang` (installed by `pip install ziglang`).

A precompiled `.spv` file needs no compiler at all:
`simpipe gpu kernel.spv ...` or `gpu.Kernel.from_spirv(data)`. The
`vector_add.spv` here was produced with:

```bash
clang -cl-std=CL1.2 -cl-no-stdinc -cl-single-precision-constant -Xclang -fdeclare-opencl-builtins \
      -include src_rs/simpipe-core/src/gpu/opencl_prelude.h -target spirv64 -O2 -c vector_add.cl -o vector_add.spv
```

## Examples

| File | What it shows |
|---|---|
| `vector_add.cl` | the OpenCL "hello world"; compare with `../vector_add.simt` |
| `saxpy.cl` | memory-bound kernel, scalar float arguments |
| `reduce_local.cl` | `__local` memory (simpipe's local memory, banked per CU), `barrier()`, a tree reduction |
| `matmul_tiled.cl` | 2-D work-groups and `__local` tiles; also contains `matmul_naive` |
| `histogram.cl` | `uchar` input and global atomics |
| `divergence.cl` | divergent if/else with loops; SIMD efficiency and reconvergence |

The [`suite/`](suite/README.md) directory holds a benchmark suite of nine
larger kernels (BFS, stencil, k-means, histogram, scan, SpMV, n-body, a
dense layer, Needleman-Wunsch), each verified against a CPU reference.
[`../thirdparty/`](../thirdparty/README.md) holds eleven kernels from
open-source GPU benchmark suites (Rodinia, SHOC, Parboil and the Khronos
OpenCL SDK), adapted to this subset, with launch plans and result checks.

## Supported OpenCL C subset

| Feature | Support |
|---|---|
| Work-item functions | `get_global_id`, `get_local_id`, `get_group_id`, `get_local_size`, `get_num_groups`, `get_global_size` (dimensions 0 to 2) |
| Types | `char`, `uchar`, `short`, `ushort`, `int`, `uint`, `float`, `bool`, and vectors of them (`float4` and so on, split into components) |
| Arithmetic | integer and float operators, ordered and unordered comparisons (`isnan`, `isordered`, `isunordered`, `islessgreater`), `?:`, bitwise operators, shifts, conversions, `as_T` reinterpretation |
| Conversions | implicit and `convert_T`, including `_sat` and `_rte/_rtz/_rtp/_rtn` from float to integer |
| Math | `sqrt`, `rsqrt`, `fabs`, `fmin`, `fmax`, `sin`, `cos`, `tan`, `exp`, `exp2`, `exp10`, `log`, `log2`, `log10`, `pow`, `pown`, `powr`, `mad`, `fma`, `floor`, `ceil`, `trunc`, `rint`, `round`, `clamp`, `mix`, `copysign`, `fmod`, plus their `native_` and `half_` variants |
| Integer built-ins | `abs`, `min`, `max`, `clamp`, `mul_hi`, `mad24`, `mul24`, `abs_diff`, `clz`, `ctz`, `popcount`, `rotate` (also on `char` and `short`, each one or two SIMT instructions) |
| Sub-groups | `get_sub_group_size`, `get_max_sub_group_size`, `get_num_sub_groups`, `get_sub_group_id`, `get_sub_group_local_id`, `sub_group_barrier`, `sub_group_broadcast`, `sub_group_any`, `sub_group_all`, `sub_group_reduce_*`, `sub_group_scan_inclusive_*` and `sub_group_scan_exclusive_*` (`add`, `min`, `max`), `sub_group_shuffle`, `_xor`, `_up`, `_down` on `int`, `uint` and `float` (cl_khr_subgroups and the shuffle extensions) |
| Control flow | `if`/`else`, `for`/`while`/`do`, `break`, `continue`, early `return`, `switch` |
| Memory | `__global` buffers (kernel arguments), `__local` arrays declared in the kernel, pointer arithmetic |
| Work-groups | `work_group_reduce_*`, `work_group_scan_inclusive_*` and `work_group_scan_exclusive_*` (`add`, `min`, `max`), `work_group_broadcast` (1 to 3 ids), `work_group_any`, `work_group_all` on `int`, `uint` and `float`, for any WG size and shape (each one becomes a single `wgreduce`, `wgscan` or `wgbcast`) |
| Synchronization | `barrier(CLK_LOCAL_MEM_FENCE \| CLK_GLOBAL_MEM_FENCE)`, `work_group_barrier(flags[, scope])`, `mem_fence`, `read_mem_fence`, `write_mem_fence`, `atomic_work_item_fence`; each keeps its memory scope (`barrier(CLK_GLOBAL_MEM_FENCE)` becomes `barrier.wait.wg`, a device-scope `work_group_barrier` `barrier.wait.dev`) |
| Atomics | `atomic_add`, `sub`, `inc`, `dec`, `min`, `max`, `xchg`, `cmpxchg`, `and`, `or`, `xor` on `int`/`uint` (global and local); SPIR-V atomics from other compilers keep their ordering and scope |

## Not supported (rejected with a clear message)

- `double`, `half`, and 64-bit integers in memory (`long` buffers) or in
  atomics; 64-bit division and remainder of values that may exceed 32 bits.
- OpenCL C 2.0 source (`-cl-std=CL2.0`), so no explicit atomics such as
  `atomic_load_explicit`; the work-group functions, `work_group_barrier` and
  `atomic_work_item_fence` are declared for OpenCL C 1.2 kernels instead.
- `convert_T_sat` from one integer type to another (clang's SPIR-V does not
  record the source signedness), and int-to-float conversions with a
  directed rounding mode (`convert_float_rtz` ...).
- Private arrays indexed with variables (for example `int t[8]; t[i]`). Use
  `__local` memory, or arrays that the compiler can keep in registers.
- `__constant` program-scope arrays and `__local` pointer kernel arguments.
- Images, samplers, `printf`, generic address-space pointers (OpenCL 2.0),
  calls that cannot be inlined, and `add_sat`.

Approximations to keep in mind:

- 64-bit integers (`long`, `ulong`, `size_t`) are exact in registers: a
  value is its low 32-bit half plus, where it can matter, a high half
  (products, shifts, 64-bit constants and sums that leave the 32-bit range).
  Index arithmetic keeps its 32-bit code. Sums with a sign-extended `int`
  operand and signed 64-bit loop counters are assumed to stay within 32
  bits, as `int` arithmetic does (so `(long)x - (long)y` of two `int` values
  is computed in 32 bits). See the guide's "64-bit integers" section.
- Transcendental functions use the GPU's SFU operations (`exp2`, `log2`,
  `sin`, `cos`). `exp`, `exp10`, `pow`, `pown` and `powr` add argument
  reduction and extra-precision steps around them to stay within OpenCL
  1.2's accuracy (3 ulp for `exp` and `exp10`, 16 for the `pow` functions);
  their `native_` and `half_` forms are the bare SFU sequence. `pow` handles
  a negative base (odd integer exponents keep the sign, other exponents give
  NaN) and `pow(x, 0) = pow(1, y) = 1`.
- `fmod` is exact for all operands (a short loop for large exponent
  differences).

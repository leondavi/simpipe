---
title: Python hardware components
badge: new
description: Model custom hardware in Python and NumPy (optionally PyTorch) inside a simpipe CPU or GPU - MAC arrays, matrix engines, accelerators reached by RISC-V custom instructions or SIMT xop instructions - with typed ports, timing, queued batches, stability checks, determinism, the opt-in, costs, and the Rust built-ins that serve as references.
lede: 'Have an idea for an accelerator? Write it as a small Python class with NumPy, give it typed ports, and simpipe runs it inside a simulated core or GPU: programs reach it with custom instructions, the timing model charges its latency and memory traffic, and its results land in the program''s memory. It is slower than simpipe''s Rust models, so it is off by default and you turn it on when you need it.'
---

<figure class="shot"><a class="only-dark" href="../assets/figures/py-overview-dark.svg"><img src="../assets/figures/py-overview-dark.svg" loading="lazy" alt="How Python fits into the simulator: in the Rust engine, CPU cores and GPU compute units reach custom-unit slots with cx and xop instructions; a slot holds a built-in Rust unit or a Python component written with NumPy and optionally PyTorch. Operands and ports cross to Python as NumPy views, results and ctx.latency and ctx.busy come back, and the timing model stays in the engine. From Python everything runs in one process; the CLI and the desktop app use a delegate process in Python mode's environment"></a><a class="only-light" href="../assets/figures/py-overview-light.svg"><img src="../assets/figures/py-overview-light.svg" loading="lazy" alt="How Python fits into the simulator: in the Rust engine, CPU cores and GPU compute units reach custom-unit slots with cx and xop instructions; a slot holds a built-in Rust unit or a Python component written with NumPy and optionally PyTorch. Operands and ports cross to Python as NumPy views, results and ctx.latency and ctx.busy come back, and the timing model stays in the engine. From Python everything runs in one process; the CLI and the desktop app use a delegate process in Python mode's environment"></a><figcaption>How Python fits in: a slot holds a built-in Rust unit or a Python component, only values cross into Python, and the timing stays in the engine. Click to open it full size.</figcaption></figure>

**NumPy and PyTorch.** Components are written with NumPy: port arrays arrive as NumPy views of buffers simpipe allocates once. PyTorch is optional, for operators NumPy lacks; simpipe runs it single-threaded with deterministic algorithms, and Python mode installs the CPU build. The extras are `simpipe[components]` (NumPy) and `simpipe[torch]` (NumPy and PyTorch); in Python mode, `simpipe python enable --torch` or the installers' `--torch` add PyTorch. The base `simpipe` package depends on neither.

## When to use them

A Python component is the fastest way from an idea to numbers: a matrix engine, a MAC array, a crypto or compression unit, a fused SG-wide operation. You describe *what* the unit computes with NumPy and *how long* it takes in a line or two, and simpipe takes care of decoding, operand movement, memory, timing and statistics.

The price is speed. Every call crosses from the Rust engine into Python, so a simulation that calls a component often runs slower than one that uses only Rust models. Here is what that costs, measured on an Apple M4-class machine:

| Case | Cost |
|---|---|
| Crossing into Python and back (an op with a trivial body) | well under 1 µs per call |
| A 16 x 16 int8 MAC-array op in NumPy, ports gathered and written back | about 2 to 3 µs per call |
| The same op queued, 64 per batch | about 0.4 µs per op |
| CoreMark calling the MAC array every 100 instructions | about 1.2x slower than without calls; about 1.04x with queued ops |
| A call every 10 instructions | about 3x slower |
| Starting a run of a Python architecture from the CLI or the app (a Python process with NumPy) | about 0.1 s, once per run |

The rule of thumb: keep calls a hundred instructions or more apart, do real work in each (a tile, not a scalar), and use [queued ops](#queued-ops) when a program issues many independent calls. When a design is settled, the Rust built-ins (or a Rust plug-in, see [Extending simpipe](extending.html)) run at full speed.

:::note Off by default
Python components run Python code named in an architecture, and they slow simulation down. simpipe never runs them unless you ask: in Python with `python_components=True`, and from the command line or the desktop app after turning on [Python mode](python-mode.html). Architectures that use only Rust models are not affected in any way.
:::

## A first component

Let's build a 4 x 4 MAC (multiply-accumulate) array that computes `C (int32) += A (int8, 4 x 16) @ B (int8, 16 x 4)`, with A, B and C in the program's memory. First, the component itself:

```python title="mac.py"
import numpy as np
from simpipe import hw

class MacArray(hw.Accelerator):
    """M x N int8 MAC array: C (int32) += A (M x K) @ B (K x N)."""
    latency = 4                 # default timing of the unit (cycles)
    pipelined = True
    stateless = True            # results depend on the inputs only

    def __init__(self, m: int = 4, n: int = 4, k: int = 16, macs_per_cycle: int = 64):
        self.m, self.n, self.k, self.macs_per_cycle = m, n, k, macs_per_cycle

    @hw.op(0, ports={
        "a": hw.Port(("m", "k"), np.int8,  at="rs1",  stride="arg0"),
        "b": hw.Port(("k", "n"), np.int8,  at="rs2",  stride="arg1"),
        "c": hw.Port(("m", "n"), np.int32, at="arg2", stride="arg3", io="inout"),
    })
    def mma(self, ctx: hw.Context, a, b, c) -> None:
        c += a.astype(np.int32) @ b.astype(np.int32)
        passes = -(-self.m * self.n * self.k // self.macs_per_cycle)
        ctx.latency = self.latency + passes
        ctx.busy = passes       # the array takes the next call `passes` cycles later

    @hw.op(1)                   # no ports: a register-only op
    def peak(self, ctx: hw.Context) -> int:
        return self.macs_per_cycle   # written to rd
```

A program calls op 0 of the unit in slot 0 with `cx.0.0`, after setting the argument registers the ports use:

```asm title="mma.s (excerpt)"
    # a0 = &A, a1 = &B, a2 = &C
    li   t0, 16
    cx.setarg.0 t0, 0          # arg0: bytes between rows of A
    cx.setarg.0 t0, 1          # arg1: bytes between rows of B
    cx.setarg.0 a2, 2          # arg2: address of C
    li   t1, 16
    cx.setarg.0 t1, 3          # arg3: bytes between rows of C (4 x int32)
    cx.0.0 zero, a0, a1        # op 0 (mma): C += A @ B
    cx.0.1 a3, zero, zero      # op 1 (peak): a3 = 64
```

Finally, the architecture places the unit in slot 0 of every core:

```python
import simpipe as sp
from simpipe.arch import CpuArch, CustomUnit
from mac import MacArray

soc = CpuArch.from_preset("inorder-dual", name="mac-soc",
                     custom_units=(CustomUnit.python(MacArray, slot=0, m=4, n=4, k=16),))
st = soc.run("mma.s", python_components=True)
print(st.cycles, st.custom_units)
```

`simpipe.hw.examples` holds this `MacArray`, a `DotUnit`, and the GPU examples `TileMma` and `SgDot`, ready to use or copy; `examples/accel/` has assembly and C programs that call them. The [notebooks](https://github.com/leondavi/simpipe/tree/master/docs/notebooks) `04-cpu-numpy-mac-accelerator`, `05-gpu-python-matrix-unit` and `06-pytorch-components` go through them step by step.

## Installing and turning them on {#opt-in}

Python components need NumPy. In your own environment:

```shell
pip install "simpipe[components]==0.1.8" -f https://github.com/leondavi/simpipe/releases/expanded_assets/v0.1.8
pip install "simpipe[torch]==0.1.8" -f https://github.com/leondavi/simpipe/releases/expanded_assets/v0.1.8   # with PyTorch
```

The `-f` option points pip at the wheels of the GitHub release; keep it while simpipe isn't published on PyPI. The base `simpipe` package doesn't depend on NumPy: `import simpipe`, `simpipe.arch` and `simpipe.hw` work without it, and only binding a component needs it.

Then opt in, per process, in one of three ways:

```python
st = arch.run(program, python_components=True)     # for one run (also sp.run, Simulator, gpu.Device)

from simpipe import hw
hw.enable()                                        # for the rest of the process
with hw.enabled():                                 # for a block
    st = sp.run(program, arch)
```

Without the opt-in, an architecture with a `python:` unit fails at once with a message that says how to turn it on. Built-in units (`builtin:...`) never need it.

**Why an explicit switch.** An architecture file can name any Python module. Opting in per process means a file can never make simpipe run code on its own, even on a machine where Python components were used before. For the same reason the opt-in is not a configuration key and not an environment variable.

From the **command line and the desktop app**, which have no Python inside, architectures with Python components run in a private Python environment that simpipe sets up on request: that is [Python mode](python-mode.html), with its own [trust rule](python-mode.html#trust) for files from elsewhere.

<figure class="shot"><a class="only-dark" href="../assets/figures/py-mode-dark.svg"><img src="../assets/figures/py-mode-dark.svg" loading="lazy" alt="Python mode off and on: off by default with no Python installed and Python-component architectures refused; turning it on asks, gets consent, installs a private environment with simpipe components, NumPy and optionally PyTorch, and verifies it; on, only trusted architectures run Python components and simulation is slower; turning it off disables components and can remove the environment"></a><a class="only-light" href="../assets/figures/py-mode-light.svg"><img src="../assets/figures/py-mode-light.svg" loading="lazy" alt="Python mode off and on: off by default with no Python installed and Python-component architectures refused; turning it on asks, gets consent, installs a private environment with simpipe components, NumPy and optionally PyTorch, and verifies it; on, only trusted architectures run Python components and simulation is slower; turning it off disables components and can remove the environment"></a><figcaption>Python mode for the command line and the app: off by default, installed only when you turn it on, and removed in one step.</figcaption></figure>

## CPU components

### The class

Subclass `hw.Accelerator`. The constructor receives the unit's `params` as keyword arguments (`CustomUnit.python(MacArray, m=8)`, or `params = { m = 8 }` in a file), so give every parameter a default.

| Class attribute | Default | Meaning |
|---|---|---|
| `latency` | 1 | default `CustomUnit.latency`: cycles from issue to result |
| `pipelined`, `interval` | `True`, 0 | default issue behaviour, as for functional units |
| `name` | the class name in snake case | the unit's default name |
| `stateless` | `False` | results depend only on the inputs; allows the [determinism re-run](#stability) |
| `requires` | `("numpy",)` | packages the component imports; add `"torch"` for PyTorch |
| `checks` | `hw.Checks()` | thresholds of the [stability checks](#stability) |

An architecture refers to the class either directly (`CustomUnit.python(MacArray)`, which also works for a class defined in a notebook cell) or by name in a file: `impl = "python:mypkg.mac:MacArray"`, with `path` naming the folder that holds `mypkg`, relative to the architecture file.

### Ops and ports

Each method decorated with `@hw.op(func, ports=None, *, queue=0)` is one operation, selected by the function number `func` of the instruction (0 to 123 on a CPU, 0 to 255 on a GPU). `queue=0`, the default, runs every call at once; `queue=N` (1 to 64, CPU only) makes the op [queued](#queued-ops). Ports declare the arrays the op works on: simpipe gathers them from guest memory before the call and writes the outputs back after it.

`hw.Port(shape, dtype, at, stride=None, io="in")`:

| Argument | Meaning |
|---|---|
| `shape` | a tuple of ints, or of attribute names resolved on the instance (`("m", "k")`) |
| `dtype` | a NumPy dtype or its name (`np.int8`, `"float16"`); a name lets the class be defined without NumPy installed |
| `at` | where the address comes from: `"rs1"`, `"rs2"` or an argument register `"arg0"` ... `"arg7"` |
| `stride` | bytes between rows: a source name (`"arg1"`) or an int; `None` means rows are contiguous. The last dimension is always contiguous |
| `io` | `"in"`, `"out"` or `"inout"` |

Port arrays are **writable NumPy views of buffers simpipe keeps for the component**, allocated once when the unit is bound. Nothing is allocated per call, and shapes and dtypes are checked once, not on every call. Write outputs in place (`c[...] = ...`, `c += ...`, `np.matmul(a, b, out=c)`), or return a dictionary `{port_name: array}`, which simpipe converts to the port's dtype with `same_kind` casting and checks against its shape.

Don't keep a reference to a port array after the call: the buffer is reused. If a component does, simpipe warns once and gives it a fresh buffer.

<figure class="shot"><a class="only-dark" href="../assets/figures/py-call-dark.svg"><img src="../assets/figures/py-call-dark.svg" loading="lazy" alt="Inside a Python component call: the program issues cx or xop, the engine gathers the operands and ports, the @hw.op method runs on NumPy views and sets ctx.latency and ctx.busy, the engine checks and writes back the results and schedules the completion; stability checks report exceptions, wrong types or shapes, kept port arrays, slow calls, memory growth and non-determinism"></a><a class="only-light" href="../assets/figures/py-call-light.svg"><img src="../assets/figures/py-call-light.svg" loading="lazy" alt="Inside a Python component call: the program issues cx or xop, the engine gathers the operands and ports, the @hw.op method runs on NumPy views and sets ctx.latency and ctx.busy, the engine checks and writes back the results and schedules the completion; stability checks report exceptions, wrong types or shapes, kept port arrays, slow calls, memory growth and non-determinism"></a><figcaption>One call, from issue to completion: Python computes the values, the engine keeps the time. The checks are described under <a href="#stability">Stability checks</a>.</figcaption></figure>

### Context and return value

The op's `ctx` (`hw.Context`) describes the call:

| Attribute | Meaning |
|---|---|
| `func`, `rs1`, `rs2`, `args` | the function number, the two register values, the eight argument registers |
| `core`, `hart`, `pc`, `call_index` | where the call comes from, and a running count |
| `latency`, `busy` | settable: this call's latency and how long it occupies the unit |
| `read(addr, n)`, `read_array(addr, shape, dtype)`, `write(addr, data)` | direct guest-memory access for data that ports can't describe (valid only during the call) |

The return value goes to `rd`: `None` gives 0, and an integer (anything with `__index__`, such as `np.int64`) must fit in 64 bits. Floats, tuples and other types raise `ComponentError` naming the op and the type; return float results through a port, or as their bits.

### Reaching a unit from a program: `cx` instructions

Custom units use the RISC-V **custom-0** opcode (`0x0b`), R-type. `funct3` selects the slot (0 to 3, one unit each) and `funct7` the function:

| funct7 | Assembly | Meaning |
|---|---|---|
| 0 ... 123 | `cx.<slot>.<func> rd, rs1, rs2` | call op `func` of the unit in `slot`; `rd` receives the result |
| 127 | `cx.setarg.<slot> rs1, <n>` | set argument register `n` (0 to 7) of the slot to `rs1` (per hart) |
| 126 | `cx.fence.<slot>` | complete this hart's [queued ops](#queued-ops) of the slot |
| 124, 125 | reserved | |

Slots 4 to 7 are illegal instructions, as are the reserved functions. simpipe's assembler accepts the mnemonics above and the GNU form `.insn r CUSTOM_0, <slot>, <func>, rd, rs1, rs2`, which also works with a GNU or LLVM toolchain. The disassembler and the app's Code tab print the `cx` forms.

From C, include `examples/accel/simpipe_cx.h`:

```c
#include "simpipe_cx.h"

SIMPIPE_CX_SETARG(0, 0, 16);                 /* slot 0: arg0 = 16 */
SIMPIPE_CX_SETARG(0, 2, (long)c);
long peak = SIMPIPE_CX(0, 1, 0, 0);          /* slot 0, op 1 */
SIMPIPE_CX(0, 0, (long)a, (long)b);          /* slot 0, op 0 */
SIMPIPE_CX_FENCE(0);
```

For x86-64 programs, or portable C without inline assembly, the system call `SIMPIPE_CX` (number `0x5170`; `a0` = slot, `a1` = func, `a2` and `a3` = the two operands) calls the same unit and returns `rd`, or `-ENODEV` for an empty slot. It is timed like a system call, so use it for functional runs and `cx` for timing studies.

### Timing

Each unit becomes a functional-unit pool of the core, named after the unit, with `count` units:

| Field | Effect |
|---|---|
| `latency` | cycles from issue to result; the class attribute is the default, `ctx.latency` overrides it per call |
| `pipelined`, `interval` | a pipelined unit accepts a new op every `max(1, interval)` cycles; otherwise it is busy for the whole latency. `ctx.busy` overrides it per call |
| `count` | units per core, so independent calls can overlap |
| `serialize` | the instruction waits for older instructions and blocks younger ones, like a fence |
| `mem` | `"cached"` (the default) or `"bandwidth"`, below |
| `mem_bytes_per_cycle` | with `"cached"`, an extra cap on the unit's memory port; with `"bandwidth"`, the only memory timing |
| `energy_pj` | energy per call (0 means 50 pJ) |

**Memory traffic.** With `mem = "cached"` the unit reads and writes through its core's L1D. The cache lines its ports touch are looked up in the caches at issue, inputs must arrive before compute starts, and outputs are stored when it completes. Cold data therefore costs DRAM latency and warm data an L1 hit, and outputs invalidate other cores' copies, exactly as for the core's own accesses.

Two simplifications are worth knowing. The unit bypasses the core's load and store queues, and it issues all its line requests at once, limited by the L1D's MSHRs and ports. Calls that touch more than 256 lines are charged the rest by bandwidth.

Bypassing the queues means the unit's reads are not ordered after older stores still in flight and get no forwarding from them, and the core's younger loads are not ordered after the unit's writes. The functional result is unaffected, but the timing is optimistic where the unit and nearby loads and stores overlap. When that matters, put a `fence` between them, or give the unit `serialize = true` so that each call waits for every older instruction to commit and younger ones wait for it.

With `mem = "bandwidth"` the caches see nothing, and the latency grows by `bytes / mem_bytes_per_cycle`.

In both models the functional result is exact: caches only decide the timing.

### Queued ops and `cx.fence` {#queued-ops}

Most of a call's cost is Python's per-call overhead, not the arithmetic. A queued op amortizes it: the instruction only gathers its inputs and returns at once, and simpipe calls the method later with **many calls stacked** along a new first dimension.

```python
@hw.op(2, queue=64, ports={
    "a": hw.Port(("m", "k"), np.int8,  at="rs1", stride="arg0"),
    "b": hw.Port(("k", "n"), np.int8,  at="rs2", stride="arg1"),
    "c": hw.Port(("m", "n"), np.int32, at="arg2", stride="arg3", io="out"),
})
def mma_queued(self, ctx, a, b, c):       # a: (batch, m, k), b: (batch, k, n), c: (batch, m, n)
    np.matmul(a.astype(np.int32), b.astype(np.int32), out=c)
```

A hart's (hardware thread's) queue runs, and its outputs are written to memory, when it is full, when the hart executes `cx.fence.<slot>`, when it issues a non-queued op of the same unit, and when it exits. The program must `cx.fence` before it reads the outputs: the model is an asynchronous accelerator with a completion fence.

Queued ops can't have `inout` ports, because an accumulation inside one batch would read stale data. They also can't set `ctx.latency`: they use the static timing, and their output traffic is charged at the fence.

### Multi-core and SMT

Each core gets its own instance of the component, and cores call them in a fixed order. The hardware threads (harts) of an SMT core share their core's instance, but argument registers, queues and stacked buffers are per hart, because each hart has its own memory. A new simulation always makes new instances, so sweep points never share state.

## GPU components

A GPU component executes one instruction for a whole SG: it reads the SG's source registers and writes its destination registers. Subclass `hw.GpuUnit`:

```python
class TileMma(hw.GpuUnit):
    """SG-wide 16x16x16 matrix multiply-accumulate, f16 inputs, f32 accumulate."""
    latency = 8                 # cycles until the destination registers are ready
    busy = 4                    # cycles the unit is occupied per instruction
    stateless = True
    full_sg = True              # require a full, converged SG

    @hw.op(0, ports={
        "d": hw.Port((16, 16), np.float32, at="dst", io="out"),
        "a": hw.Port((16, 16), np.float16, at="src0"),
        "b": hw.Port((16, 16), np.float16, at="src1"),
        "c": hw.Port((16, 16), np.float32, at="src2"),
    })
    def mma(self, ctx: hw.SgContext, d, a, b, c) -> None:
        np.matmul(a.astype(np.float32), b.astype(np.float32), out=d)
        d += c
```

Kernels call it with `xop.<name>[.<func>] D, A[, B[, C]]`, where each operand is a register vector (`{r16..r23}`) or a single register and `func` defaults to 0:

```text
xop.pymma {r16..r23}, {r24..r27}, {r28..r31}, {r16..r23}    // D = A x B + C
```

and the GPU architecture names the unit:

```python
from simpipe import gpu
from simpipe.arch import GpuArch, GpuCustomUnit
from simpipe.hw.examples import TileMma

g = GpuArch.from_preset("edu-small", name="pymma-gpu",
                   custom_units=(GpuCustomUnit(name="pymma", impl=TileMma, units=1),))
dev = gpu.Device(g, python_components=True)
```

**Fragment images.** A GPU port's bytes are the operand's registers laid out lane-major in 32-bit words: word `w` lives in lane `w / R`, register `w % R`, for an operand of `R` registers per lane. This is exactly the fragment layout of the matrix unit's `tmac` instruction (see the [GPU guide](gpu-simt.html)), so a row-major 16 x 16 tile is a free reshape: four registers per lane over 32 lanes hold 128 words, which is 256 f16 values. At launch simpipe checks that each port fits its operand exactly, and says so when it doesn't: "port 'a' is 512 bytes; operand {r24..r27} holds 32 lanes x 4 registers x 4 B = 512 B".

For per-lane operations, `hw.Port(("sg", 4), np.uint32, at="src0")` gives the raw `(lanes, registers)` array; `"sg"` stands for the SG size.

| `SgContext` attribute | Meaning |
|---|---|
| `func`, `cu`, `sg`, `wg`, `sg_size` | the function, and where the instruction runs |
| `active` | a boolean array of the active lanes |
| `latency`, `busy` | settable per call |

With `full_sg = False` a partial SG may execute the op, and simpipe restores the inactive lanes of `D` afterwards; with `True` (as for `tmac`) a partial SG is an error.

**Timing.** `GpuCustomUnit(name, impl, params, path, units=1, latency=8, interval=1, energy_pj=0.0)`: the `units` of a CU are shared among its SG schedulers like the matrix units, the unit is busy for `busy` (or `interval`) cycles, and results are ready `max(latency, busy)` cycles after issue. GPU components work on registers only, so the memory models above do not apply.

**Threads.** simpipe can simulate the CUs of a GPU on several host threads. With a Python unit it uses one (and warns if you asked for more); built-in units keep the parallelism.

## Stability checks and warnings {#stability}

A component is your own code running inside a simulator, so simpipe keeps an eye on it. Each issue is reported once per component per run.

| Check | Default | You see |
|---|---|---|
| An exception in the component | on | the run stops with `ComponentError`, chained to the original exception, naming the component, op, core or CU, PC and port shapes, with the last frames of the traceback |
| A wrong return type, or a returned array of the wrong dtype or shape | on | `ComponentError` naming the op, what it expected and what it got |
| A reference to a port array kept after the call | on | `PythonComponentWarning` naming the port; the component gets a fresh buffer |
| A slow call (longer than `slow_call_ms`, or a p99 above `p99_ms` after 1000 calls) | on | `PythonComponentPerformanceWarning` with the call time and the projected share of host time |
| Memory growth beyond `memory_growth_mb` that keeps rising (net of the program's own memory) | on | `PythonComponentWarning` naming the growth |
| Non-finite float outputs | `check_finite=True` | a warning naming the port |
| A different result when re-run on the same inputs (stateless components, every N calls) | `determinism_every=N` | a warning with the first mismatching call |
| `tracemalloc` allocation sites | `trace_alloc=True` | the top allocation sites in the summary |

Thresholds live on the class:

```python
class MacArray(hw.Accelerator):
    checks = hw.Checks(determinism_every=1000, check_finite=False,
                       slow_call_ms=50.0, p99_ms=1.0, memory_growth_mb=256, trace_alloc=False)
```

Warnings are ordinary Python warnings, so the usual filters apply: `warnings.simplefilter("error", hw.PythonComponentWarning)` turns them into errors in a test suite, and `-W error::simpipe.hw.PythonComponentWarning` does the same from the command line. Every run also records a summary per component in `stats.python_components` (calls, total and percentile call times, share of host time, escapes, determinism checks, memory growth, an output CRC and the warnings), and `stats.report()` prints it as a short table. Those numbers depend on the host, so they are kept apart from the simulated statistics.

**Output and threads.** `print()` in a component is fine. If a component starts threads of its own, stop and join them before the run ends rather than leaving daemon threads that print. When a Python process exits while a daemon thread is writing to standard output or standard error, CPython can abort with "could not acquire lock ... at interpreter shutdown, possibly due to daemon threads". Delegated runs ([Python mode](python-mode.html)) are protected: there the child process writes its output unbuffered and exits without that shutdown step, and it doesn't wait for a component's threads.

## Determinism

simpipe's results are deterministic, and a component should keep them that way: the same program on the same architecture must give the same statistics. In practice:

- don't use random numbers without a fixed seed, the wall clock, or the order of a `set`;
- keep state in the instance (it is created fresh for every simulation), not in module globals;
- avoid floating-point reductions whose order depends on threads (simpipe asks NumPy's BLAS and PyTorch for one thread, see below).

`hw.check_determinism(fn, runs=2)` runs `fn` (which returns `Stats`) several times and compares the statistics and every unit's output CRC:

```python
hw.check_determinism(lambda: soc.run("mma.s", python_components=True))
```

## PyTorch {#pytorch}

NumPy is the base for every component, and PyTorch is optional. A component may use PyTorch for operators NumPy lacks, such as convolutions or attention. Declare it in `requires`, so that a missing package gives a clear message naming the `simpipe[torch]` extra:

```python
import torch

class ConvTile(hw.Accelerator):
    requires = ("numpy", "torch")

    def __init__(self, seed: int = 0):
        self.weight = torch.randn(8, 8, 3, 3, generator=torch.Generator().manual_seed(seed))

    @hw.op(0, ports={"x": hw.Port((8, 32, 32), np.float32, at="rs1"),
                     "y": hw.Port((8, 32, 32), np.float32, at="rs2", io="out")})
    def conv(self, ctx, x, y):
        out = torch.nn.functional.conv2d(torch.from_numpy(x)[None], self.weight, padding=1)
        y[...] = out[0].numpy()
```

`torch.from_numpy` shares memory with the port array, and `.numpy()` of a CPU tensor does too, so moving data costs nothing. When a component's module imports PyTorch, simpipe sets `torch.set_num_threads(1)`, `torch.set_num_interop_threads(1)` and `torch.use_deterministic_algorithms(True, warn_only=True)` once. Tensors must stay on the CPU: a component that returns a tensor on another device fails with `ComponentError`.

What to expect, measured with the PyTorch 2.16 CPU wheel on an Apple M4 (Python 3.14):

| | NumPy | PyTorch |
|---|---|---|
| `import` | 40 to 80 ms | 0.7 s (4 s the first time after installing), +190 MB of memory |
| 16 x 16 int8 MMA, one call | 3.2 µs | 3.2 µs |
| 16 x 16 f16 to f32 MMA, one call | 2.2 µs | 2.3 µs |
| 64 tiles of 16 x 16 f32, batched | 0.27 µs per tile | 0.40 µs per tile |
| 3 x 3 convolution, 8 channels, 32 x 32 | 85 µs (nine shifted products) | 26 µs |

So PyTorch isn't faster for small tiles. Use NumPy for those, and PyTorch for the operators NumPy doesn't have, or for large, batched work. The CPU wheel is about 125 MB to download and 600 MB installed.

## Supported and refused

| Feature | With custom units |
|---|---|
| Multi-core, one program per core | yes: one instance per core |
| SMT | yes: the harts of a core share its instance |
| Wrong-path execution | yes: components are never called on a wrong path |
| Warm-up, fast-forward, SMARTS sampling | yes: functional execution calls components too |
| Heterogeneous CPU + GPU with GPU units | yes |
| `sim.multithreaded` (one multithreaded process) | refused: "custom units are not supported with sim.multithreaded in this version" |
| Taking a checkpoint | refused: a component's state is not saved. Restoring a checkpoint into an architecture with units works, with fresh instances |
| SimPoint flows (`checkpoint_simpoints`, `run_simpoints`, `simpipe simpoint`) | refused (`bbv` works) |
| GPU `exec_model = "mimd"` with `xop` | refused, as for `tmac` |
| x86-64 programs | through the `SIMPIPE_CX` system call |
| Sweeps with Python units | one job at a time by default, with a warning if you ask for more |

## The Rust built-ins

Four units are implemented in Rust, are always available, and serve in simpipe's tests as references for their Python twins:

| `impl` | Params | Does |
|---|---|---|
| `builtin:mac_array` | `m=4, n=4, k=16, dtype="i8"` or `"f32"`, `macs_per_cycle=64` | op 0 `mma`: the same ports and semantics as `hw.examples.MacArray.mma`, latency `latency + ceil(m n k / macs_per_cycle)`, busy for those `ceil(m n k / macs_per_cycle)` passes; op 1 `zero`: zero C at `rs1` with row stride `rs2` |
| `builtin:dot` | `dtype="i32"`, `"f32"` or `"f64"`, `lanes=8` | `rd` = the dot product of the vectors at `rs1` and `rs2` of length `arg0` (a float result as its bits); latency `latency + ceil(len / lanes)`, busy for those `ceil(len / lanes)` passes |
| `builtin:tile_mma` (GPU) | `m, n, k, input`, `macs_per_cycle=0` | exactly `tmac`'s semantics: the bit-exact reference; with `macs_per_cycle`, also `tmac`'s timing (busy `ceil(m n k / macs_per_cycle)` cycles, D ready `latency` cycles later) |
| `builtin:sg_dot` (GPU) | | `D[lane][r]` = the sum over lanes `l` of `A[l][r] B[l][r]` as f32, broadcast to every lane |

The two CPU built-ins are busy for their passes: a pipelined unit (or one with an `interval`) takes the next call `max(passes, interval)` cycles after one, so it never exceeds its MACs or lanes per cycle; a non-pipelined unit is busy for the whole latency, as any other. `hw.examples.MacArray` and `DotUnit` set `ctx.busy` by the same rule.

A Python component that implements the same interface as a built-in can be checked against it: it should give the same outputs, and the same cycles when its latency and occupancy formulas are the same. The Python `TileMma` differs from `tmac` in the last bits of f16 results (NumPy sums in another order); use int8 inputs for a bit-exact comparison.

## Statistics

`stats.custom_units` lists every unit of every core: `core`, `name`, `slot`, `impl`, `calls`, `func_calls` per function, `queued`, `flushes`, `busy_cycles` and `timing_fallbacks`. These are simulated, deterministic numbers. The functional-unit pool statistics include each unit's pool, and the text report gets a *Custom units* table. GPU launches report `custom_units` with `name`, `insts` and `busy_cycles`. Host-side measurements are in `stats.python_components`, as described [above](#stability).

## Troubleshooting

| Message or symptom | What to do |
|---|---|
| "custom unit `mac` (python:...) needs Python components: run it from Python with python_components=True, or enable Python mode" | Opt in: `python_components=True` in Python, [Python mode](python-mode.html) for the CLI and the app |
| "Python components need NumPy: pip install 'simpipe[components]==...' -f ..." | Install the extra (or turn on Python mode, which brings its own NumPy) |
| `ComponentError` naming a package and the `simpipe[torch]` extra | The component declares `requires = ("torch",)`: install PyTorch |
| "port 'a' is 512 bytes; operand {r24..r27} holds ..." | The port's shape or dtype doesn't match the registers the `xop` names |
| "Python component 'x' called back into the simulator during a component call; use the ctx argument" | A component may not call `Simulator` methods; read and write memory through `ctx` |
| "class MacArray is defined in the notebook; move it to a .py file to save the architecture" | Classes from `__main__` run in place but cannot be saved or installed |
| `PythonComponentPerformanceWarning` | Calls are slow or frequent: batch them with `queue=`, move work out of the hot path, or call less often |
| Results differ between runs | See [Determinism](#determinism); `hw.check_determinism` and `determinism_every` find the culprit |
| The program reads stale outputs | Queued ops complete at `cx.fence.<slot>`: fence before reading |
| An illegal-instruction error at a `cx` | The slot has no unit in this architecture, or the slot is 4 to 7 |

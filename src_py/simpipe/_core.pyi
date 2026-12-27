"""Type stubs of the compiled engine bindings (``simpipe._core``).

Configurations and statistics cross the boundary as JSON strings; the
``simpipe`` package wraps them in :class:`simpipe.Config` and
:class:`simpipe.Stats`. Methods that simulate release the GIL.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple, final

_Dim3 = Tuple[int, int, int]

__all__ = [
    "Gpu",
    "GpuLaunch",
    "Kernel",
    "Simulation",
    "_CpuUnitDriver",
    "apply_dram_preset",
    "arch_discover",
    "arch_figure",
    "arch_install",
    "arch_library",
    "arch_resolve",
    "arch_user_dirs",
    "assemble_riscv",
    "bbv",
    "checkpoint",
    "checkpoint_simpoints",
    "config_to_toml",
    "cpu_config_arg",
    "disasm_riscv",
    "dram_presets",
    "gpu_config_to_toml",
    "gpu_normalize_config",
    "gpu_preset_config",
    "gpu_presets",
    "legacy_config",
    "legacy_params",
    "legacy_regression",
    "legacy_rgr",
    "legacy_run",
    "normalize_config",
    "opencl_available",
    "plan_hint",
    "prefetcher_default",
    "preset_config",
    "presets",
    "python_units",
    "run_functional",
    "run_simpoints",
    "toml_to_json",
    "version",
]

@final
class Simulation:
    """A CPU simulation (one or more cores running a program)."""

    def __new__(
        cls,
        config_json: str,
        path: Optional[str] = None,
        asm: Optional[str] = None,
        elf: Optional[bytes] = None,
        x86_code: Optional[bytes] = None,
        csv: Optional[str] = None,
        args: Optional[Sequence[str]] = None,
        trace_path: Optional[str] = None,
        trace_max: int = 0,
        stdin: Optional[bytes] = None,
        env: Optional[Sequence[str]] = None,
        files: Optional[Dict[str, bytes]] = None,
        checkpoint: Optional[bytes] = None,
        hw: Optional[Any] = None,
    ) -> "Simulation":
        """Give exactly one of ``path``, ``asm``, ``elf``, ``x86_code``,
        ``csv``, ``trace_path`` or ``checkpoint`` (a checkpoint file's
        contents; ``path`` may also name a checkpoint file). ``args`` is the full guest argv; it
        defaults to the program's file name. ``env`` holds ``KEY=VALUE``
        entries extending the default environment. ``files`` maps guest paths
        to the initial contents of the guest's in-memory file system."""
    def step(self, cycles: int) -> bool:
        """Advance at most ``cycles`` cycles; ``True`` while not finished.
        Ctrl-C between its pieces (about 50 ms of host time each) raises
        ``KeyboardInterrupt`` and leaves the simulation where it stopped."""
    def run(self) -> str:
        """Run to completion; statistics as JSON. Steps of about 50 ms of
        host time, each holding the lock; Ctrl-C between them raises
        ``KeyboardInterrupt`` and leaves the simulation where it stopped."""
    def interrupt(self) -> None:
        """Make the ``run()`` in progress (or the next one) raise
        ``KeyboardInterrupt``; callable from any thread."""
    def run_sampled(self) -> str:
        """SMARTS sampled run (``sim.sampling``); sampled statistics as JSON."""
    def stats(self) -> str:
        """Statistics so far as JSON."""
    def report(self) -> str:
        """Human-readable report."""
    def output(self) -> str:
        """Program output of thread 0 of core 0 (the first and last 8 MiB
        of a longer output, with a note in between)."""
    def regs(self, core: int = 0, thread: int = 0) -> List[Tuple[str, int]]:
        """Architectural registers of a hardware thread as (name, value) pairs."""
    def pc(self, core: int = 0, thread: int = 0) -> int:
        """Current PC of a hardware thread."""
    def thread_snapshot(self) -> str:
        """Every hardware context and software thread right now, as JSON."""
    def disasm(self, pc: int, n: int = 16) -> List[Tuple[int, str]]:
        """Disassemble ``n`` instructions from ``pc`` as (address, text) pairs."""
    def pipeview(self, core: int = 0) -> str:
        """Recorded pipeline window as a JSON list of records."""
    def kanata(self, core: int = 0) -> str:
        """Kanata (Konata) log of the recorded pipeline window."""
    def cores(self, window: int = 8, trail: int = 16, registers: bool = True, energy: bool = False) -> str:
        """Every core and thread right now as JSON: ``window`` oldest
        in-flight instructions per core, ``trail`` recent PCs per hardware
        thread, stack and thread pointers with ``registers``, per-core
        energy with ``energy``."""
    def symbols(self) -> Dict[str, int]:
        """Program symbols as ``{name: address}``."""
    def config_json(self) -> str:
        """The complete configuration (JSON)."""
    def read_mem(self, addr: int, n: int, core: int = 0, thread: int = 0) -> bytes:
        """``n`` bytes of a hardware thread's guest memory at ``addr`` (at
        most 1 GiB; ``ValueError`` past the end of the address space)."""
    def write_mem(self, addr: int, data: bytes, core: int = 0, thread: int = 0) -> None:
        """Write ``data`` into a hardware thread's guest memory at ``addr``."""
    def written_files(self, core: int = 0, thread: int = 0) -> Dict[str, bytes]:
        """Files the program of a hardware thread created or changed:
        guest path -> contents."""
    def write_files(self, out_dir: str, core: int = 0, thread: int = 0) -> int:
        """Write those files under ``out_dir`` at their guest paths; returns
        how many were written."""
    @property
    def cycle(self) -> int:
        """Cycles simulated so far."""
    @property
    def done(self) -> bool:
        """The simulation finished (or stopped)."""
    @property
    def committed(self) -> int:
        """Committed instructions over all hardware threads."""
    @property
    def num_cores(self) -> int:
        """Number of simulated cores."""

@final
class Kernel:
    """An assembled SIMT kernel."""

    def __new__(cls, src: str) -> "Kernel":
        """Assemble a kernel from SIMT assembly source."""
    @staticmethod
    def from_opencl(src: str, name: Optional[str] = None) -> "Kernel":
        """Compile an OpenCL C kernel (via SPIR-V) to SIMT."""
    @staticmethod
    def from_spirv(data: bytes, name: Optional[str] = None) -> "Kernel":
        """Translate a SPIR-V module (OpenCL kernel) to SIMT."""
    @staticmethod
    def from_file(path: str, name: Optional[str] = None) -> "Kernel":
        """Load ``.simt``, ``.cl`` or ``.spv`` from a file."""
    @property
    def simt_source(self) -> str:
        """The SIMT assembly source (translated, for OpenCL/SPIR-V)."""
    @property
    def name(self) -> str:
        """The kernel's name."""
    @property
    def regs_used(self) -> int:
        """Registers per thread."""
    @property
    def param_kinds(self) -> List[str]:
        """The kind of every parameter (``"buffer"`` or ``"scalar"``) when the kernel declares them, else empty."""
    @property
    def shared_bytes(self) -> int:
        """Local memory per WG in bytes."""
    @property
    def num_instructions(self) -> int:
        """Number of SIMT instructions."""
    def disasm(self) -> str:
        """Listing with the automatically computed reconvergence points."""

@final
class Gpu:
    """A simulated SIMT GPU device. While a stepped launch holds it, the
    other methods raise ``RuntimeError``."""

    def __new__(cls, config_json: str, hw: Optional[Any] = None) -> "Gpu":
        """A device with the given complete GPU configuration (JSON).
        ``hw`` is the provider of its ``python:`` custom units."""
    def alloc(self, bytes: int) -> int:
        """Allocate ``bytes`` of global memory; returns the device address."""
    def free_all(self) -> None:
        """Free every allocation."""
    def write(self, addr: int, data: bytes) -> None:
        """Write raw bytes at ``addr``."""
    def read(self, addr: int, n: int) -> bytes:
        """Read ``n`` raw bytes at ``addr``."""
    def write_f32(self, addr: int, v: Sequence[float]) -> None:
        """Write 32-bit floats at ``addr``."""
    def write_u32(self, addr: int, v: Sequence[int]) -> None:
        """Write unsigned 32-bit integers at ``addr``."""
    def write_i32(self, addr: int, v: Sequence[int]) -> None:
        """Write signed 32-bit integers at ``addr``."""
    def read_f32(self, addr: int, n: int) -> List[float]:
        """Read ``n`` 32-bit floats at ``addr``."""
    def read_u32(self, addr: int, n: int) -> List[int]:
        """Read ``n`` unsigned 32-bit integers at ``addr``."""
    def read_i32(self, addr: int, n: int) -> List[int]:
        """Read ``n`` signed 32-bit integers at ``addr``."""
    def occupancy(self, kernel: Kernel, block: _Dim3) -> Tuple[int, str, float]:
        """``(WGs per CU, limiter, fraction)`` for WG size ``block``."""
    def launch(
        self, kernel: Kernel, grid: _Dim3, block: _Dim3, params: Sequence[int], cooperative: bool = False
    ) -> str:
        """Launch a kernel (cooperatively: every WG resident at once, so it
        may use ``grid.sync``); statistics as JSON. Ctrl-C raises
        ``KeyboardInterrupt`` within about 50 ms and abandons the launch."""
    def begin_launch(self, kernel: Kernel, grid: _Dim3, block: _Dim3, params: Sequence[int]) -> "GpuLaunch":
        """Start a launch that advances in steps; the device belongs to it
        until it is finished or abandoned."""
    def last_stats(self) -> Optional[str]:
        """Statistics of the last finished launch (JSON), if any."""
    @property
    def busy(self) -> bool:
        """Whether a stepped launch holds the device."""
    def config_json(self) -> str:
        """The device configuration (JSON)."""
    def copy_cycles(self, bytes: int) -> int:
        """Cycles of a copy of ``bytes`` on the idle host link."""
    def run_plan(self, commands: str, blobs: Sequence[bytes], kernels: Sequence[Kernel]) -> Tuple[str, List[bytes]]:
        """Run a plan (JSON commands); result JSON and downloads. Ctrl-C
        raises ``KeyboardInterrupt`` and abandons the plan."""
    def run_plan_file(self, path: str) -> Tuple[str, List[bytes], str]:
        """Run a TOML plan file; result JSON, downloads and buffers JSON.
        Ctrl-C raises ``KeyboardInterrupt`` and abandons the plan."""

@final
class GpuLaunch:
    """A GPU launch in progress. Running it to the end in steps of any size
    gives exactly the results of ``Gpu.launch``."""

    def step(self, cycles: int) -> bool:
        """Advance at most ``cycles`` cycles; ``True`` while unfinished.
        Ctrl-C raises ``KeyboardInterrupt`` and leaves the launch where it
        stopped."""
    @property
    def cycle(self) -> int:
        """Cycles simulated so far."""
    @property
    def done(self) -> bool:
        """The launch ended, or is over (finished or abandoned)."""
    def stats(self) -> str:
        """Statistics of the cycles simulated so far (JSON)."""
    def read(self, addr: int, n: int) -> bytes:
        """``n`` bytes of global memory at ``addr``, as written so far (at
        most 1 GiB per call)."""
    def read_u32(self, addr: int, n: int) -> List[int]:
        """``n`` 32-bit words of global memory at ``addr``, as written so far."""
    def barrier_waits(self) -> str:
        """The SGs that wait at a work-group barrier now (JSON list)."""

    def cores(self, cus: Optional[Sequence[int]] = None) -> str:
        """The compute units at this point (JSON): every CU, with the WGs and
        SGs of the CUs in ``cus`` (all when ``None``)."""
    def finish(self) -> str:
        """Run to the end; the final statistics (JSON). Gives the device back.
        Ctrl-C raises ``KeyboardInterrupt`` and leaves the launch where it
        stopped (call ``finish`` again to go on)."""
    def abandon(self) -> None:
        """Stop here and give the device back (no-op once over)."""

def run_functional(
    path: Optional[str] = None,
    asm: Optional[str] = None,
    elf: Optional[bytes] = None,
    x86_code: Optional[bytes] = None,
    max_insts: int = ...,
    args: Optional[Sequence[str]] = None,
    stdin: Optional[bytes] = None,
    env: Optional[Sequence[str]] = None,
    files: Optional[Dict[str, bytes]] = None,
    out_dir: Optional[str] = None,
) -> Tuple[int, Optional[int], str]:
    """``(instructions, exit_code, output)`` of a functional (untimed) run.
    With ``out_dir``, the files the program created or changed are written
    there at their guest paths."""

def checkpoint(
    at: Sequence[str],
    path: Optional[str] = None,
    asm: Optional[str] = None,
    elf: Optional[bytes] = None,
    x86_code: Optional[bytes] = None,
    args: Optional[Sequence[str]] = None,
    stdin: Optional[bytes] = None,
    env: Optional[Sequence[str]] = None,
    files: Optional[Dict[str, bytes]] = None,
    vlen: int = 128,
    line_bytes: int = 64,
) -> List[bytes]:
    """Checkpoint files' contents at each position of ``at`` (instruction
    counts or ``"roi"``) of a functional run with RISC-V VLEN ``vlen`` and
    cache-block size ``line_bytes``."""

def bbv(
    interval: int,
    path: Optional[str] = None,
    asm: Optional[str] = None,
    elf: Optional[bytes] = None,
    x86_code: Optional[bytes] = None,
    max_insts: int = ...,
    args: Optional[Sequence[str]] = None,
    stdin: Optional[bytes] = None,
    env: Optional[Sequence[str]] = None,
    files: Optional[Dict[str, bytes]] = None,
) -> Tuple[str, int, int, int]:
    """``(bb_text, instructions, intervals, blocks)``: SimPoint basic-block
    vectors of a functional run."""

def checkpoint_simpoints(
    simpoints: str,
    weights: str,
    interval: int,
    out_dir: str,
    warmup: int = 0,
    path: Optional[str] = None,
    asm: Optional[str] = None,
    elf: Optional[bytes] = None,
    x86_code: Optional[bytes] = None,
    args: Optional[Sequence[str]] = None,
    stdin: Optional[bytes] = None,
    env: Optional[Sequence[str]] = None,
    files: Optional[Dict[str, bytes]] = None,
    vlen: int = 128,
    line_bytes: int = 64,
) -> str:
    """Save one checkpoint per simulation point (SimPoint files' text) and
    the plan into ``out_dir``; returns the plan as JSON."""

def run_simpoints(out_dir: str, config_json: str, jobs: int = 0) -> str:
    """Weighted CPI/IPC of a simulation-point directory, as JSON."""

def assemble_riscv(src: str) -> Dict[str, object]:
    """``{"sections": [(addr, bytes, exec)], "symbols": {...}, "entry": int}``."""

def disasm_riscv(word: int, pc: int = 0) -> str:
    """Disassemble one RISC-V instruction word."""
def presets() -> List[Tuple[str, str]]:
    """The CPU presets as (name, description) pairs."""
def preset_config(name: str) -> str:
    """The complete configuration of a CPU preset (JSON)."""
def dram_presets() -> List[Tuple[str, str]]:
    """The DRAM technology presets as (name, description) pairs."""
def apply_dram_preset(dram_json: str, name: str, core_ghz: float) -> str:
    """Load a DRAM preset into a DRAM configuration object (JSON)."""
def prefetcher_default(kind: str) -> Optional[str]:
    """The default configuration (JSON) of prefetcher ``kind``; ``None``
    for a kind that is not registered."""
def normalize_config(json: str) -> str:
    """Validate a (partial) configuration; the complete configuration as JSON."""
def config_to_toml(json: str) -> str:
    """A CPU configuration as TOML (removed cache levels as ``false``)."""
def gpu_config_to_toml(json: str) -> str:
    """A GPU configuration as TOML."""

def gpu_presets() -> List[str]:
    """The GPU preset names."""
def gpu_preset_config(name: str) -> str:
    """The complete configuration of a GPU preset (JSON)."""
def version() -> str:
    """The simpipe version."""
def plan_hint(path: str, name: Optional[str] = None) -> Optional[str]: ...
def opencl_available() -> bool:
    """Whether a SPIR-V capable clang for OpenCL C was found."""

def legacy_params() -> str:
    """The v1 parameter table as JSON: a list of objects with ``name``,
    ``aliases``, ``default``, ``values``, ``maps_to`` and ``about``."""
def legacy_rgr() -> str:
    """The original regression permutations as JSON: ``[[name, [values]], ...]``."""
def legacy_config(params_json: str) -> str:
    """The engine configuration (JSON) that v1 parameters (a JSON object)
    translate to."""
def legacy_run(trace: str, params_json: str, max_insts: int = 0) -> str:
    """Replay a gem5 trace with v1 parameters (a JSON object); returns the
    statistics as JSON. Releases the GIL."""
def legacy_regression(trace: str, rgr_json: str, params_json: str = "{}", max_insts: int = 0, jobs: int = 0) -> str:
    """Run every point of the permutations (``[[name, [values]], ...]`` as
    JSON) over the base parameters on a gem5 trace, in parallel on ``jobs``
    threads (0: all). Returns the rows as a JSON list, in permutation order.
    Releases the GIL."""

# --- architecture library (simpipe.arch) ---

def arch_library() -> str:
    """The built-in architecture library entries (JSON list)."""
def arch_discover() -> str:
    """Every discovered architecture, user entries first (JSON list)."""
def arch_resolve(arg: str) -> str:
    """Resolve a path or architecture name; JSON object with ``kind``,
    ``value`` (the partial tree), ``meta`` and ``file``."""
def cpu_config_arg(arg: str, base: str) -> str:
    """The complete CPU configuration (JSON) of ``-c ARG``: a file merged
    over ``base``, else a library or user architecture by name."""
def toml_to_json(text: str) -> str:
    """A TOML document as JSON."""
def arch_user_dirs() -> str:
    """The user architecture directories in search order (JSON list)."""
def arch_install(path: str, name: Optional[str] = None, overwrite: bool = False) -> str:
    """Install an architecture file into the user architectures directory;
    returns the installed file's path."""

# --- architecture figures ---

def arch_figure(config_json: str, kind: str = "cpu", theme: str = "light", detail: str = "auto", width: int = 1200) -> str:
    """The SVG figure of a configuration (JSON) of kind ``cpu`` or ``gpu``."""

# --- GPU configuration and hardware components (simpipe.hw) ---

def gpu_normalize_config(json: str) -> str:
    """Merge a partial GPU configuration (JSON, optionally naming a
    ``preset``) over its preset; the complete configuration as JSON."""

def python_units(json: str, gpu: bool = False) -> List[Tuple[str, str, str]]:
    """The Python units ``(name, impl, path)`` of a configuration (JSON; a
    GPU configuration when ``gpu``): every ``python:`` unit wherever the
    configuration declares it, by the engine's one scan (a CPU
    configuration's ``custom.units`` and its heterogeneous GPU's
    ``gpu.set``)."""

@final
class _CpuUnitDriver:
    """A CPU custom unit driven directly through the engine adapter, with a
    flat memory per hardware thread (tests and benchmarks of
    ``simpipe.hw``; not part of the API)."""

    def __new__(
        cls, provider: Any, unit_json: str, core: int = 0, harts: int = 1, mem_bytes: int = ...
    ) -> "_CpuUnitDriver": ...
    def call(
        self,
        func: int,
        rs1: int = 0,
        rs2: int = 0,
        args: Optional[Sequence[int]] = None,
        hart: int = 0,
        pc: int = 0,
    ) -> Tuple[int, Optional[int], Optional[int], int]:
        """One call: (rd, latency or None, busy or None, bytes moved)."""
    def flush(self, hart: int) -> None:
        """Complete the hardware thread's queued operations."""
    def bench(
        self, n: int, func: int, rs1: int = 0, rs2: int = 0, args: Optional[Sequence[int]] = None, hart: int = 0
    ) -> float:
        """Host nanoseconds per call over ``n`` calls."""
    def read(self, addr: int, n: int, hart: int = 0) -> bytes:
        """Bytes of a hardware thread's memory."""
    def write(self, addr: int, data: bytes, hart: int = 0) -> None:
        """Write bytes into a hardware thread's memory."""
    def report(self) -> Optional[str]:
        """The unit's summary (JSON), if any."""

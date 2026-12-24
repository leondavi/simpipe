"""Type stubs of the compiled engine bindings (``simpipe._core``).

Configurations and statistics cross the boundary as JSON strings; the
``simpipe`` package wraps them in :class:`simpipe.Config` and
:class:`simpipe.Stats`. Methods that simulate release the GIL.
"""

from typing import Dict, List, Optional, Sequence, Tuple

Dim3 = Tuple[int, int, int]

class Simulation:
    """A CPU simulation (one or more cores running a program)."""

    def __init__(
        self,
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
    ) -> None:
        """Give exactly one of ``path``, ``asm``, ``elf``, ``x86_code``,
        ``csv`` or ``trace_path``. ``args`` is the full guest argv; it
        defaults to the program's file name. ``env`` holds ``KEY=VALUE``
        entries extending the default environment. ``files`` maps guest paths
        to file contents for the read-only guest file system."""
    def step(self, cycles: int) -> bool:
        """Advance at most ``cycles`` cycles; ``True`` while not finished."""
    def run(self) -> str:
        """Run to completion; statistics as JSON."""
    def run_sampled(self) -> str:
        """SMARTS sampled run (``sim.sampling``); sampled statistics as JSON."""
    def stats(self) -> str:
        """Statistics so far as JSON."""
    def report(self) -> str:
        """Human-readable report."""
    def output(self) -> str:
        """Program output of thread 0 of core 0."""
    def regs(self, core: int = 0, thread: int = 0) -> List[Tuple[str, int]]: ...
    def pc(self, core: int = 0, thread: int = 0) -> int: ...
    def disasm(self, pc: int, n: int = 16) -> List[Tuple[int, str]]: ...
    def pipeview(self, core: int = 0) -> str:
        """Recorded pipeline window as a JSON list of records."""
    def kanata(self, core: int = 0) -> str:
        """Kanata (Konata) log of the recorded pipeline window."""
    def symbols(self) -> Dict[str, int]: ...
    def config_json(self) -> str: ...
    @property
    def cycle(self) -> int: ...
    @property
    def done(self) -> bool: ...
    @property
    def committed(self) -> int:
        """Committed instructions over all hardware threads."""

class Kernel:
    """An assembled SIMT kernel."""

    def __init__(self, src: str) -> None: ...
    @staticmethod
    def from_opencl(src: str, name: Optional[str] = None) -> "Kernel": ...
    @staticmethod
    def from_spirv(data: bytes, name: Optional[str] = None) -> "Kernel": ...
    @staticmethod
    def from_file(path: str, name: Optional[str] = None) -> "Kernel": ...
    @property
    def simt_source(self) -> str: ...
    @property
    def name(self) -> str: ...
    @property
    def regs_used(self) -> int: ...
    @property
    def shared_bytes(self) -> int: ...
    @property
    def num_instructions(self) -> int: ...
    def disasm(self) -> str: ...

class Gpu:
    """A simulated SIMT GPU device."""

    def __init__(self, config_json: str) -> None: ...
    def alloc(self, bytes: int) -> int: ...
    def free_all(self) -> None: ...
    def write(self, addr: int, data: bytes) -> None: ...
    def read(self, addr: int, n: int) -> bytes: ...
    def write_f32(self, addr: int, v: Sequence[float]) -> None: ...
    def write_u32(self, addr: int, v: Sequence[int]) -> None: ...
    def write_i32(self, addr: int, v: Sequence[int]) -> None: ...
    def read_f32(self, addr: int, n: int) -> List[float]: ...
    def read_u32(self, addr: int, n: int) -> List[int]: ...
    def read_i32(self, addr: int, n: int) -> List[int]: ...
    def occupancy(self, kernel: Kernel, block: Dim3) -> Tuple[int, str, float]:
        """``(WGs per CU, limiter, fraction)`` for WG size ``block``."""
    def launch(self, kernel: Kernel, grid: Dim3, block: Dim3, params: Sequence[int]) -> str:
        """Launch a kernel; statistics as JSON."""
    def config_json(self) -> str: ...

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
) -> Tuple[int, Optional[int], str]:
    """``(instructions, exit_code, output)`` of a functional (untimed) run."""

def assemble_riscv(src: str) -> Dict[str, object]:
    """``{"sections": [(addr, bytes, exec)], "symbols": {...}, "entry": int}``."""

def disasm_riscv(word: int, pc: int = 0) -> str: ...
def presets() -> List[Tuple[str, str]]: ...
def preset_config(name: str) -> str: ...
def normalize_config(json: str) -> str:
    """Validate a (partial) configuration; the complete configuration as JSON."""
def config_to_toml(json: str) -> str:
    """A CPU configuration as TOML (removed cache levels as ``false``)."""
def gpu_config_to_toml(json: str) -> str:
    """A GPU configuration as TOML."""

def gpu_presets() -> List[str]: ...
def gpu_preset_config(name: str) -> str: ...
def version() -> str: ...
def opencl_available() -> bool: ...

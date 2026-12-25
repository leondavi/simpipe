"""CPU simulation front end."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from . import _core
from ._text import write_text
from .config import Config
from .stats import Cores, Record, Stats

ProgramLike = Union[str, Path, bytes, "Program"]

#: A guest address: an integer, or a symbol name with an optional offset
#: (``"counter"``, ``"table+16"``).
Address = Union[int, str]


class Program:
    """A program to simulate.

    Use one of the constructors:

    * ``Program.file(path)`` — ELF (RISC-V / x86-64), x86-64 ``.o``,
      RISC-V assembly (``.s``) or a legacy gem5 ``.csv`` trace.
    * ``Program.asm(source)`` — RISC-V assembly text (built-in assembler).
    * ``Program.elf(data)`` — ELF bytes.
    * ``Program.x86(code)`` — raw x86-64 machine code.
    * ``Program.checkpoint(data)`` — a saved program state (the contents of
      a checkpoint file, see :mod:`simpipe.simpoint`); ``Program.file``
      also accepts checkpoint files.
    """

    def __init__(self, **kind: Any):
        """Exactly one source keyword: ``path``, ``asm``, ``elf``,
        ``x86_code`` or ``csv`` (prefer the class-method constructors)."""
        if len(kind) != 1:
            raise ValueError("Program needs exactly one source")
        self.kind = kind

    @classmethod
    def file(cls, path: Union[str, Path]) -> "Program":
        """A program file: ELF, x86-64 ``.o``, RISC-V assembly or a gem5
        ``.csv`` trace, or a bundled program by name (``"coremark"``)."""
        return cls(path=str(path))

    @classmethod
    def asm(cls, source: str) -> "Program":
        """RISC-V assembly source, assembled by the built-in assembler."""
        return cls(asm=source)

    @classmethod
    def elf(cls, data: bytes) -> "Program":
        """An ELF executable given as bytes."""
        return cls(elf=bytes(data))

    @classmethod
    def x86(cls, code: bytes) -> "Program":
        """Raw x86-64 machine code."""
        return cls(x86_code=bytes(code))

    @classmethod
    def checkpoint(cls, data: bytes) -> "Program":
        """A program continued from a saved state: the contents of a
        checkpoint file (see :func:`simpipe.checkpoint`)."""
        return cls(checkpoint=bytes(data))

    @classmethod
    def coerce(cls, p: ProgramLike) -> "Program":
        """A :class:`Program` from a program, ELF bytes, a path, or
        assembly text (a string with line breaks)."""
        if isinstance(p, Program):
            return p
        if isinstance(p, (bytes, bytearray)):
            if bytes(p[:8]) == b"SIMPCKPT":
                return cls.checkpoint(bytes(p))
            return cls.elf(bytes(p))
        s = str(p)
        if "\n" in s or (not Path(s).exists() and (":" in s or "\t" in s)):
            return cls.asm(s)
        return cls.file(s)

    def __repr__(self) -> str:
        k, v = next(iter(self.kind.items()))
        shown = v if k == "path" else f"<{len(v)} {'chars' if isinstance(v, str) else 'bytes'}>"
        return f"Program({k}={shown})"


def _cfg(config: Union[Config, str, Dict[str, Any], None], overrides: Dict[str, Any]) -> Config:
    if config is None:
        cfg = Config.preset("ooo-medium")
    elif isinstance(config, Config):
        cfg = config.copy()
    elif isinstance(config, str):
        cfg = Config.preset(config)
    else:
        cfg = Config.from_dict(config)
    for k, v in overrides.items():
        cfg.set(k.replace("__", "."), v)
    return cfg


class Simulator:
    """A CPU simulation.

    >>> sim = Simulator("prog.elf", "ooo-medium", ooo__rob_size=256)  # doctest: +SKIP
    >>> stats = sim.run()                                              # doctest: +SKIP
    >>> stats.ipc, stats.core.topdown                                  # doctest: +SKIP
    """

    def __init__(
        self,
        program: ProgramLike,
        config: Union[Config, str, Dict[str, Any], None] = None,
        args: Sequence[str] = (),
        stdin: Union[bytes, str, None] = None,
        env: Union[Dict[str, str], Sequence[str], None] = None,
        files: Optional[Dict[str, Union[bytes, str, Path]]] = None,
        **overrides: Any,
    ):
        """Build a simulation of ``program`` (a :class:`Program`, a path,
        a bundled program name, ELF bytes or assembly text) on ``config`` (a
        :class:`Config`, a preset name or a partial dict; default
        ``ooo-medium``). ``args`` is the full guest argv (default: the program's file name),
        ``stdin`` its standard input, ``env`` extra ``KEY=VALUE`` environment
        entries and ``files`` read-only guest files (guest path -> bytes or a
        host path). Keyword overrides use ``__`` for dots
        (``ooo__rob_size=256``)."""
        self.config = _cfg(config, overrides)
        self.program = Program.coerce(program)
        self._args = list(args)
        self._io = _io_kwargs(stdin, env, files)
        self._sim = self._build()

    def _build(self) -> Any:
        return _core.Simulation(
            self.config.to_json(indent=None), args=list(self._args) or None, **self._io, **self.program.kind
        )

    # ------------------------------------------------------------ control
    def run(self) -> Stats:
        """Run to completion (or a stop condition) and return statistics.

        Ctrl-C interrupts the run with ``KeyboardInterrupt``; calling
        :meth:`run` again continues where it stopped, with the same results
        as an uninterrupted run."""
        return Stats.from_json(self._sim.run())

    def run_with(self, callback: Callable[["Simulator"], Optional[bool]], every: int = 10_000) -> Stats:
        """Run to completion, calling ``callback(sim)`` every ``every``
        cycles (and once at the end). The callback may inspect the
        simulation (``stats``, ``cycle``, ``read_mem``, ...); returning
        ``False`` stops the run early. Results do not depend on ``every``:
        the run is the same as :meth:`run`.

        >>> ipc = []                                                   # doctest: +SKIP
        >>> sim.run_with(lambda s: ipc.append(s.stats.ipc), every=5000)  # doctest: +SKIP
        """
        every = int(every)
        if every <= 0:
            raise ValueError("every must be a positive number of cycles")
        while self._sim.step(every):
            if callback(self) is False:
                return self.stats
        callback(self)
        return self.stats

    def run_sampled(self, unit: Optional[int] = None, interval: Optional[int] = None, warmup: Optional[int] = None) -> Record:
        """SMARTS-style statistical sampling. Configure via arguments or
        ``sim.sampling.*`` *before* construction; arguments here must be given
        at construction time too, so they are applied by rebuilding.

        Returns a record with ``ipc_estimate``, ``cpi_mean``, ``cpi_ci95``,
        ``rel_error_95``, ``cycles_estimate``, ``units`` and ``detailed`` stats.
        """
        if unit is not None or interval is not None or warmup is not None:
            if unit is not None:
                self.config["sim.sampling.unit_insts"] = int(unit)
            if interval is not None:
                self.config["sim.sampling.interval_insts"] = int(interval)
            if warmup is not None:
                self.config["sim.sampling.detail_warmup_insts"] = int(warmup)
            self._sim = self._build()
        return Record.wrap(json.loads(self._sim.run_sampled()))

    def step(self, cycles: int = 1) -> bool:
        """Advance up to ``cycles`` cycles; returns ``True`` while running."""
        return self._sim.step(int(cycles))

    def run_until(self, insts: int, chunk: int = 10_000) -> Stats:
        """Run until at least ``insts`` instructions committed (or done)."""
        while not self._sim.done and self._sim.committed < insts:
            self._sim.step(chunk)
        return self.stats

    # -------------------------------------------------------- inspection
    @property
    def stats(self) -> Stats:
        """Statistics of the cycles simulated so far."""
        return Stats.from_json(self._sim.stats())

    @property
    def cycle(self) -> int:
        """Cycles simulated so far."""
        return self._sim.cycle

    @property
    def done(self) -> bool:
        """Whether the simulation has finished (or stopped)."""
        return self._sim.done

    @property
    def committed(self) -> int:
        """Instructions committed so far, over all hardware threads."""
        return self._sim.committed

    @property
    def output(self) -> str:
        """Program stdout/stderr (thread 0). Output longer than 24 MiB keeps
        its first 8 MiB and at least its last 8 MiB, with a note of how many
        bytes were left out between them."""
        return self._sim.output()

    def report(self) -> str:
        """The human-readable report of the statistics so far."""
        return self._sim.report()

    def regs(self, core: int = 0, thread: int = 0) -> Dict[str, int]:
        """Architectural registers of a hardware thread, by name
        (``ValueError`` if the core or thread does not exist)."""
        return dict(self._sim.regs(core, thread))

    def pc(self, core: int = 0, thread: int = 0) -> int:
        """Current PC of a hardware thread."""
        return self._sim.pc(core, thread)

    def thread_snapshot(self) -> Record:
        """Every hardware context and software thread right now: a record with
        ``cycle``, ``multithreaded``, ``contexts`` and ``threads``.

        Each context has ``ctx``, ``core``, ``hw_thread``, ``tid`` (the thread
        on it, ``None`` while idle), ``pc``, ``os_busy_until``, ``insts`` and
        ``slice_insts``. Each thread has ``tid``, ``state`` (``running``,
        ``ready``, ``blocked`` or ``exited``), ``ctx``, ``last_ctx``, ``pc``,
        ``insts``, ``blocked`` (``futex``, ``join`` or ``sleep``), ``futex``
        (the word it waits on), ``wake_at`` (the cycle a timed wait or sleep
        ends) and ``affinity`` (the contexts it may use). Context ``k`` is
        hardware thread ``k // cores`` of core ``k % cores``. Without
        ``sim.multithreaded`` every context runs its own copy of the program
        and is listed as one thread whose ``tid`` is the context number.
        Calling it between :meth:`step` calls changes nothing.

        >>> snap = sim.thread_snapshot()                          # doctest: +SKIP
        >>> [(t.tid, t.state, t.blocked) for t in snap.threads]  # doctest: +SKIP
        [(1000, 'blocked', 'join'), (1001, 'running', None)]
        """
        return Record.wrap(json.loads(self._sim.thread_snapshot()))

    def disasm(self, pc: Optional[Address] = None, n: int = 16) -> List[Tuple[int, str]]:
        """Disassemble ``n`` instructions from ``pc`` (an address or a
        symbol; default: the current PC) as ``(address, text)`` pairs."""
        return list(self._sim.disasm(self.pc() if pc is None else self.address(pc), n))

    def symbols(self) -> Dict[str, int]:
        """Program symbols as ``{name: address}``."""
        return dict(self._sim.symbols())

    # ------------------------------------------------------- guest memory
    def symbol(self, name: str) -> int:
        """Address of the program symbol ``name``; ``KeyError`` (naming
        similar symbols) if there is none."""
        syms = self._symbol_table()
        if name in syms:
            return syms[name]
        import difflib

        close = difflib.get_close_matches(name, list(syms), n=5)
        hint = f" (did you mean {', '.join(close)}?)" if close else ""
        raise KeyError(f"no symbol {name!r}{hint}")

    def address(self, where: Address) -> int:
        """An address from an integer or ``"symbol"`` / ``"symbol+offset"``
        (the offset in decimal or ``0x`` hex)."""
        if isinstance(where, str):
            name, plus, off = where.partition("+")
            return self.symbol(name.strip()) + (int(off.strip(), 0) if plus else 0)
        return int(where)

    def _symbol_table(self) -> Dict[str, int]:
        if getattr(self, "_syms", None) is None:
            self._syms = self.symbols()
        return self._syms

    def read_mem(self, addr: Address, size: int, core: int = 0, thread: int = 0) -> bytes:
        """Read ``size`` bytes of guest memory at ``addr`` (an address or a
        symbol). Costs no simulated time and changes nothing; memory never
        written reads as zero. The memory is the functional state, which may
        run ahead of commit by the instructions in flight. One call reads at
        most 1 GiB; a range past the end of the address space, or a core or
        thread that does not exist, raises ``ValueError``."""
        return self._sim.read_mem(self.address(addr), int(size), core, thread)

    def write_mem(self, addr: Address, data: Union[bytes, bytearray], core: int = 0, thread: int = 0) -> None:
        """Write ``data`` into guest memory at ``addr`` (an address or a
        symbol), for example to set a program's input before running it.
        Instructions already executed do not see the change; write before the
        first step for results that do not depend on step sizes."""
        self._sim.write_mem(self.address(addr), bytes(data), core, thread)

    def read_int(self, addr: Address, size: int = 8, signed: bool = False, core: int = 0, thread: int = 0) -> int:
        """Read a little-endian integer of ``size`` bytes (1, 2, 4 or 8)."""
        if size not in (1, 2, 4, 8):
            raise ValueError("size must be 1, 2, 4 or 8")
        return int.from_bytes(self.read_mem(addr, size, core, thread), "little", signed=signed)

    def write_int(self, addr: Address, value: int, size: int = 8, core: int = 0, thread: int = 0) -> None:
        """Write a little-endian integer of ``size`` bytes (1, 2, 4 or 8);
        negative values are stored in two's complement."""
        if size not in (1, 2, 4, 8):
            raise ValueError("size must be 1, 2, 4 or 8")
        v = int(value)
        if not -(1 << (8 * size - 1)) <= v < (1 << (8 * size)):
            raise ValueError(f"{v} does not fit in {size} bytes")
        self.write_mem(addr, (v & ((1 << (8 * size)) - 1)).to_bytes(size, "little"), core, thread)

    def read_array(self, addr: Address, count: int, dtype: str = "u32", core: int = 0, thread: int = 0) -> List[Any]:
        """Read ``count`` values of ``dtype`` (``u8``..``u64``, ``i8``..``i64``,
        ``f32`` or ``f64``) starting at ``addr``."""
        fmt = _struct_code(dtype)
        n = struct.calcsize(fmt)
        return list(struct.unpack(f"<{int(count)}{fmt}", self.read_mem(addr, n * int(count), core, thread)))

    def write_array(self, addr: Address, values: Sequence[Any], dtype: str = "u32", core: int = 0, thread: int = 0) -> None:
        """Write ``values`` as ``dtype`` (see :meth:`read_array`) at ``addr``."""
        fmt = _struct_code(dtype)
        vals = list(values.tolist() if hasattr(values, "tolist") else values)
        self.write_mem(addr, struct.pack(f"<{len(vals)}{fmt}", *vals), core, thread)

    def read_cstring(self, addr: Address, max_len: int = 4096, core: int = 0, thread: int = 0) -> str:
        """Read a NUL-terminated string (at most ``max_len`` bytes)."""
        raw = self.read_mem(addr, int(max_len), core, thread)
        return raw.split(b"\0", 1)[0].decode("utf-8", "replace")

    def cores(self, window: int = 8, trail: int = 16, registers: bool = True, energy: bool = False) -> Cores:
        """A snapshot of every core and thread right now, as the GUI's
        Cores tab shows it: per core its IPC (whole run and last sampling
        interval), occupancy of the window structures, the oldest
        instructions in flight and why they wait, the current stall,
        branch and cache figures and, per hardware thread, its state and
        PCs; with ``sim.multithreaded`` also every software thread.

        It changes nothing and is cheap enough to call often (for example
        from :meth:`run_with`). ``window`` and ``trail`` bound the
        in-flight instructions per core and the recently committed PCs per
        hardware thread (the latter need ``sim.pipeview_capacity``);
        ``registers`` reads stack and thread pointers; ``energy`` adds each
        core's energy so far (it computes the statistics, so it is slower).

        >>> c = sim.cores()                                            # doctest: +SKIP
        >>> [(k.core, k.ipc, k.stall.kind) for k in c.cores]           # doctest: +SKIP
        >>> c.contexts()[0].commit_pc                                  # doctest: +SKIP
        """
        return Cores.from_json(self._sim.cores(int(window), int(trail), bool(registers), bool(energy)))

    def pipeview(self, core: int = 0) -> List[Record]:
        """Recorded pipeline timelines (enable with ``sim.pipeview_capacity``)."""
        return Record.wrap(json.loads(self._sim.pipeview(core)))

    def written_files(self, core: int = 0, thread: int = 0) -> Dict[str, bytes]:
        """Files the program created or changed in its in-memory guest file
        system (``files=`` are the initial contents; the host is never
        written): guest path -> contents. Each hardware thread runs its own
        copy of the program with its own file system."""
        return dict(self._sim.written_files(core, thread))

    def write_files(self, out_dir: Union[str, Path], core: int = 0, thread: int = 0) -> int:
        """Write :meth:`written_files` under the host directory ``out_dir``,
        each at its guest path (``/out/r.txt`` -> ``out_dir/out/r.txt``);
        returns how many were written."""
        return self._sim.write_files(str(out_dir), core, thread)

    def kanata(self, path: Optional[Union[str, Path]] = None, core: int = 0) -> str:
        """Kanata log (Konata viewer); written to ``path`` if given."""
        text = self._sim.kanata(core)
        if path is not None:
            write_text(path, text)
        return text

    def __repr__(self) -> str:
        return f"Simulator({self.program!r}, config={self.config.name!r}, cycle={self.cycle})"


_STRUCT_CODES = {
    "u8": "B", "i8": "b", "u16": "H", "i16": "h", "u32": "I", "i32": "i",
    "u64": "Q", "i64": "q", "f32": "f", "f64": "d",
}


def _struct_code(dtype: str) -> str:
    try:
        return _STRUCT_CODES[dtype]
    except KeyError:
        raise ValueError(f"dtype must be one of {', '.join(_STRUCT_CODES)}") from None


def _io_kwargs(
    stdin: Union[bytes, str, None],
    env: Union[Dict[str, str], Sequence[str], None],
    files: Optional[Dict[str, Union[bytes, str, Path]]] = None,
) -> Dict[str, Any]:
    """Standard input, extra environment (``KEY=VALUE`` entries extending
    the default ``PATH=/usr/bin:/bin HOME=/ LANG=C``) and guest files (guest
    path -> contents as bytes, or a host file path read now: the initial
    contents of the guest's in-memory file system) for the core API."""
    kw: Dict[str, Any] = {}
    if files is not None:
        kw["files"] = {g: bytes(v) if isinstance(v, (bytes, bytearray)) else Path(v).read_bytes() for g, v in files.items()}
    if stdin is not None:
        kw["stdin"] = stdin.encode() if isinstance(stdin, str) else bytes(stdin)
    if env is not None:
        kw["env"] = [f"{k}={v}" for k, v in env.items()] if isinstance(env, dict) else [str(e) for e in env]
    return kw


def run(
    program: ProgramLike,
    config: Union[Config, str, Dict[str, Any], None] = None,
    args: Sequence[str] = (),
    stdin: Union[bytes, str, None] = None,
    env: Union[Dict[str, str], Sequence[str], None] = None,
    files: Optional[Dict[str, Union[bytes, str, Path]]] = None,
    out_dir: Union[str, Path, None] = None,
    **overrides: Any,
) -> Stats:
    """Simulate ``program`` and return :class:`Stats` (one-liner). With
    ``out_dir``, the files the program created or changed are written there
    at their guest paths."""
    sim = Simulator(program, config, args, stdin=stdin, env=env, files=files, **overrides)
    stats = sim.run()
    if out_dir is not None:
        sim.write_files(out_dir)
    return stats


def execute(
    program: ProgramLike,
    max_insts: Optional[int] = None,
    args: Sequence[str] = (),
    stdin: Union[bytes, str, None] = None,
    env: Union[Dict[str, str], Sequence[str], None] = None,
    files: Optional[Dict[str, Union[bytes, str, Path]]] = None,
    out_dir: Union[str, Path, None] = None,
) -> Tuple[int, Optional[int], str]:
    """Run functionally (no timing): returns ``(instructions, exit_code, output)``.
    With ``out_dir``, the files the program created or changed are written
    there at their guest paths."""
    p = Program.coerce(program)
    if "csv" in p.kind:
        raise ValueError("traces have no functional semantics")
    kw = dict(p.kind)
    if max_insts is not None:
        kw["max_insts"] = int(max_insts)
    if out_dir is not None:
        kw["out_dir"] = str(out_dir)
    kw.update(_io_kwargs(stdin, env, files))
    return _core.run_functional(args=list(args) or None, **kw)


def run_trace(path: Union[str, Path], config: Union[Config, str, Dict[str, Any], None] = "simpipe-mt", max_insts: int = 0, **overrides: Any) -> Stats:
    """Replay legacy gem5 CSV traces (a file or a directory of ``histtab_tid_*.csv``)."""
    cfg = _cfg(config, overrides)
    sim = _core.Simulation(cfg.to_json(indent=None), trace_path=str(path), trace_max=int(max_insts))
    return Stats.from_json(sim.run())


def assemble(source: str) -> Dict[str, Any]:
    """Assemble RISC-V source: ``{"sections": [(addr, bytes, exec)], "symbols": {...}, "entry": int}``."""
    return dict(_core.assemble_riscv(source))


def disassemble(word: int, pc: int = 0) -> str:
    """Disassemble one RISC-V instruction word."""
    return _core.disasm_riscv(int(word), int(pc))

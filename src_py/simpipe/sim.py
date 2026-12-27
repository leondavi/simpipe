"""CPU simulation front end."""

from __future__ import annotations

import json
import struct
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, TypeVar, Union, cast

from . import _core
from ._text import read_bytes, write_text
from .config import Config
from .stats import Cores, Record, Stats

if TYPE_CHECKING:  # pragma: no cover
    from .arch._base import Arch

ProgramLike = Union[str, Path, bytes, "Program"]

#: A guest address: an integer, or a symbol name with an optional offset
#: (``"counter"``, ``"table+16"``).
Address = Union[int, str]

_R = TypeVar("_R")


def _warn_run(stats: Stats) -> Stats:
    """Raise the run's warnings (``meta.warnings``, such as a warm-up that
    ran the program to its exit) as ``RuntimeWarning``."""
    meta = stats.get("meta")
    for w in (meta.get("warnings") if meta is not None else None) or ():
        warnings.warn(f"simpipe: {w}", RuntimeWarning, stacklevel=3)
    return stats


def _has_python_units(tree: Mapping[str, Any], gpu: bool = False) -> bool:
    """Whether a configuration tree may name ``python:`` custom units (a
    cheap check, so that ``simpipe.hw`` is imported only when needed; the
    engine's scan then lists them). The heterogeneous GPU of a CPU tree can
    only get units from a ``custom_units...`` key of ``gpu.set``."""
    units = tree.get("custom_units") if gpu else (tree.get("custom") or {}).get("units")
    if any("python:" in str(u.get("impl", "")) for u in units or [] if isinstance(u, dict)):
        return True
    return not gpu and any(
        str(kv).partition("=")[0].strip().split(".")[0] == "custom_units" for kv in (tree.get("gpu") or {}).get("set") or []
    )


def _hw_provider(
    tree: Mapping[str, Any], python_components: Optional[bool], components: Optional[Mapping[str, Any]], gpu: bool = False
) -> Any:
    """The ``simpipe.hw`` provider of a configuration with Python units
    (after the opt-in check), else None."""
    if not _has_python_units(tree, gpu):
        return None
    from .hw import _provider

    return _provider.setup(tree, python_components, components, gpu)


def _hw_call(provider: Any, f: Callable[..., _R], *args: Any, **kw: Any) -> _R:
    """``f(*args, **kw)``, raising a component's failure as a
    ``ComponentError`` chained from its exception."""
    if provider is None:
        return f(*args, **kw)
    try:
        return f(*args, **kw)
    except (RuntimeError, ValueError) as e:
        from .hw import _provider

        _provider.reraise(provider, e)
        raise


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


def _arch_components(config: Any, components: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    """``components`` plus the in-memory component classes of a
    ``simpipe.arch`` architecture given as the configuration (those named
    in ``components`` win)."""
    classes = getattr(config, "_component_classes", None)
    found = dict(classes()) if callable(classes) and hasattr(config, "to_config") else {}
    found.update(components or {})
    return found or None


def _named(name: str, gpu: bool = False) -> Any:
    """A configuration by name: a preset name as is, else the architecture
    of that name (:mod:`simpipe.arch.library`, as ``simpipe run -c NAME``
    takes it). ``ValueError`` names both kinds when there is neither."""
    presets = list(_core.gpu_presets()) if gpu else [n for n, _ in _core.presets()]
    if name in presets:
        return name
    from .arch import library

    kind = "gpu" if gpu else "cpu"
    archs = library.names(kind)
    if name in archs:
        return library.load(name)
    import difflib

    close = difflib.get_close_matches(name, presets + archs, n=3)
    hint = f"; did you mean {', '.join(close)}?" if close else ""
    what = "GPU" if gpu else "CPU"
    raise ValueError(
        f"unknown {what} preset or architecture `{name}`{hint} (presets: {', '.join(presets)}; "
        f"architectures: simpipe.arch.library.names({kind!r}), or build one with "
        f"simpipe.arch.{'GpuArch' if gpu else 'CpuArch'})"
    )


def _cfg(config: Union[Config, str, Dict[str, Any], "Arch", None], overrides: Dict[str, Any]) -> Config:
    if config is not None and not isinstance(config, (Config, str, dict)) and hasattr(config, "to_config"):
        config = config.to_config()  # a simpipe.arch architecture
    if config is None:
        cfg = Config.preset("ooo-medium")
    elif isinstance(config, Config):
        cfg = config.copy()
    elif isinstance(config, str):
        named = _named(config)
        cfg = Config.preset(named) if isinstance(named, str) else named.to_config()
    else:
        cfg = Config.from_dict(cast(Dict[str, Any], config))
    return cfg.update({k.replace("__", "."): v for k, v in overrides.items()})


class Simulator:
    """A CPU simulation.

    >>> sim = Simulator("prog.elf", "ooo-medium", ooo__rob_size=256)  # doctest: +SKIP
    >>> stats = sim.run()                                              # doctest: +SKIP
    >>> stats.ipc, stats.core.topdown                                  # doctest: +SKIP
    """

    def __init__(
        self,
        program: ProgramLike,
        config: Union[Config, str, Dict[str, Any], "Arch", None] = None,
        args: Sequence[str] = (),
        stdin: Union[bytes, str, None] = None,
        env: Union[Dict[str, str], Sequence[str], None] = None,
        files: Optional[Dict[str, Union[bytes, str, Path]]] = None,
        python_components: Optional[bool] = None,
        components: Optional[Mapping[str, Any]] = None,
        **overrides: Any,
    ):
        """Build a simulation of ``program`` (a :class:`Program`, a path,
        a bundled program name, ELF bytes or assembly text) on ``config`` (a
        :class:`Config`, a ``simpipe.arch`` architecture, a preset name or a
        partial dict; default ``ooo-medium``; a name may also be an
        architecture of :mod:`simpipe.arch.library`, as ``simpipe run -c``
        takes it).

        ``args`` is the guest's complete ``argv``, program name included
        (default: just the program's file name): ``args=["prog", "a",
        "b"]`` is ``simpipe run prog -- a b``, whose ``argv[0]`` the
        command line sets to the file name. ``stdin`` is its standard input
        (bytes or str), ``env`` extra ``KEY=VALUE`` environment entries (a
        dict or a list of such strings) and ``files`` read-only guest files
        (guest path -> bytes or a host path). Keyword overrides use ``__``
        for dots (``ooo__rob_size=256``).

        A configuration with Python custom units (``python:`` in
        ``custom.units``) needs ``python_components=True`` (or
        :func:`simpipe.hw.enable`); ``components`` maps unit names to
        component classes defined in memory (a notebook), which replace the
        units' ``impl``."""
        if isinstance(config, str):
            config = _named(config)  # an architecture keeps its component classes
        components = _arch_components(config, components)
        self.config = _cfg(config, overrides)
        self.program = Program.coerce(program)
        self._args = _argv(args)
        self._io = _io_kwargs(stdin, env, files)
        self._python_components = python_components
        self._components = dict(components) if components else None
        self._hw: Any = None
        self._sim = self._build()

    def _build(self) -> Any:
        self._hw = _hw_provider(self.config.to_dict(), self._python_components, self._components)
        kw: Dict[str, Any] = {} if self._hw is None else {"hw": self._hw}
        return _hw_call(
            self._hw,
            _core.Simulation,
            self.config.to_json(indent=None),
            args=list(self._args) or None,
            **self._io,
            **self.program.kind,
            **kw,
        )

    # ------------------------------------------------------------ control
    def run(self) -> Stats:
        """Run to completion (or a stop condition) and return statistics.

        The run goes in steps of about 50 ms of host time; between them the
        simulation is free for other threads (``cycle``, ``stats``, memory).
        Ctrl-C interrupts the run with ``KeyboardInterrupt`` within a step;
        calling :meth:`run` again continues where it stopped, with the same
        results as an uninterrupted run."""
        return _warn_run(Stats.from_json(_hw_call(self._hw, self._sim.run)))

    def interrupt(self) -> None:
        """Make the :meth:`run` in progress (or the next one) stop with
        ``KeyboardInterrupt``, as Ctrl-C does, from any thread: Ctrl-C
        reaches only runs on the main thread. :meth:`run` continues
        afterwards where it stopped."""
        self._sim.interrupt()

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
        while _hw_call(self._hw, self._sim.step, every):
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
        With fewer than two measured units there is no estimate: those
        fields are ``None`` and a ``RuntimeWarning`` says how to get more
        units (a smaller interval or detailed warm-up, or more instructions).
        A unit below 100 instructions, or an interval shorter than the unit
        plus the detailed warm-up, is raised to that minimum with a
        ``RuntimeWarning``; ``requested_unit_insts`` and
        ``requested_interval_insts`` keep the values asked for.
        """
        if unit is not None or interval is not None or warmup is not None:
            if unit is not None:
                self.config["sim.sampling.unit_insts"] = int(unit)
            if interval is not None:
                self.config["sim.sampling.interval_insts"] = int(interval)
            if warmup is not None:
                self.config["sim.sampling.detail_warmup_insts"] = int(warmup)
            self._sim = self._build()
        res: Record = json.loads(_hw_call(self._hw, self._sim.run_sampled), object_hook=Record)
        import warnings

        raised = [
            f"{name} {res[f'requested_{key}']} raised to {res[key]} instructions"
            for name, key in (("unit", "unit_insts"), ("interval", "interval_insts"))
            if res.get(f"requested_{key}", 0) not in (0, res.get(key))
        ]
        if raised:
            warnings.warn(
                "sampling " + "; ".join(raised) + " (a unit is at least 100 instructions, an interval at least the "
                "unit plus the detailed warm-up)",
                RuntimeWarning,
                stacklevel=2,
            )
        if res.get("ipc_estimate") is None:
            warnings.warn(
                f"too few sample units for an estimate: {res.get('units', 0)} measured, at least 2 needed; lower the "
                "interval (sim.sampling.interval_insts) or the detailed warm-up (sim.sampling.detail_warmup_insts), "
                "or run more instructions",
                RuntimeWarning,
                stacklevel=2,
            )
        return res

    def step(self, cycles: int = 1) -> bool:
        """Advance up to ``cycles`` cycles; returns ``True`` while running.
        A long step goes in pieces of about 50 ms of host time: Ctrl-C
        raises ``KeyboardInterrupt`` between them and leaves the simulation
        where it stopped."""
        return _hw_call(self._hw, self._sim.step, int(cycles))

    def run_until(self, insts: int, chunk: int = 10_000) -> Stats:
        """Run until at least ``insts`` instructions committed (or done),
        in steps of ``chunk`` cycles (at least 1)."""
        chunk = int(chunk)
        if chunk <= 0:
            raise ValueError("chunk must be a positive number of cycles")
        while not self._sim.done and self._sim.committed < insts:
            _hw_call(self._hw, self._sim.step, chunk)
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


def _argv(args: Sequence[str]) -> List[str]:
    """The guest's argv from ``args``: a sequence of strings (a single str
    would be split into characters, so it is refused)."""
    if isinstance(args, str):
        raise TypeError(
            f"args must be a list of strings (the complete argv, program name first), not a str: "
            f"for example args={args.split()!r}"
        )
    if isinstance(args, (bytes, bytearray)):
        raise TypeError(f"args must be a list of strings, not {type(args).__name__}")
    out = list(args)
    for a in out:
        if not isinstance(a, str):
            raise TypeError(f"args must be strings; got {a!r} ({type(a).__name__})")
    return out


def _io_kwargs(
    stdin: Union[bytes, str, None],
    env: Union[Dict[str, str], Sequence[str], None],
    files: Optional[Dict[str, Union[bytes, str, Path]]] = None,
) -> Dict[str, Any]:
    """Standard input, extra environment (``KEY=VALUE`` entries extending
    the default ``PATH=/usr/bin:/bin HOME=/ LANG=C``) and guest files (guest
    path -> contents as bytes, or a host file path read now: the initial
    contents of the guest's in-memory file system) for the core API. Inputs
    of other types are refused, not converted."""
    kw: Dict[str, Any] = {}
    if files is not None:
        kw["files"] = {g: bytes(v) if isinstance(v, (bytes, bytearray)) else read_bytes(v) for g, v in files.items()}
    if stdin is not None:
        if isinstance(stdin, str):
            kw["stdin"] = stdin.encode()
        elif isinstance(stdin, (bytes, bytearray, memoryview)):
            kw["stdin"] = bytes(stdin)
        else:
            raise TypeError(f"stdin must be bytes or str, not {type(stdin).__name__}")
    if env is not None:
        if isinstance(env, dict):
            for k in env:
                if not isinstance(k, str) or not k or "=" in k:
                    raise ValueError(f"env: {k!r} is not a variable name (a non-empty string without '=')")
            kw["env"] = [f"{k}={v}" for k, v in env.items()]
        elif isinstance(env, (str, bytes)):
            raise TypeError("env must be a dict or a list of KEY=VALUE strings, not a single string")
        else:
            entries = list(env)
            for e in entries:
                if not isinstance(e, str) or "=" not in e:
                    raise ValueError(f"env entries must be KEY=VALUE strings, got {e!r}")
            kw["env"] = entries
    return kw


def run(
    program: ProgramLike,
    config: Union[Config, str, Dict[str, Any], None] = None,
    args: Sequence[str] = (),
    stdin: Union[bytes, str, None] = None,
    env: Union[Dict[str, str], Sequence[str], None] = None,
    files: Optional[Dict[str, Union[bytes, str, Path]]] = None,
    out_dir: Union[str, Path, None] = None,
    python_components: Optional[bool] = None,
    components: Optional[Mapping[str, Any]] = None,
    **overrides: Any,
) -> Stats:
    """Simulate ``program`` and return :class:`Stats` (one-liner). With
    ``out_dir``, the files the program created or changed are written there
    at their guest paths. ``python_components`` and ``components`` are
    those of :class:`Simulator`."""
    sim = Simulator(
        program,
        config,
        args,
        stdin=stdin,
        env=env,
        files=files,
        python_components=python_components,
        components=components,
        **overrides,
    )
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
    ``args`` is the complete guest argv, as for :class:`Simulator`. With
    ``out_dir``, the files the program created or changed are written there
    at their guest paths."""
    p = Program.coerce(program)
    if "csv" in p.kind:
        raise ValueError("traces have no functional semantics")
    if "checkpoint" in p.kind:
        raise ValueError("a checkpoint runs with timing: use Simulator(Program.checkpoint(data), ...)")
    kw = dict(p.kind)
    if max_insts is not None:
        kw["max_insts"] = int(max_insts)
    if out_dir is not None:
        kw["out_dir"] = str(out_dir)
    kw.update(_io_kwargs(stdin, env, files))
    return _core.run_functional(args=_argv(args) or None, **kw)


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

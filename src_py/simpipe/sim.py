"""CPU simulation front end."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from . import _core
from .config import Config
from .stats import Record, Stats

ProgramLike = Union[str, Path, bytes, "Program"]


class Program:
    """A program to simulate.

    Use one of the constructors:

    * ``Program.file(path)`` — ELF (RISC-V / x86-64), x86-64 ``.o``,
      RISC-V assembly (``.s``) or a legacy gem5 ``.csv`` trace.
    * ``Program.asm(source)`` — RISC-V assembly text (built-in assembler).
    * ``Program.elf(data)`` — ELF bytes.
    * ``Program.x86(code)`` — raw x86-64 machine code.
    """

    def __init__(self, **kind: Any):
        if len(kind) != 1:
            raise ValueError("Program needs exactly one source")
        self.kind = kind

    @classmethod
    def file(cls, path: Union[str, Path]) -> "Program":
        return cls(path=str(path))

    @classmethod
    def asm(cls, source: str) -> "Program":
        return cls(asm=source)

    @classmethod
    def elf(cls, data: bytes) -> "Program":
        return cls(elf=bytes(data))

    @classmethod
    def x86(cls, code: bytes) -> "Program":
        return cls(x86_code=bytes(code))

    @classmethod
    def coerce(cls, p: ProgramLike) -> "Program":
        if isinstance(p, Program):
            return p
        if isinstance(p, (bytes, bytearray)):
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
        """Run to completion (or a stop condition) and return statistics."""
        return Stats.from_json(self._sim.run())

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
        return Stats.from_json(self._sim.stats())

    @property
    def cycle(self) -> int:
        return self._sim.cycle

    @property
    def done(self) -> bool:
        return self._sim.done

    @property
    def committed(self) -> int:
        return self._sim.committed

    @property
    def output(self) -> str:
        """Program stdout/stderr (thread 0)."""
        return self._sim.output()

    def report(self) -> str:
        return self._sim.report()

    def regs(self, core: int = 0, thread: int = 0) -> Dict[str, int]:
        return dict(self._sim.regs(core, thread))

    def pc(self, core: int = 0, thread: int = 0) -> int:
        return self._sim.pc(core, thread)

    def disasm(self, pc: Optional[int] = None, n: int = 16) -> List[Tuple[int, str]]:
        return list(self._sim.disasm(self.pc() if pc is None else pc, n))

    def symbols(self) -> Dict[str, int]:
        return dict(self._sim.symbols())

    def pipeview(self, core: int = 0) -> List[Record]:
        """Recorded pipeline timelines (enable with ``sim.pipeview_capacity``)."""
        return Record.wrap(json.loads(self._sim.pipeview(core)))

    def kanata(self, path: Optional[Union[str, Path]] = None, core: int = 0) -> str:
        """Kanata log (Konata viewer); written to ``path`` if given."""
        text = self._sim.kanata(core)
        if path is not None:
            Path(path).write_text(text)
        return text

    def __repr__(self) -> str:
        return f"Simulator({self.program!r}, config={self.config.name!r}, cycle={self.cycle})"


def _io_kwargs(
    stdin: Union[bytes, str, None],
    env: Union[Dict[str, str], Sequence[str], None],
    files: Optional[Dict[str, Union[bytes, str, Path]]] = None,
) -> Dict[str, Any]:
    """Standard input, extra environment (``KEY=VALUE`` entries extending
    the default ``PATH=/usr/bin:/bin HOME=/ LANG=C``) and read-only guest
    files (guest path -> contents as bytes, or a host file path read now)
    for the core API."""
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
    **overrides: Any,
) -> Stats:
    """Simulate ``program`` and return :class:`Stats` (one-liner)."""
    return Simulator(program, config, args, stdin=stdin, env=env, files=files, **overrides).run()


def execute(
    program: ProgramLike,
    max_insts: Optional[int] = None,
    args: Sequence[str] = (),
    stdin: Union[bytes, str, None] = None,
    env: Union[Dict[str, str], Sequence[str], None] = None,
    files: Optional[Dict[str, Union[bytes, str, Path]]] = None,
) -> Tuple[int, Optional[int], str]:
    """Run functionally (no timing): returns ``(instructions, exit_code, output)``."""
    p = Program.coerce(program)
    if "csv" in p.kind:
        raise ValueError("traces have no functional semantics")
    kw = dict(p.kind)
    if max_insts is not None:
        kw["max_insts"] = int(max_insts)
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

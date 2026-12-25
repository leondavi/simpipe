"""Checkpoints, basic-block vectors and SimPoint.

Save a program's architectural state at an instruction count or at its
region-of-interest marker, continue it under any configuration, and
simulate a long program from a few weighted SimPoint intervals::

    import simpipe as sp

    # Save the state after 5 million instructions and continue it on two cores.
    data, = sp.checkpoint("prog.elf", at=[5_000_000], out="prog-{at}.ckpt")
    small = sp.run(sp.Program.checkpoint(data), "inorder-scalar", sim__max_insts=1_000_000)
    large = sp.run("prog-5000000.ckpt", "ooo-large", sim__max_insts=1_000_000)

    # SimPoint: vectors, then (with the SimPoint tool) points and weights.
    sp.bbv("prog.elf", interval=10_000_000, out="prog.bb")
    sp.checkpoint_simpoints("prog.elf", "prog.simpoints", "prog.weights",
                            interval=10_000_000, warmup=1_000_000, out_dir="points")
    result = sp.run_simpoints("points", "ooo-large")
    print(result["weighted_cpi"])
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from . import _core
from ._text import read_text, write_text
from .config import Config
from .sim import Program, ProgramLike, _cfg, _io_kwargs

__all__ = ["bbv", "checkpoint", "checkpoint_simpoints", "run_simpoints"]


def _kind(program: ProgramLike) -> Dict[str, Any]:
    p = Program.coerce(program)
    if "csv" in p.kind or "checkpoint" in p.kind:
        raise ValueError("only programs can be run functionally (not traces or checkpoints)")
    return dict(p.kind)


def checkpoint(
    program: ProgramLike,
    at: Sequence[Union[int, str]],
    out: Union[str, Path, Sequence[Union[str, Path]], None] = None,
    args: Sequence[str] = (),
    stdin: Union[bytes, str, None] = None,
    env: Union[Dict[str, str], Sequence[str], None] = None,
    files: Optional[Dict[str, Union[bytes, str, Path]]] = None,
    vlen: int = 128,
    line_bytes: int = 64,
) -> List[bytes]:
    """Run ``program`` functionally and save its state at each position of
    ``at`` (instruction counts, or ``"roi"`` for the region-of-interest
    marker). Returns the checkpoint files' contents in the order of ``at``.

    ``out`` writes them too: a list of paths, or one path, containing
    ``{at}`` when there are several positions. ``vlen`` and ``line_bytes``
    are the RISC-V vector length and cache-block size the checkpoints will
    be restored with (``vector.vlen``, ``mem.l1d.line_bytes``)."""
    data = _core.checkpoint(
        [str(a) for a in at], args=list(args) or None, vlen=int(vlen), line_bytes=int(line_bytes), **_io_kwargs(stdin, env, files), **_kind(program)
    )
    if out is not None:
        if isinstance(out, (str, Path)):
            if len(at) > 1 and "{at}" not in str(out):
                raise ValueError("several positions: out must contain {at}")
            paths = [str(out).replace("{at}", str(a)) for a in at]
        else:
            paths = [str(o) for o in out]
            if len(paths) != len(at):
                raise ValueError("out must name one file per position")
        for p, d in zip(paths, data):
            Path(p).write_bytes(d)
    return list(data)


def bbv(
    program: ProgramLike,
    interval: int,
    out: Union[str, Path, None] = None,
    max_insts: Optional[int] = None,
    args: Sequence[str] = (),
    stdin: Union[bytes, str, None] = None,
    env: Union[Dict[str, str], Sequence[str], None] = None,
    files: Optional[Dict[str, Union[bytes, str, Path]]] = None,
) -> str:
    """SimPoint basic-block vectors (``.bb`` text) of a functional run, one
    line per ``interval`` instructions; ``out`` also writes them to a file."""
    kw = _kind(program)
    if max_insts is not None:
        kw["max_insts"] = int(max_insts)
    text, _insts, _intervals, _blocks = _core.bbv(int(interval), args=list(args) or None, **_io_kwargs(stdin, env, files), **kw)
    if out is not None:
        write_text(out, text)
    return text


def _text(v: Union[str, Path]) -> str:
    """File contents if ``v`` names an existing file, else ``v`` itself."""
    p = Path(v)
    if "\n" not in str(v) and p.exists():
        return read_text(p)
    return str(v)


def checkpoint_simpoints(
    program: ProgramLike,
    simpoints: Union[str, Path],
    weights: Union[str, Path],
    interval: int,
    out_dir: Union[str, Path],
    warmup: int = 0,
    args: Sequence[str] = (),
    stdin: Union[bytes, str, None] = None,
    env: Union[Dict[str, str], Sequence[str], None] = None,
    files: Optional[Dict[str, Union[bytes, str, Path]]] = None,
    vlen: int = 128,
    line_bytes: int = 64,
) -> Dict[str, Any]:
    """Save one checkpoint per SimPoint simulation point into ``out_dir``
    with the plan ``simpoints.json``. ``simpoints`` and ``weights`` are the
    SimPoint tool's output files (paths or their text); ``vlen`` and
    ``line_bytes`` are the RISC-V vector length and cache-block size the
    points will run with. Returns the plan."""
    plan = _core.checkpoint_simpoints(
        _text(simpoints),
        _text(weights),
        int(interval),
        str(out_dir),
        warmup=int(warmup),
        args=list(args) or None,
        vlen=int(vlen),
        line_bytes=int(line_bytes),
        **_io_kwargs(stdin, env, files),
        **_kind(program),
    )
    return json.loads(plan)


def run_simpoints(
    out_dir: Union[str, Path],
    config: Union[Config, str, Dict[str, Any], None] = None,
    jobs: int = 0,
    **overrides: Any,
) -> Dict[str, Any]:
    """Simulate the points of a :func:`checkpoint_simpoints` directory under
    ``config`` and combine them: ``weighted_cpi``, ``weighted_ipc`` and the
    per-point ``points``. ``jobs`` host threads (0: all); results do not
    depend on it."""
    cfg = _cfg(config, overrides)
    return json.loads(_core.run_simpoints(str(out_dir), cfg.to_json(indent=None), jobs=int(jobs)))

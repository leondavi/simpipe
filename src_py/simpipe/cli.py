"""``python -m simpipe`` / ``simpipe-py`` command line."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import __version__, _core
from .config import Config, _kind_first, _parse_setting, gpu_presets, presets
from .gpu import Device, Kernel
from .sim import Simulator, execute, run_trace
from .stats import table
from ._pipe import closed_pipe
from ._text import write_text
from .sweep import sweep


def _config(args) -> Config:
    """The configuration of ``-p``, ``-c`` and ``-s``, read as ``simpipe``
    reads them: ``-c`` is a JSON or TOML file merged over its own ``preset``,
    else ``-p``, or the name of an architecture (``simpipe arch list``)."""
    if args.config:
        cfg = Config(json.loads(_core.cpu_config_arg(args.config, args.preset)))
    else:
        cfg = Config.preset(args.preset)
    sets = []
    for kv in args.set or []:
        k, eq, v = kv.partition("=")
        if not eq or not k.strip():
            raise ValueError(f"--set expects KEY=VALUE, got `{kv}`")
        sets.append((k.strip(), _parse_setting(v.strip())))
    for k, v in _kind_first(sets):
        cfg.set(k, v)
    if getattr(args, "max_insts", None):
        cfg["sim.max_insts"] = args.max_insts
    return cfg


def _split_values(text: str) -> List[str]:
    """The values of a ``--param KEY=V1,V2,...`` list, split at the commas
    that are not inside a JSON object, array or string (as ``simpipe
    sweep`` splits them), so ``{"kind":"stride","degree":4}`` stays whole."""
    vals: List[str] = []
    cur: List[str] = []
    depth, in_str, escaped = 0, False, False
    for ch in text:
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
            if depth < 0:
                raise ValueError(f"--param values `{text}`: unbalanced brackets")
        elif ch == "," and depth == 0:
            vals.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    if in_str or depth != 0:
        raise ValueError(f"--param values `{text}`: {'unterminated string' if in_str else 'unbalanced brackets'}")
    vals.append("".join(cur).strip())
    return vals


def _sweep_axes(specs: List[str], base: Config) -> Dict[str, List[Any]]:
    """The ``--param`` axes, checked before anything runs: a missing name or
    value, a parameter given twice or an unknown parameter fails here;
    values that do not suit the machine fail their own runs."""
    axes: Dict[str, List[Any]] = {}
    for p in specs:
        k, eq, vs = p.partition("=")
        k = k.strip()
        if not eq:
            raise ValueError(f"--param expects KEY=V1,V2, got `{p}`")
        if not k:
            raise ValueError(f"--param `{p}`: no parameter name before `=`")
        if k in axes:
            raise ValueError(f"--param {k} is given twice")
        vals = _split_values(vs)
        if any(not v for v in vals):
            raise ValueError(f"--param `{p}`: empty value")
        parsed = [_parse_setting(v) for v in vals]
        for text, v in zip(vals, parsed):
            try:
                base.copy().set(k, v)
            except (KeyError, ValueError) as e:
                raise ValueError(f"--param {k}={text}: {_message(e)}") from None
        axes[k] = parsed
    return axes


def _message(e: BaseException) -> str:
    """An exception's message without the quotes ``str()`` gives a KeyError."""
    if isinstance(e, KeyError) and len(e.args) == 1 and isinstance(e.args[0], str):
        return e.args[0]
    return str(e)


def main(argv: Optional[List[str]] = None) -> int:
    """Entry point of the ``simpipe-py`` command; returns the exit status."""
    args = sys.argv[1:] if argv is None else argv
    if args[:1] == ["delegate"]:
        # Hidden: the `simpipe` CLI and the desktop app run architectures
        # with Python components through it (see simpipe.hw._delegate).
        from .hw._delegate import main as delegate_main

        return delegate_main()
    # Program output may hold characters the console or pipe encoding lacks
    # (a legacy code page on Windows): replace them instead of failing.
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(errors="replace")
            except (ValueError, OSError):  # pragma: no cover - a detached stream
                pass
    try:
        code = _main(argv)
        # Flush here, where a reader that has gone can still be handled.
        sys.stdout.flush()
        return code
    except KeyboardInterrupt:
        _quiet_stdout()
        print("simpipe-py: interrupted", file=sys.stderr)
        return 130
    except OSError as e:
        if closed_pipe(e, _stdout_fd()):
            # `simpipe-py ... | head`: the reader has gone. Point stdout at
            # the null device so the interpreter's final flush cannot fail
            # again.
            _quiet_stdout()
            return 0
        print(f"simpipe-py: {e}", file=sys.stderr)
        return 2
    except (ValueError, KeyError, RuntimeError) as e:
        print(f"simpipe-py: {_message(e)}", file=sys.stderr)
        return 2


def _stdout_fd() -> Optional[int]:
    try:
        return sys.stdout.fileno()
    except (OSError, ValueError, AttributeError):
        return None


def _quiet_stdout() -> None:
    """Send whatever is left in stdout's buffer, and later writes, to the
    null device (a broken pipe or an interrupt mid-write)."""
    try:
        with open(os.devnull, "w", encoding="utf-8") as devnull:
            os.dup2(devnull.fileno(), sys.stdout.fileno())
    except (OSError, ValueError, AttributeError):  # pragma: no cover - no real stdout
        pass


def _main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="simpipe-py", description="simpipe CPU/GPU simulator (Python front end)")
    ap.add_argument("--version", action="version", version=f"simpipe {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def cfg_args(p):
        p.add_argument("-p", "--preset", default="ooo-medium")
        p.add_argument("-c", "--config")
        p.add_argument("-s", "--set", action="append", metavar="KEY=VALUE")
        p.add_argument("--max-insts", type=int)

    r = sub.add_parser("run", help="simulate a program")
    r.add_argument("program")
    cfg_args(r)
    r.add_argument("--json", metavar="FILE", help="write the statistics as JSON to FILE (`-`: standard output)")

    e = sub.add_parser("exec", help="run functionally (no timing)")
    e.add_argument("program")

    t = sub.add_parser("trace", help="replay legacy gem5 CSV traces")
    t.add_argument("path")
    cfg_args(t)
    t.set_defaults(preset="simpipe-mt")

    s = sub.add_parser("sweep", help="parameter sweep")
    s.add_argument("program")
    cfg_args(s)
    s.add_argument("--param", action="append", required=True, metavar="KEY=V1,V2")
    s.add_argument("-j", "--jobs", type=int)

    g = sub.add_parser("gpu", help="run a SIMT kernel with simple buffers")
    g.add_argument("kernel")
    g.add_argument("-p", "--preset", default="edu-small")
    g.add_argument("--grid", type=int, default=1, help="number of work-groups (WGs)")
    g.add_argument("--block", "--wg", dest="block", type=int, default=32, help="work-group (WG) size in threads")
    g.add_argument("--n", type=int, default=1024, help="elements per buffer")
    g.add_argument("--buffers", type=int, default=2, help="number of f32 buffers (iota initialized)")
    g.add_argument("--scalar", action="append", default=[])

    sub.add_parser("presets", help="list presets")
    # Program arguments follow `--`, so options may come before or after
    # the program, as in the `simpipe` CLI.
    argv = list(sys.argv[1:] if argv is None else argv)
    prog_args: List[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, prog_args = argv[:i], argv[i + 1 :]
    a = ap.parse_args(argv)

    if a.cmd == "presets":
        print(table([{"preset": n, "description": d} for n, d in presets()]))
        print("\nGPU presets:", ", ".join(gpu_presets()))
        return 0
    if a.cmd == "run":
        # argv[0] is the file name only, as in the `simpipe` CLI.
        sim = Simulator(a.program, _config(a), args=[Path(a.program).name, *prog_args])
        st = sim.run()
        # With `--json -` the JSON has standard output to itself and the
        # program output moves to standard error, as in the `simpipe` CLI.
        to_stdout = a.json == "-"
        out = sys.stderr if to_stdout else sys.stdout
        out.write(sim.output)
        out.flush()  # program output comes before the report, also through a pipe
        sys.stderr.write(sim.report())
        if to_stdout:
            sys.stderr.flush()
            sys.stdout.write(json.dumps(st, indent=2) + "\n")
        elif a.json:
            write_text(a.json, json.dumps(st, indent=2))
        return int(st.get("exit_code") or 0) & 0xFF
    if a.cmd == "exec":
        # argv[0] is the file name only, as in the `simpipe` CLI.
        n, code, out = execute(a.program, args=[Path(a.program).name, *prog_args])
        sys.stdout.write(out)
        sys.stdout.flush()
        print(f"[{n} instructions, exit code {'none' if code is None else code}]", file=sys.stderr)
        return int(code or 0) & 0xFF
    if a.cmd == "trace":
        st = run_trace(a.path, _config(a))
        print(st.summary())
        return 0
    if a.cmd == "sweep":
        base = _config(a)
        params = _sweep_axes(a.param, base)
        rows = sweep(a.program, base, params, jobs=a.jobs, args=[Path(a.program).name, *prog_args])
        for row in rows:
            row["error"] = row.get("error") or ""
            for key in params:
                # Values as given (a JSON object as JSON, not a Python dict).
                if not isinstance(row.get(key), (str, int, float)):
                    row[key] = json.dumps(row.get(key), separators=(",", ":"))
        print(table(rows, list(params) + ["ipc", "cycles", "branch_mpki", "l1d_miss_rate", "error"]))
        failed = sum(1 for r in rows if r.get("error"))
        if failed:
            # As `simpipe sweep`: a point that failed makes the status 2.
            print(f"simpipe-py: {failed} of {len(rows)} runs failed (see the error column)", file=sys.stderr)
            return 2
        return 0
    if a.cmd == "gpu":
        dev = Device(a.preset)
        k = Kernel.from_file(a.kernel)
        bufs = [dev.array([float(i) for i in range(a.n)], "f32") for _ in range(a.buffers)]
        scalars = [_parse_setting(s) for s in a.scalar]
        gst = dev.launch(k, a.grid, a.block, [*bufs, *scalars])
        print(json.dumps({k: gst[k] for k in ("cycles", "ipc") if k in gst}, indent=2))
        for i, b in enumerate(bufs):
            print(f"buffer {i}: {list(b.read(8, numpy=False))}")
        return 0
    return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

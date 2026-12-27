"""``python -m simpipe`` / ``simpipe-py`` command line."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Optional

from . import __version__
from .config import Config, _kind_first, _parse_setting, gpu_presets, presets
from .gpu import Device, Kernel
from .sim import Simulator, execute, run_trace
from .stats import table
from ._pipe import closed_pipe
from ._text import read_text, write_text
from .sweep import sweep


def _config(args) -> Config:
    if args.config:
        # A file without a `preset` of its own applies over --preset.
        p = Path(args.config)
        if p.suffix.lower() == ".toml":
            try:
                import tomllib  # type: ignore[import-not-found]
            except ModuleNotFoundError:  # pragma: no cover
                import tomli as tomllib  # type: ignore[no-redef]
            data = tomllib.loads(read_text(p))
        else:
            data = json.loads(read_text(p))
        data.setdefault("preset", args.preset)
        cfg = Config.from_dict(data)
    else:
        cfg = Config.preset(args.preset)
    sets = [kv.partition("=") for kv in args.set or []]
    for k, v in _kind_first((k.strip(), _parse_setting(v.strip())) for k, _, v in sets):
        cfg.set(k, v)
    if getattr(args, "max_insts", None):
        cfg["sim.max_insts"] = args.max_insts
    return cfg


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
        print(f"simpipe-py: {e}", file=sys.stderr)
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
    r.add_argument("--json")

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
        sys.stdout.write(sim.output)
        sys.stdout.flush()  # program output comes before the report, also through a pipe
        sys.stderr.write(sim.report())
        if a.json:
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
        params = {}
        for p in a.param:
            k, _, vs = p.partition("=")
            params[k] = [_parse_setting(v) for v in vs.split(",")]
        rows = sweep(a.program, _config(a), params, jobs=a.jobs, args=[Path(a.program).name, *prog_args])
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

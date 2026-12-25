#!/usr/bin/env python3
"""Run the parallel benchmark suite (par-*) on 1 to 16 cores and print
speedup, parallel efficiency, coherence misses and interconnect traffic.

    python3 examples/multicore/run_suite.py                 # all programs, 1..16 cores
    python3 examples/multicore/run_suite.py --size test     # small inputs, quick
    python3 examples/multicore/run_suite.py --programs matmul,stream --cores 1,2,4,8
    python3 examples/multicore/run_suite.py --isa x86 --noc none --markdown

Every program runs as one multithreaded process (``sim.multithreaded``)
with as many threads as cores. Speedups use the cycles of each program's
region of interest (its parallel phase, between its ``par_roi`` markers),
so the serial set-up and checking do not count; ``--region program`` uses
whole runs instead. Each program prints a checksum that does not depend on
the thread count: the script checks that every run printed ``ok`` and the
same checksum.

Requires the simpipe Python package (``pip install simpipe`` or ``maturin
develop``).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Sequence, Tuple

import simpipe as sp

# name: (program, arguments after the thread count at the test size, at the default size)
SUITE: Dict[str, Tuple[str, Sequence[str], Sequence[str]]] = {
    "matmul": ("par-matmul", ["24"], ["64"]),
    "histogram-atomic": ("par-histogram", ["4000", "atomic"], ["40000", "atomic"]),
    "histogram-private": ("par-histogram", ["4000", "private"], ["40000", "private"]),
    "stencil": ("par-stencil", ["32", "4"], ["64", "16"]),
    "locks-mutex": ("par-locks", ["800", "mutex"], ["8000", "mutex"]),
    "locks-spin": ("par-locks", ["800", "spin"], ["8000", "spin"]),
    "locks-atomic": ("par-locks", ["800", "atomic"], ["8000", "atomic"]),
    "rwlock": ("par-rwlock", ["400", "90"], ["4000", "90"]),
    "workqueue": ("par-workqueue", ["64"], ["600"]),
    "stream": ("par-stream", ["16384", "1"], ["262144", "2"]),
    "firsttouch-serial": ("par-firsttouch", ["4096", "serial", "1"], ["32768", "serial", "1"]),
    "firsttouch-parallel": ("par-firsttouch", ["4096", "parallel", "1"], ["32768", "parallel", "1"]),
}

CHECKSUM = re.compile(r"checksum ([0-9a-f]{16}) (ok|WRONG)\s*$")


def run_one(name: str, args: argparse.Namespace) -> Tuple[str, Any]:
    prog, small, full = SUITE[name]
    rest = list(small if args.size == "test" else full)
    if args.isa == "x86":
        prog = "x86/" + prog
    params: Dict[str, Any] = {}
    if args.noc != "none":
        params["mem.noc.topology"] = args.noc
    res = sp.sweep_cores(
        prog,
        cores=args.cores,
        config=args.config,
        args=["{n}"] + rest,
        region=args.region,
        jobs=len(args.cores),
        params=params,
    )
    return name, res


def check(name: str, res: Any) -> List[str]:
    """Problems with a program's runs: a failed self-check, or checksums
    that differ between core counts."""
    problems, sums = [], set()
    for r in res:
        m = CHECKSUM.search(r["output"])
        if not m or m.group(2) != "ok" or r["exit_code"] != 0:
            problems.append(f"{name} on {r['cores']} cores: {r['output'].strip()!r} (exit {r['exit_code']})")
        elif m:
            sums.add(m.group(1))
    if len(sums) > 1:
        problems.append(f"{name}: checksums differ between core counts: {sorted(sums)}")
    return problems


def grid(title: str, results: Dict[str, Any], cores: Sequence[int], cell, markdown: bool, extra=None) -> str:
    """A table with one row per program and one column per core count."""
    head = ["program"] + [str(n) for n in cores] + ([extra[0]] if extra else [])
    rows = []
    for name, res in results.items():
        by_n = {r["cores"]: r for r in res}
        row = [name] + [cell(by_n[n]) if n in by_n else "-" for n in cores]
        if extra:
            row.append(extra[1](res))
        rows.append(row)
    if markdown:
        out = [f"**{title}**", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        out += ["| " + " | ".join(r) + " |" for r in rows]
        return "\n".join(out) + "\n"
    widths = [max(len(head[i]), *(len(r[i]) for r in rows)) for i in range(len(head))]
    fmt = lambda r: "  ".join(c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(r, widths)))
    return "\n".join([title, fmt(head), "  ".join("-" * w for w in widths)] + [fmt(r) for r in rows]) + "\n"


def main(argv: Sequence[str] = ()) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cores", default="1,2,4,8,16", help="core counts (default 1,2,4,8,16)")
    ap.add_argument("--config", default="ooo-medium", help="CPU preset (default ooo-medium)")
    ap.add_argument("--isa", choices=["riscv", "x86"], default="riscv")
    ap.add_argument("--noc", choices=["mesh", "ring", "crossbar", "none"], default="mesh",
                    help="interconnect topology (default mesh; none: the L3 without a network)")
    ap.add_argument("--size", choices=["test", "default"], default="default", help="input sizes")
    ap.add_argument("--programs", default=",".join(SUITE), help="comma-separated subset of: " + ", ".join(SUITE))
    ap.add_argument("--region", choices=["auto", "roi", "program"], default="auto",
                    help="cycles for the speedup: the region of interest (auto, roi) or whole runs (program)")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4, help="host threads (default: all CPUs)")
    ap.add_argument("--json", metavar="FILE", help="write the results as JSON to FILE (- for standard output)")
    ap.add_argument("--markdown", action="store_true", help="print Markdown tables")
    args = ap.parse_args(list(argv) or None)
    args.cores = [int(c) for c in args.cores.split(",")]
    names = [p.strip() for p in args.programs.split(",") if p.strip()]
    unknown = [n for n in names if n not in SUITE]
    if unknown:
        ap.error(f"unknown programs {unknown} (choose from {', '.join(SUITE)})")

    outer = max(1, args.jobs // max(len(args.cores), 1))
    with ThreadPoolExecutor(max_workers=outer) as ex:
        results = dict(ex.map(lambda n: run_one(n, args), names))

    problems = [p for n, r in results.items() for p in check(n, r)]
    out = sys.stderr if args.json == "-" else sys.stdout
    md = args.markdown
    region = "region of interest" if all(r["roi_cycles"] for res in results.values() for r in res) and args.region != "program" else "whole program"
    print(f"simpipe parallel suite: {args.config}, {args.isa}, interconnect {args.noc}, {args.size} sizes, {region} cycles\n", file=out)
    def fit(res: Any) -> str:
        # Amdahl's law describes programs that speed up; contention that
        # grows with the core count is not a serial fraction.
        if any(r["speedup"] < 1.0 for r in res):
            return "-"
        a = res.amdahl()
        return f"{a.serial_fraction:.3f} (rms {a.rms_error:.2f})"

    amdahl = ("Amdahl serial fraction", fit)
    print(grid("Speedup", results, args.cores, lambda r: f"{r['speedup']:.2f}", md, amdahl), file=out)
    print(grid("Parallel efficiency", results, args.cores, lambda r: f"{100 * r['efficiency']:.0f}%", md), file=out)
    print(grid("Cycles (" + region + ")", results, args.cores, lambda r: str(r["time"]), md), file=out)
    print(grid("Coherence misses", results, args.cores, lambda r: str(r["coherence_misses"]), md), file=out)
    print(grid("Cache-to-cache transfers", results, args.cores, lambda r: str(r["c2c_transfers"]), md), file=out)
    if args.noc != "none":
        print(grid("Interconnect messages", results, args.cores, lambda r: str(r["noc_messages"]), md), file=out)
        print(grid("Interconnect flits", results, args.cores, lambda r: str(r["noc_flits"]), md), file=out)
    if args.json:
        doc = {name: [{k: v for k, v in r.items() if k != "stats"} for r in res] for name, res in results.items()}
        text = json.dumps({"config": args.config, "isa": args.isa, "noc": args.noc, "size": args.size, "results": doc}, indent=1)
        if args.json == "-":
            print(text)
        else:
            with open(args.json, "w") as f:
                f.write(text + "\n")
    for p in problems:
        print(f"error: {p}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

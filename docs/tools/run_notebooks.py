#!/usr/bin/env python3
"""Run the Jupyter notebooks in docs/notebooks without Jupyter.

    python3 docs/tools/run_notebooks.py --check docs/notebooks/*.ipynb
    python3 docs/tools/run_notebooks.py --write docs/notebooks/04-*.ipynb

Standard library only (plus whatever the notebooks import). Each notebook's
code cells run in order, in one namespace, in the notebook's own folder, the
way a fresh kernel would run them.

  --check  executes every notebook and fails on an exception, on a notebook
           over the time budget, or on a notebook whose stored outputs come
           from another simpipe version (metadata.simpipe_version). The
           environment variable SIMPIPE_NOTEBOOK_CI=1 is set, and cells read
           it to run shorter programs. Nothing is written.
  --write  executes every notebook and stores its outputs (stdout, warnings,
           text/plain, image/svg+xml from _repr_svg_, text/html from
           _repr_html_) and the simpipe version. Full-length runs unless --ci
           is given.

Cell tags (cell metadata "tags"):
  requires-torch  run only when `import torch` works; otherwise skipped, and
                  --write keeps the outputs the cell already has
  skip-ci         skipped by --check (still run by --write)

IPython line magics (%matplotlib, %time, ...) and shell lines (!pip ...) are
ignored, and `display()` is provided. Host-dependent text (durations, shares
of host time, object addresses) is masked in stored outputs, so writing a
notebook twice gives the same file.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import io
import json
import os
import re
import sys
import time
import traceback
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]

# Host durations ("12.5 ms", "3 us", "0.8 s"), shares of host time, and
# object addresses in default reprs are never stored.
MASKS = [
    (re.compile(r"\b\d+(?:\.\d+)?\s?(?:ns|us|µs|ms|s)\b"), "…"),
    (re.compile(r"\b\d+(?:\.\d+)?\s?%(?=\s+of\s+(?:the\s+)?host\s+time)"), "…%"),
    (re.compile(r"(share_of_host_time['\"]?\s*[:=]\s*)[0-9.eE+-]+"), r"\1…"),
    (re.compile(r" at 0x[0-9a-fA-F]+>"), " at 0x…>"),
]


def mask(text: str) -> str:
    for rx, repl in MASKS:
        text = rx.sub(repl, text)
    return text


def lines_of(text: str) -> List[str]:
    """Text as nbformat stores it: a list of lines, each ending in a newline
    except the last."""
    return text.splitlines(keepends=True)


def strip_magics(src: str) -> str:
    """Replace IPython magics and shell escapes with `pass`, keeping line
    numbers. A cell magic (%%) blanks the whole cell."""
    out = []
    for line in src.splitlines():
        s = line.lstrip()
        if s.startswith("%%"):
            return ""
        if s.startswith(("%", "!")):
            out.append(line[: len(line) - len(s)] + "pass")
        else:
            out.append(line)
    return "\n".join(out)


def mime_bundle(obj: Any) -> Dict[str, Any]:
    """The rich representations a notebook would show for `obj`."""
    data: Dict[str, Any] = {}
    for meth, mime in (("_repr_svg_", "image/svg+xml"), ("_repr_html_", "text/html")):
        f = getattr(obj, meth, None)
        if callable(f) and not isinstance(obj, type):
            try:
                v = f()
            except Exception:  # a broken repr must not stop the notebook
                v = None
            if v:
                data[mime] = lines_of(v if isinstance(v, str) else str(v))
    data["text/plain"] = lines_of(mask(repr(obj)))
    return data


class Cell:
    """Collects the outputs of one cell in nbformat order."""

    def __init__(self) -> None:
        self.outputs: List[Dict[str, Any]] = []

    def stream(self, name: str, text: str) -> None:
        if not text:
            return
        text = mask(text)
        if self.outputs and self.outputs[-1].get("output_type") == "stream" and self.outputs[-1]["name"] == name:
            prev = "".join(self.outputs[-1]["text"])
            self.outputs[-1]["text"] = lines_of(prev + text)
        else:
            self.outputs.append({"output_type": "stream", "name": name, "text": lines_of(text)})

    def display(self, obj: Any) -> None:
        self.outputs.append({"output_type": "display_data", "data": mime_bundle(obj), "metadata": {}})

    def result(self, obj: Any, count: int) -> None:
        self.outputs.append({"output_type": "execute_result", "data": mime_bundle(obj),
                             "metadata": {}, "execution_count": count})


class Tee(io.TextIOBase):
    """A stream that records into a cell (and remembers the order of stdout
    and stderr writes)."""

    def __init__(self, cell_ref: List[Optional[Cell]], name: str) -> None:
        self.cell_ref, self.name = cell_ref, name

    def writable(self) -> bool:
        return True

    def write(self, s: str) -> int:
        cell = self.cell_ref[0]
        if cell is not None:
            cell.stream(self.name, s)
        return len(s)


def torch_available() -> bool:
    """Whether PyTorch is installed (found, not imported: importing it takes
    seconds and changes threading for the whole process)."""
    import importlib.util
    try:
        return importlib.util.find_spec("torch") is not None
    except (ImportError, ValueError):
        return False


def simpipe_version() -> Optional[str]:
    try:
        import simpipe
    except Exception:
        return None
    return getattr(simpipe, "__version__", None)


def run_notebook(path: Path, mode: str, has_torch: bool, budget: float) -> bool:
    nb = json.loads(path.read_text(encoding="utf-8"))
    cells = nb.get("cells", [])
    ns: Dict[str, Any] = {"__name__": "__main__"}
    current: List[Optional[Cell]] = [None]

    def display(*objs: Any, **_kw: Any) -> None:
        for o in objs:
            if current[0] is not None:
                current[0].display(o)

    ns["display"] = display
    out, err = Tee(current, "stdout"), Tee(current, "stderr")
    count = 0
    ok = True
    t0 = time.perf_counter()
    old_cwd = os.getcwd()
    old_path = list(sys.path)
    os.chdir(path.parent)
    sys.path.insert(0, str(path.parent))
    try:
        for idx, cell in enumerate(cells):
            if cell.get("cell_type") != "code":
                continue
            tags = set(cell.get("metadata", {}).get("tags", []))
            src = "".join(cell.get("source", []))
            if "requires-torch" in tags and not has_torch:
                print(f"  cell {idx}: skipped (PyTorch is not installed)")
                continue
            if "skip-ci" in tags and mode == "check":
                print(f"  cell {idx}: skipped (skip-ci)")
                continue
            count += 1
            rec = Cell()
            current[0] = rec
            code = strip_magics(src)
            try:
                tree = ast.parse(code, filename=f"{path.name} cell {idx}")
                last = None
                if tree.body and isinstance(tree.body[-1], ast.Expr):
                    last = ast.Expression(tree.body.pop().value)
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
                        warnings.catch_warnings():
                    warnings.simplefilter("default")
                    # Warnings print to the cell's stderr, as in Jupyter, but
                    # without the source file and line (host paths).
                    warnings.showwarning = lambda m, c, f, n, file=None, line=None: \
                        err.write(f"{c.__name__}: {m}\n")
                    exec(compile(tree, f"{path.name} cell {idx}", "exec"), ns)
                    if last is not None:
                        value = eval(compile(last, f"{path.name} cell {idx}", "eval"), ns)
                        if value is not None:
                            rec.result(value, count)
            except Exception:
                ok = False
                tb = traceback.format_exc()
                print(f"  cell {idx} failed:\n" + "".join("    " + ln for ln in tb.splitlines(True)), file=sys.stderr)
                rec.outputs.append({"output_type": "error", "ename": "Error", "evalue": "", "traceback": []})
            finally:
                current[0] = None
            cell["execution_count"] = count
            cell["outputs"] = rec.outputs
            if not ok:
                break
    finally:
        os.chdir(old_cwd)
        sys.path[:] = old_path
    elapsed = time.perf_counter() - t0
    status = "ok" if ok else "FAILED"
    print(f"{path.name}: {status} in {elapsed:.1f} s")
    if elapsed > budget:
        print(f"{path.name}: over the {budget:.0f} s budget", file=sys.stderr)
        ok = False

    version = simpipe_version()
    stored = nb.get("metadata", {}).get("simpipe_version")
    if mode == "check" and version and stored != version:
        print(f"{path.name}: outputs were written with simpipe {stored}, this is {version}; "
              f"run docs/tools/run_notebooks.py --write {path.name}", file=sys.stderr)
        ok = False
    if mode == "write" and ok:
        if version:
            nb.setdefault("metadata", {})["simpipe_version"] = version
        text = json.dumps(nb, indent=1, ensure_ascii=False, sort_keys=True) + "\n"
        path.write_text(text, encoding="utf-8")
    return ok


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true", help="execute and fail on errors or stale outputs")
    g.add_argument("--write", action="store_true", help="execute and store the outputs")
    ap.add_argument("--ci", action="store_true", help="with --write: short runs (SIMPIPE_NOTEBOOK_CI=1)")
    ap.add_argument("--budget", type=float, default=120.0, help="seconds allowed per notebook (default 120)")
    ap.add_argument("notebooks", nargs="+", type=Path)
    a = ap.parse_args(argv)
    mode = "check" if a.check else "write"
    if mode == "check" or a.ci:
        os.environ["SIMPIPE_NOTEBOOK_CI"] = "1"
    else:
        os.environ.pop("SIMPIPE_NOTEBOOK_CI", None)
    has_torch = torch_available()
    if not has_torch:
        print("PyTorch is not installed: cells tagged requires-torch are skipped")
    failed = [p for p in a.notebooks if not run_notebook(p.resolve(), mode, has_torch, a.budget)]
    if failed:
        print(f"{len(failed)} notebook(s) failed: " + ", ".join(p.name for p in failed), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

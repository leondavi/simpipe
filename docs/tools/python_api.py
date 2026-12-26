#!/usr/bin/env python3
"""Write the Python API reference (docs/guide/src/python-api.md) from the
installed simpipe package.

    maturin develop                        # or: pip install simpipe
    python3 docs/tools/python_api.py       # rewrite the page
    python3 docs/tools/python_api.py --check   # exit 1 if the page is stale
    python3 docs/tools/build_docs.py       # render it with the other guides

The page is built by introspection (importlib and inspect): every public
module, class, function, method and property of the package, with its
signature and its docstring. Nothing is copied by hand, so the page follows
the docstrings; rerun the script whenever they change. Docstrings may use
reStructuredText inline markup (``code``, :func:`name`), literal blocks
introduced by ``::``, doctest examples (>>>), and Google-style (``Args:``)
or NumPy-style (underlined) sections.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "guide" / "src" / "python-api.md"

PACKAGE = "simpipe"
# Public modules, in the order of the page. The command-line entry point
# (simpipe.cli) and the extension module (simpipe._core) are not API.
MODULES = ["simpipe.config", "simpipe.sim", "simpipe.sweep", "simpipe.stats", "simpipe.multicore", "simpipe.simpoint", "simpipe.gpu", "simpipe.legacy", "simpipe.arch", "simpipe.hw", "simpipe.hw.examples"]

SECTION_NAMES = {
    "args", "arguments", "parameters", "params", "keyword arguments", "kwargs", "other parameters",
    "returns", "return", "yields", "raises", "exceptions", "attributes", "example", "examples",
    "note", "notes", "warning", "warnings", "see also", "references", "todo",
}
# Sections whose entries are "name (type): description" or "name : type".
LIST_SECTIONS = {"args", "arguments", "parameters", "params", "keyword arguments", "kwargs",
                 "other parameters", "raises", "exceptions", "attributes"}


# ----------------------------------------------------------------- inline text
ROLE = re.compile(r":(?:py:)?(?:mod|func|class|meth|attr|data|exc|obj|const):`~?([^`]+)`")


def inline(text: str) -> str:
    """reST inline markup to the guide's Markdown, escaping what the guide
    would otherwise read as markup (emphasis, raw HTML)."""
    text = ROLE.sub(lambda m: f"``{m.group(1)}``", text)
    out = []
    # Split into ``literal`` / `literal` spans and prose.
    for k, part in enumerate(re.split(r"(``.+?``|`[^`]+`)", text)):
        if k % 2:
            code = part.strip("`")
            out.append(f"`{code}`")
        else:
            out.append(part.replace("&", "&amp;").replace("<", "&lt;").replace("*", "&#42;"))
    return "".join(out)


def block_safe(line: str) -> str:
    """Escape a leading character the guide would read as a block marker."""
    s = line.lstrip()
    for lead, ent in (("#", "&#35;"), ("|", "&#124;"), ("{", "&#123;"), (":::", "&#58;::")):
        if s.startswith(lead):
            return ent + s[len(lead):]
    return s


# ----------------------------------------------------------------- docstrings
def indent_of(line: str) -> int:
    return len(line) - len(line.lstrip())


def render_doc(doc: str | None) -> list[str]:
    """Render one docstring as lines of the guide's Markdown."""
    if not doc:
        return []
    lines = inspect.cleandoc(doc).splitlines()
    out: list[str] = []
    para: list[str] = []
    i = 0

    def flush() -> None:
        if para:
            out.append(block_safe(inline(" ".join(x.strip() for x in para))))
            out.append("")
            para.clear()

    def code_block(start: int, base: int, lang: str) -> int:
        j, buf = start, []
        while j < len(lines) and (not lines[j].strip() or indent_of(lines[j]) > base):
            buf.append(lines[j])
            j += 1
        while buf and not buf[-1].strip():
            buf.pop()
        if buf:
            cut = min(indent_of(x) for x in buf if x.strip())
            out.append(f"```{lang}")
            out.extend(x[cut:] for x in buf)
            out.append("```")
            out.append("")
        return j

    while i < len(lines):
        line = lines[i]
        s = line.strip()
        low = s.rstrip(":").lower()
        if not s:
            flush()
            i += 1
            continue
        # Doctest example.
        if s.startswith(">>>"):
            flush()
            j, buf = i, []
            while j < len(lines) and lines[j].strip():
                buf.append(lines[j].strip())
                j += 1
            out.extend(["```python", *buf, "```", ""])
            i = j
            continue
        # NumPy-style section header: a title underlined with dashes.
        if low in SECTION_NAMES and i + 1 < len(lines) and re.fullmatch(r"-{3,}", lines[i + 1].strip()):
            flush()
            i = section(lines, i + 2, s, out, numpy=True)
            continue
        # Google-style section header: "Args:" on its own line.
        if s.endswith(":") and not s.endswith("::") and low in SECTION_NAMES and indent_of(line) == 0:
            flush()
            i = section(lines, i + 1, s[:-1], out, numpy=False)
            continue
        # Bullet list item.
        if re.match(r"^[-*]\s+", s) and indent_of(line) == 0:
            flush()
            item = [re.sub(r"^[-*]\s+", "", s)]
            i += 1
            while i < len(lines) and lines[i].strip() and indent_of(lines[i]) > 0 and not re.match(r"^\s*[-*]\s", lines[i]):
                item.append(lines[i].strip())
                i += 1
            out.append("- " + inline(" ".join(item)))
            if i >= len(lines) or not re.match(r"^[-*]\s", lines[i].strip() if i < len(lines) else ""):
                out.append("")
            continue
        # Indented block: a literal block after "::", else preformatted text.
        if indent_of(line) > 0 and not para:
            i = code_block(i, 0, "text")
            continue
        para.append(line)
        i += 1
        if s.endswith("::"):
            # "Example::" -> "Example:"; a bare "::" disappears.
            para[-1] = para[-1].rstrip()[:-1]
            if para[-1].strip() == ":":
                para.pop()
            flush()
            if i < len(lines) and not lines[i].strip():
                i += 1
            if i < len(lines) and indent_of(lines[i]) > 0:
                i = code_block(i, 0, "python")
    flush()
    while out and out[-1] == "":
        out.pop()
    return out


def section(lines: list[str], i: int, title: str, out: list[str], numpy: bool) -> int:
    """Render one docstring section starting at line ``i``; returns the next line."""
    key = title.strip().lower()
    out.append(f"**{inline(title.strip())}**")
    out.append("")
    body: list[str] = []
    while i < len(lines):
        s = lines[i].strip()
        if numpy and s.lower() in SECTION_NAMES and i + 1 < len(lines) and re.fullmatch(r"-{3,}", lines[i + 1].strip()):
            break
        if not numpy and s.endswith(":") and s[:-1].lower() in SECTION_NAMES and indent_of(lines[i]) == 0:
            break
        if not numpy and s and indent_of(lines[i]) == 0 and body and not body[-1].strip():
            break
        body.append(lines[i])
        i += 1
    while body and not body[-1].strip():
        body.pop()
    if not body:
        return i
    base = min(indent_of(x) for x in body if x.strip())
    if key in LIST_SECTIONS or (numpy and key in ("returns", "return", "yields")):
        items: list[list[str]] = []
        for ln in body:
            if not ln.strip():
                continue
            if indent_of(ln) == base:
                items.append([ln.strip()])
            elif items:
                items[-1].append(ln.strip())
        for it in items:
            head, rest = it[0], " ".join(it[1:])
            m = re.match(r"^(\*{0,2}[\w.]+)\s*(?:\(([^)]*)\))?\s*:\s*(.*)$", head) if not numpy else \
                re.match(r"^(\*{0,2}[\w.]+)\s*(?::\s*(.*))?()$", head)
            if m:
                name, typ, desc = m.group(1), m.group(2) or "", (m.group(3) or "")
                text = " ".join(x for x in (desc, rest) if x)
                typ_s = f" ({inline(typ)})" if typ else ""
                out.append(f"- `{name}`{typ_s}" + (f": {inline(text)}" if text else ""))
            else:
                out.append("- " + inline(" ".join(it)))
        out.append("")
    else:
        sub = render_doc("\n".join(x[base:] if x.strip() else "" for x in body))
        out.extend(sub)
        out.append("")
    return i


# ----------------------------------------------------------------- signatures
def fmt_annotation(a: object) -> str:
    if a is inspect.Parameter.empty:
        return ""
    if isinstance(a, str):
        # A quoted forward reference ("Config") reads better without quotes.
        return a[1:-1] if len(a) > 1 and a[0] == a[-1] and a[0] in "'\"" else a
    return inspect.formatannotation(a)


def signature(name: str, obj: object) -> str:
    """``name(params) -> ret`` with annotations as written in the source (stable across Python versions)."""
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return f"{name}(...)"
    parts = []
    seen_kwonly = False
    params = list(sig.parameters.values())
    for k, p in enumerate(params):
        if p.kind is p.VAR_POSITIONAL:
            seen_kwonly = True
        elif p.kind is p.KEYWORD_ONLY and not seen_kwonly:
            parts.append("*")
            seen_kwonly = True
        star = {p.VAR_POSITIONAL: "*", p.VAR_KEYWORD: "**"}.get(p.kind, "")
        s = star + p.name
        ann = fmt_annotation(p.annotation)
        if ann:
            s += f": {ann}"
        if p.default is not p.empty:
            s += (" = " if ann else "=") + ("..." if p.default is Ellipsis else repr(p.default))
        parts.append(s)
        if p.kind is p.POSITIONAL_ONLY and (k + 1 == len(params) or params[k + 1].kind is not p.POSITIONAL_ONLY):
            parts.append("/")
    ret = fmt_annotation(sig.return_annotation)
    one = f"{name}({', '.join(parts)})" + (f" -> {ret}" if ret else "")
    if len(one) <= 88:
        return one
    body = ",\n".join("    " + x for x in parts)
    return f"{name}(\n{body},\n)" + (f" -> {ret}" if ret else "")


# ----------------------------------------------------------------- walking
def public_members(mod) -> list[tuple[str, object]]:
    names = getattr(mod, "__all__", None)
    if names is None:
        names = [n for n, v in vars(mod).items()
                 if not n.startswith("_") and getattr(v, "__module__", None) == mod.__name__
                 and (inspect.isclass(v) or inspect.isfunction(v))]
    out = []
    for n in names:
        v = getattr(mod, n)
        if getattr(v, "__module__", None) == mod.__name__ and (inspect.isclass(v) or inspect.isfunction(v)):
            out.append((n, v))
    return out


def anchor(*parts: str) -> str:
    return "-".join(re.sub(r"[^\w-]+", "-", p).strip("-").lower() for p in parts)


def class_members(cls) -> list[tuple[str, str, object]]:
    """(kind, name, object) of the public members a class defines itself, in definition order."""
    out = []
    for n, v in vars(cls).items():
        if n.startswith("_"):
            continue
        if isinstance(v, property):
            out.append(("property", n, v))
        elif isinstance(v, staticmethod):
            out.append(("staticmethod", n, v.__func__))
        elif isinstance(v, classmethod):
            out.append(("classmethod", n, v.__func__))
        elif inspect.isfunction(v):
            out.append(("method", n, v))
    return out


def document_function(lines: list[str], modname: str, name: str, fn) -> None:
    lines.append(f"### `{name}()` {{#{anchor(modname, name)}}}")
    lines.append("")
    lines += ["```python", signature(name, fn), "```", ""]
    doc = render_doc(inspect.getdoc(fn))
    if doc:
        lines += doc + [""]


def document_class(lines: list[str], modname: str, name: str, cls) -> None:
    lines.append(f"### `{name}` {{#{anchor(modname, name)}}}")
    lines.append("")
    bases = [b.__name__ for b in cls.__bases__ if b is not object]
    init = cls.__dict__.get("__init__")
    sig = signature(name, init if init is not None and inspect.isfunction(init) else cls)
    sig = re.sub(r"\(self(?:, )?", "(", sig, count=1).replace("(\n    self,\n", "(\n")
    head = f"class {sig}" if not bases else f"class {sig}  # subclass of {', '.join(bases)}"
    lines += ["```python", head, "```", ""]
    doc = render_doc(cls.__doc__ and inspect.cleandoc(cls.__doc__))
    if doc:
        lines += doc + [""]
    init_doc = render_doc(init.__doc__) if init is not None and inspect.isfunction(init) else []
    if init_doc:
        lines += init_doc + [""]
    for kind, mname, obj in class_members(cls):
        lines.append(f"#### `{name}.{mname}{'' if kind == 'property' else '()'}` {{#{anchor(modname, name, mname)}}}")
        lines.append("")
        if kind == "property":
            ret = ""
            if obj.fget is not None:
                try:
                    ret = fmt_annotation(inspect.signature(obj.fget).return_annotation)
                except (TypeError, ValueError):
                    pass
            ro = "" if obj.fset is not None else "  # read-only"
            lines += ["```python", f"{mname}: {ret or 'property'}{ro}", "```", ""]
            doc = render_doc(obj.__doc__)
        else:
            sig = signature(mname, obj)
            if kind == "method":
                sig = re.sub(r"\(self(?:, )?", "(", sig, count=1).replace("(\n    self,\n", "(\n")
            elif kind == "classmethod":
                sig = re.sub(r"\(cls(?:, )?", "(", sig, count=1).replace("(\n    cls,\n", "(\n")
            prefix = {"staticmethod": "@staticmethod\n", "classmethod": "@classmethod\n"}.get(kind, "")
            lines += ["```python", prefix + sig, "```", ""]
            doc = render_doc(inspect.getdoc(obj))
        if doc:
            lines += doc + [""]


def build() -> str:
    pkg = importlib.import_module(PACKAGE)
    lines = [
        "---",
        "title: Python API reference",
        "description: Every public module, class, function and property of the simpipe Python package, "
        "with signatures and documentation, generated from the package itself.",
        "lede: The complete reference of the `simpipe` Python package, generated from its docstrings. "
        "For a guided introduction with examples, read the [Python guide](python.html) first.",
        "---",
        "",
        "<!-- Generated by docs/tools/python_api.py from the installed package; do not edit by hand. -->",
        "",
        ":::note How this page is made",
        "This page is generated from the installed package by `docs/tools/python_api.py`, so it lists exactly "
        "what `import simpipe` provides. Signatures show the annotations as written in the source.",
        ":::",
        "",
        "## Package `simpipe` {#simpipe}",
        "",
    ]
    lines += render_doc(pkg.__doc__) + [""]
    exported = [n for n in getattr(pkg, "__all__", []) if not n.startswith("_")]
    if exported:
        lines += ["The names below can be used directly as `simpipe.<name>`:", "", "| Name | Defined in |", "|---|---|"]
        for n in exported:
            v = getattr(pkg, n)
            if inspect.ismodule(v):
                target = f"[`{n}`](#{anchor(v.__name__)})" if v.__name__ in MODULES else f"`{n}`"
                lines.append(f"| {target} | module `{v.__name__}` |")
                continue
            m = getattr(v, "__module__", PACKAGE)
            target = f"[`{n}`](#{anchor(m, n)})" if m in MODULES else f"`{n}`"
            lines.append(f"| {target} | `{m}` |")
        lines.append("")
    for modname in MODULES:
        mod = importlib.import_module(modname)
        lines += [f"## Module `{modname}` {{#{anchor(modname)}}}", ""]
        lines += render_doc(mod.__doc__) + [""]
        members = public_members(mod)
        for name, obj in members:
            if inspect.isclass(obj):
                document_class(lines, modname, name, obj)
            else:
                document_function(lines, modname, name, obj)
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text).rstrip() + "\n"
    return text


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="exit 1 if the committed page differs from the package")
    ap.add_argument("-o", "--output", type=Path, default=OUT, help=f"output file (default {OUT.relative_to(ROOT)})")
    a = ap.parse_args()
    try:
        text = build()
    except ModuleNotFoundError as e:
        print(f"python_api.py: {e}. Install the package first (maturin develop, or pip install simpipe).", file=sys.stderr)
        return 2
    if a.check:
        current = a.output.read_text() if a.output.exists() else ""
        if current != text:
            print(f"{a.output.relative_to(ROOT)} is stale: run python3 docs/tools/python_api.py "
                  "and python3 docs/tools/build_docs.py", file=sys.stderr)
            return 1
        print(f"{a.output.relative_to(ROOT)} is current")
        return 0
    a.output.write_text(text)
    print(f"wrote {a.output.relative_to(ROOT)} ({text.count(chr(10))} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Check that every copy of simpipe's version number agrees.

The release version is written in several files that are bumped by hand: the
Rust workspace, the Python package, the command line's pin of the engine
crate, Cargo.lock, the citation metadata and the citation texts (desktop app,
README, guide). A wheel whose version differs from the command line's breaks
`simpipe python enable`, which asks pip for the matching version.

    python3 scripts/check_versions.py [--root DIR]

Exits with status 1 and lists every disagreeing copy. Standard library only
(Python 3.9+).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
VERSION = r"(\d+\.\d+\.\d+(?:[-.+][0-9A-Za-z.]+)?)"


def section(text: str, name: str) -> str:
    """The body of TOML table `[name]`, up to the next table header."""
    m = re.search(r"^\[" + re.escape(name) + r"\]\s*$(.*?)(?=^\[|\Z)", text, re.M | re.S)
    return m.group(1) if m else ""


def find(text: str, pattern: str) -> List[str]:
    return re.findall(pattern, text, re.M)


def collect(root: Path) -> List[Tuple[str, Optional[str]]]:
    """(where, version) for every copy; version None when it is missing."""
    out: List[Tuple[str, Optional[str]]] = []

    def read(rel: str) -> str:
        try:
            return (root / rel).read_text(encoding="utf-8")
        except OSError:
            return ""

    def add(where: str, found: List[str], expected: int = 1) -> None:
        if len(found) < expected:
            out.append((where, None))
        for v in found:
            out.append((where, v))

    add(
        "Cargo.toml [workspace.package] version",
        find(section(read("Cargo.toml"), "workspace.package"), r'^version\s*=\s*"' + VERSION + '"'),
    )
    add(
        "pyproject.toml [project] version",
        find(section(read("pyproject.toml"), "project"), r'^version\s*=\s*"' + VERSION + '"'),
    )
    cli = read("src_rs/simpipe-cli/Cargo.toml")
    add(
        "src_rs/simpipe-cli/Cargo.toml simpipe-core pin",
        find(cli, r'^simpipe-core\s*=\s*\{[^}]*version\s*=\s*"=?' + VERSION + '"'),
    )
    own = find(section(cli, "package"), r'^version\s*=\s*"' + VERSION + '"')
    if own:
        add("src_rs/simpipe-cli/Cargo.toml [package] version", own)
    lock = read("Cargo.lock")
    for crate in ("simpipe-core", "simpipe-cli", "simpipe-py", "simpipe-ui"):
        add(
            f"Cargo.lock {crate}",
            find(lock, r'^name = "' + re.escape(crate) + r'"\nversion = "' + VERSION + '"'),
        )
    add("CITATION.cff version", find(read("CITATION.cff"), r"^version:\s*" + VERSION + r"\s*$"))
    app = read("src_rs/simpipe-ui/src/app.rs")
    add("simpipe-ui app.rs citation (APA)", find(app, r"\(Version " + VERSION + r"\)"))
    add("simpipe-ui app.rs citation (BibTeX)", find(app, r"version\s*=\s*\{" + VERSION + r"\}"))
    readme = read("README.md")
    add("README.md citation (APA)", find(readme, r"\(Version " + VERSION + r"\)"))
    add("README.md citation (BibTeX)", find(readme, r"version\s*=\s*\{" + VERSION + r"\}"))
    cite = read("docs/guide/src/cite.md")
    add("docs/guide/src/cite.md (BibTeX)", find(cite, r"version\s*=\s*\{" + VERSION + r"\}"))
    add("docs/guide/src/cite.md (APA)", find(cite, r"\(Version " + VERSION + r"\)"))
    add("docs/guide/src/cite.md (CFF)", find(cite, r"^version:\s*" + VERSION + r"\s*$"))
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, default=ROOT, help="repository root (default: this checkout)")
    args = ap.parse_args(argv)
    copies = collect(args.root)
    want = copies[0][1]
    bad = [(w, v) for w, v in copies if v is None or v != want]
    if want is None or bad:
        print(f"version mismatch (the workspace version in Cargo.toml is {want or 'missing'}):", file=sys.stderr)
        for where, v in bad:
            print(f"  {where}: {v or 'not found'}", file=sys.stderr)
        return 1
    print(f"all {len(copies)} version strings agree: {want}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Build the Rust API reference of simpipe-core into docs/api/.

    python3 docs/tools/build_api.py      # cargo doc, then copy to docs/api/
    python3 -m http.server -d docs 8000  # open http://localhost:8000/api/

Runs `cargo doc -p simpipe-core --no-deps --release` (in target/api-doc)
and copies the result to docs/api/, with docs/api/index.html leading to the
crate's front page.
The output is large and generated, so docs/api/ is not committed (it is in
.gitignore): the docs workflow (.github/workflows/docs.yml) builds it into
the website artifact. The guides link to it from api.html; the link checker
skips those links while docs/api/ has not been built.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "api"
CRATE = "simpipe-core"
CRATE_DIR = "simpipe_core"

INDEX = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>simpipe-core API reference</title>
<meta http-equiv="refresh" content="0; url=simpipe_core/index.html">
<link rel="canonical" href="simpipe_core/index.html">
</head>
<body>
<h1>simpipe-core API reference</h1>
<p><a href="simpipe_core/index.html">Open the simpipe-core API reference</a>.</p>
</body>
</html>
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--strict", action="store_true", help="fail on rustdoc warnings (broken intra-doc links, ...)")
    a = ap.parse_args()
    env = dict(os.environ)
    if a.strict:
        env["RUSTDOCFLAGS"] = (env.get("RUSTDOCFLAGS", "") + " -D warnings").strip()
    # A target directory of its own, so docs/api/ holds only this crate even
    # when other crates were documented in target/doc.
    target = ROOT / "target" / "api-doc"
    cmd = ["cargo", "doc", "-p", CRATE, "--no-deps", "--release", "--target-dir", str(target)]
    print("+", " ".join(cmd))
    r = subprocess.run(cmd, cwd=ROOT, env=env)
    if r.returncode != 0:
        return r.returncode
    doc = target / "doc"
    if not (doc / CRATE_DIR / "index.html").exists():
        print(f"build_api.py: {doc / CRATE_DIR / 'index.html'} was not produced", file=sys.stderr)
        return 1
    if OUT.exists():
        shutil.rmtree(OUT)
    shutil.copytree(doc, OUT, ignore=shutil.ignore_patterns(".lock"))
    (OUT / "index.html").write_text(INDEX)
    files = sum(1 for p in OUT.rglob("*") if p.is_file())
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(f"wrote {OUT.relative_to(ROOT)}/ ({files} files, {size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

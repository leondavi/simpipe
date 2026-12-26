#!/usr/bin/env python3
"""Write the license notices of the Rust crates that simpipe's programs are
built from, for shipping next to the binaries.

    python3 scripts/third_party_licenses.py -o dist/THIRD-PARTY-LICENSES.txt
    python3 scripts/third_party_licenses.py -p simpipe-py --target x86_64-pc-windows-msvc -o notices.txt
    python3 scripts/third_party_licenses.py --examples examples/ -o THIRD-PARTY-LICENSES.txt

--examples PREFIX appends a section on the bundled benchmarks, which keep
their own licenses, pointing to their license folders under PREFIX (the
examples folder as the package installs it).

It reads the dependency graph with `cargo metadata` (only the crates that are
compiled into the given packages for the given target: normal dependencies,
not build scripts, proc-macro-only or dev dependencies), and copies each
crate's license files (LICENSE*, COPYING*, NOTICE* and the like, as published
on crates.io) from cargo's source cache. Identical texts are printed once,
with the list of crates that use them. A crate published without any license
file is listed with its license expression, and the standard texts of those
licenses (scripts/licenses/) are appended.

Needs only Python 3.8+ and cargo. The output is deterministic for a given
Cargo.lock and target.
"""

import argparse
import fnmatch
import hashlib
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEXTS = os.path.join(ROOT, "scripts", "licenses")

# Files that hold license terms, by name (top level of the crate, or one
# folder down, such as `fonts/OFL.txt` or `LICENSES/MIT.txt`).
LICENSE_NAME = re.compile(r"^(licen[cs]e|copying|notice|unlicense|copyright|ofl|ufl|third[-_]party)", re.I)
SKIP_DIRS = {"src", "tests", "test", "benches", "examples", "target", "docs", "doc", ".github"}

# Extra files with license terms under names the pattern above misses.
EXTRA_FILES = {
    "epaint_default_fonts": ["fonts/*.txt"],
}

# Licenses whose standard text is appended when a crate ships no license file.
STANDARD_TEXTS = {"MIT": "MIT.txt", "Apache-2.0": "Apache-2.0.txt"}


def cargo_metadata(target):
    cmd = ["cargo", "metadata", "--format-version", "1", "--locked"]
    if target:
        cmd += ["--filter-platform", target]
    out = subprocess.run(cmd, cwd=ROOT, check=True, stdout=subprocess.PIPE).stdout
    return json.loads(out)


def closure(meta, roots):
    """Packages compiled into `roots`: normal dependencies, transitively."""
    nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}
    by_name = {}
    for p in meta["packages"]:
        if p["id"] in meta["workspace_members"]:
            by_name[p["name"]] = p["id"]
    missing = [r for r in roots if r not in by_name]
    if missing:
        sys.exit("unknown workspace package(s): " + ", ".join(missing))
    seen, stack = set(), [by_name[r] for r in roots]
    while stack:
        i = stack.pop()
        if i in seen:
            continue
        seen.add(i)
        for d in nodes[i]["deps"]:
            if any(k["kind"] is None for k in d["dep_kinds"]):
                stack.append(d["pkg"])
    return seen


def license_files(pkg):
    """(relative name, text) of the license files shipped with `pkg`."""
    base = os.path.dirname(pkg["manifest_path"])
    names = set()
    for entry in sorted(os.listdir(base)):
        path = os.path.join(base, entry)
        if os.path.isfile(path) and LICENSE_NAME.match(entry):
            names.add(entry)
        elif os.path.isdir(path) and entry.lower() not in SKIP_DIRS:
            if LICENSE_NAME.match(entry):
                for sub in sorted(os.listdir(path)):
                    if os.path.isfile(os.path.join(path, sub)):
                        names.add(entry + "/" + sub)
            else:
                for sub in sorted(os.listdir(path)):
                    if os.path.isfile(os.path.join(path, sub)) and LICENSE_NAME.match(sub):
                        names.add(entry + "/" + sub)
    if pkg.get("license_file"):
        names.add(pkg["license_file"].replace("\\", "/"))
    for pattern in EXTRA_FILES.get(pkg["name"], []):
        d, _, glob = pattern.rpartition("/")
        full = os.path.join(base, d)
        if os.path.isdir(full):
            for f in sorted(os.listdir(full)):
                if fnmatch.fnmatch(f, glob):
                    names.add((d + "/" if d else "") + f)
    files = []
    for n in sorted(names, key=str.lower):
        path = os.path.join(base, n)
        if not os.path.isfile(path):
            continue
        with open(path, "rb") as f:
            raw = f.read()
        text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
        text = "\n".join(line.rstrip() for line in text.split("\n")).strip("\n")
        if text:
            files.append((n, text))
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-p", "--package", action="append", help="workspace package (repeatable; default: simpipe-cli and simpipe-ui)")
    ap.add_argument("--target", help="target triple to list dependencies for (default: all platforms)")
    ap.add_argument("-o", "--output", help="output file (default: standard output)")
    ap.add_argument(
        "--examples",
        metavar="PREFIX",
        help="append a section on the bundled benchmarks' licenses, under this examples folder (e.g. 'examples\\')",
    )
    args = ap.parse_args()
    roots = args.package or ["simpipe-cli", "simpipe-ui"]

    meta = cargo_metadata(args.target)
    pkgs = {p["id"]: p for p in meta["packages"]}
    ids = [i for i in closure(meta, roots) if pkgs[i]["source"] is not None]
    crates = sorted((pkgs[i] for i in ids), key=lambda p: (p["name"], p["version"]))

    texts = {}  # sha -> [text, [users]]
    order = []
    rows = []
    fallback = set()
    for p in crates:
        label = "%s %s" % (p["name"], p["version"])
        refs = []
        for name, text in license_files(p):
            h = hashlib.sha256(text.encode()).hexdigest()
            if h not in texts:
                texts[h] = [text, []]
                order.append(h)
            texts[h][1].append("%s (%s)" % (label, name))
            refs.append(h)
        expr = p.get("license") or "see its license file"
        if not refs:
            for lic in re.findall(r"[A-Za-z0-9.+-]+", expr):
                if lic in STANDARD_TEXTS:
                    fallback.add(lic)
        rows.append((label, expr, p.get("repository") or "", refs))

    number = {h: n + 1 for n, h in enumerate(order)}
    out = []
    w = out.append
    w("Third-party software in simpipe")
    w("===============================")
    w("")
    w("simpipe is licensed under the GNU General Public License, version 3 or")
    w("later (see LICENSE). Its programs are built from the open-source Rust")
    w("crates listed below (packages: %s; target: %s), which keep their own" % (", ".join(roots), args.target or "all"))
    w("licenses. Each crate's license files follow the list; identical texts")
    w("are printed once.")
    w("")
    w("Crates")
    w("------")
    w("")
    for label, expr, repo, refs in rows:
        w(label)
        w("    License: " + expr)
        if repo:
            w("    Source:  " + repo)
        if refs:
            w("    Texts:   " + ", ".join("[%d]" % number[h] for h in sorted(set(refs), key=number.get)))
        else:
            w("    Texts:   no license file in the published crate; see the standard texts at the end")
    w("")
    w("License texts")
    w("-------------")
    for h in order:
        text, users = texts[h]
        w("")
        w("=" * 78)
        w("[%d] Used by: %s" % (number[h], "; ".join(users)))
        w("=" * 78)
        w("")
        w(text)
    if fallback:
        w("")
        w("Standard license texts")
        w("----------------------")
        for lic in sorted(fallback):
            with open(os.path.join(TEXTS, STANDARD_TEXTS[lic]), encoding="utf-8") as f:
                w("")
                w("=" * 78)
                w(lic)
                w("=" * 78)
                w("")
                w(f.read().strip("\n"))
    if args.examples is not None:
        cpu = args.examples + "third_party"
        gpu = args.examples + ("gpu\\thirdparty" if "\\" in args.examples else "gpu/thirdparty")
        w("")
        w("Bundled benchmarks")
        w("------------------")
        w("")
        w("The example programs include third-party benchmarks that keep their own")
        w("licenses. The license text of each suite is in its folder:")
        w("")
        w("  " + cpu + "  (README.md lists the sources and licenses)")
        w("    CoreMark (Apache-2.0 with EEMBC terms), Dhrystone 2.1 (BSD-3-Clause),")
        w("    Embench-IoT (GPL-3.0-or-later), the Computer Language Benchmarks Game")
        w("    (BSD-3-Clause), MachSuite (BSD-3-Clause)")
        w("  " + gpu + "  (README.md lists the sources and licenses)")
        w("    Rodinia (BSD-style Rodinia license), SHOC (BSD-3-Clause), Parboil")
        w("    (University of Illinois/NCSA Open Source License), the Khronos OpenCL")
        w("    SDK (Apache-2.0)")
    data = "\n".join(out) + "\n"
    if args.output:
        d = os.path.dirname(os.path.abspath(args.output))
        os.makedirs(d, exist_ok=True)
        with open(args.output, "w", encoding="utf-8", newline="\n") as f:
            f.write(data)
        print("%s: %d crates, %d distinct license texts" % (args.output, len(rows), len(order)), file=sys.stderr)
    else:
        sys.stdout.write(data)


if __name__ == "__main__":
    main()

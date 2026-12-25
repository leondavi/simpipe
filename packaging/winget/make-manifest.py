#!/usr/bin/env python3
"""Write the winget manifests of one simpipe release, ready for winget-pkgs.

    python3 packaging/winget/make-manifest.py               # the version in Cargo.toml, setup program from GitHub
    python3 packaging/winget/make-manifest.py 0.1.6 --setup dist/simpipe-0.1.6-windows-x86_64-setup.exe
    python3 packaging/winget/make-manifest.py 0.1.6 --date 2027-01-05 --out /tmp/winget

The templates in packaging/winget/templates hold everything but the version,
the release date and the setup program's SHA-256, which this fills in.
Without --setup the setup program is downloaded from the GitHub release to
be hashed, so run it after the release is published. The files go into
OUT/manifests/d/DavidLeon/simpipe/<version>/ (OUT defaults to dist/winget),
the same layout as the winget-pkgs repository; see packaging/winget/README.md.
"""
import argparse
import datetime
import hashlib
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEMPLATES = Path(__file__).resolve().parent / "templates"
URL = "https://github.com/leondavi/simpipe/releases/download/v{v}/simpipe-{v}-windows-x86_64-setup.exe"


def crate_version():
    text = (ROOT / "Cargo.toml").read_text(encoding="utf-8")
    return re.search(r'^version = "(.*)"', text, re.M).group(1)


def sha256_of(stream):
    h = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1 << 20), b""):
        h.update(chunk)
    return h.hexdigest().upper()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("version", nargs="?", default=None, help="release version (default: Cargo.toml)")
    ap.add_argument("--setup", type=Path, help="hash this local setup program instead of downloading the release's")
    ap.add_argument("--date", default=datetime.date.today().isoformat(), help="release date, YYYY-MM-DD (default: today)")
    ap.add_argument("--out", type=Path, default=ROOT / "dist" / "winget", help="output folder (default: dist/winget)")
    args = ap.parse_args()

    version = (args.version or crate_version()).lstrip("v")
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        sys.exit(f"winget needs a release version such as 0.1.6, not {version}")
    datetime.date.fromisoformat(args.date)

    if args.setup:
        with args.setup.open("rb") as f:
            sha = sha256_of(f)
        source = str(args.setup)
    else:
        source = URL.format(v=version)
        print(f"downloading {source}")
        req = urllib.request.Request(source, headers={"User-Agent": "simpipe-winget-manifest"})
        with urllib.request.urlopen(req) as f:
            sha = sha256_of(f)

    values = {"{VERSION}": version, "{SHA256}": sha, "{RELEASE_DATE}": args.date}
    outdir = args.out / "manifests" / "d" / "DavidLeon" / "simpipe" / version
    outdir.mkdir(parents=True, exist_ok=True)
    for template in sorted(TEMPLATES.glob("*.yaml")):
        text = template.read_text(encoding="utf-8")
        for key, value in values.items():
            text = text.replace(key, value)
        left = re.findall(r"\{[A-Z_0-9]+\}", text)
        if left:
            sys.exit(f"{template.name}: unfilled placeholders {left}")
        (outdir / template.name).write_text(text, encoding="utf-8")
        print(f"wrote {outdir / template.name}")
    print(f"SHA-256 of {source}: {sha}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Optimize GUI screenshots for the project website.

Usage:
    python3 docs/tools/optimize_screenshots.py SRC_DIR [DEST_DIR]

Copies every *.png in SRC_DIR into DEST_DIR (default: docs/assets/screenshots),
resized to at most 1600 px wide and losslessly recompressed. Filenames are kept,
so the page picks up new screenshots without any HTML change. Requires Pillow.
"""
import sys
from pathlib import Path

from PIL import Image

MAX_WIDTH = 1600


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    src = Path(sys.argv[1])
    dest = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parents[1] / "assets" / "screenshots"
    dest.mkdir(parents=True, exist_ok=True)
    for path in sorted(src.glob("*.png")):
        img = Image.open(path).convert("RGB")
        if img.width > MAX_WIDTH:
            img = img.resize((MAX_WIDTH, round(img.height * MAX_WIDTH / img.width)), Image.LANCZOS)
        out = dest / path.name
        img.save(out, optimize=True)
        print(f"{path.name}: {path.stat().st_size // 1024} KiB -> {out.stat().st_size // 1024} KiB ({img.width}x{img.height})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

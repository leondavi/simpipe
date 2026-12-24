#!/usr/bin/env python3
"""Write packaging/assets/simpipe.ico, the Windows icon, from the PNG icons
in packaging/assets (48, 128 and 256 pixels, stored as PNG inside the .ico,
which Windows Vista and newer read; Windows scales them for smaller sizes).

    python3 packaging/windows/make-ico.py
"""
import struct
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[1] / "assets"
SIZES = [256, 128, 48]


def main():
    images = [(s, (ASSETS / f"simpipe-{s}.png").read_bytes()) for s in SIZES]
    out = struct.pack("<HHH", 0, 1, len(images))
    offset = 6 + 16 * len(images)
    for size, data in images:
        dim = 0 if size >= 256 else size  # 0 means 256
        out += struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(data), offset)
        offset += len(data)
    out += b"".join(data for _, data in images)
    (ASSETS / "simpipe.ico").write_bytes(out)
    print(f"{ASSETS / 'simpipe.ico'}: {len(out)} bytes")


if __name__ == "__main__":
    main()

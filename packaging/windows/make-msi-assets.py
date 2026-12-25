#!/usr/bin/env python3
"""Write the artwork and the license text of the Windows installer (.msi).

    python3 packaging/windows/make-msi-assets.py OUTDIR

OUTDIR receives:
  banner.bmp   493 x 58, the strip across the top of the inner dialogs;
  dialog.bmp   493 x 312, the background of the first and last dialogs;
  license.rtf  the GNU GPL 3.0 text, with simpipe's license notice on top.

The bitmaps are drawn from the icon in packaging/assets and the colours of
the icon (a dark slate panel and the blue, violet and amber pipeline bars).
Only the Python standard library is used, so the script runs on a bare
build machine.
"""
import math
import re
import struct
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "packaging" / "assets"

# The icon's palette (packaging/assets/simpipe.svg).
SLATE_TOP = (0x1B, 0x22, 0x30)
SLATE_BOTTOM = (0x0A, 0x0D, 0x13)
GLOW = (0x6A, 0xA6, 0xFF)
BLUE = (0x5C, 0x99, 0xFF)
VIOLET = (0xAC, 0x8B, 0xFF)
AMBER = (0xFF, 0xBC, 0x52)
WHITE = (0xFF, 0xFF, 0xFF)

HEADINGS = {"Preamble", "TERMS AND CONDITIONS", "END OF TERMS AND CONDITIONS",
            "How to Apply These Terms to Your New Programs"}


def read_png(path):
    """Decode an 8-bit RGBA, non-interlaced PNG into rows of (r, g, b, a)."""
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path}: not a PNG")
    pos, idat, header = 8, b"", None
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos:pos + 4])
        kind = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + length]
        if kind == b"IHDR":
            header = struct.unpack(">IIBBBBB", body)
        elif kind == b"IDAT":
            idat += body
        pos += 12 + length
    width, height, depth, colour, _, _, interlace = header
    if (depth, colour, interlace) != (8, 6, 0):
        raise ValueError(f"{path}: expected 8-bit RGBA without interlacing")
    raw = zlib.decompress(idat)
    stride, bpp = width * 4, 4
    rows, prev, pos = [], bytearray(stride), 0
    for _ in range(height):
        kind, line = raw[pos], bytearray(raw[pos + 1:pos + 1 + stride])
        pos += 1 + stride
        for i in range(stride):
            left = line[i - bpp] if i >= bpp else 0
            up = prev[i]
            corner = prev[i - bpp] if i >= bpp else 0
            if kind == 1:
                line[i] = (line[i] + left) & 0xFF
            elif kind == 2:
                line[i] = (line[i] + up) & 0xFF
            elif kind == 3:
                line[i] = (line[i] + ((left + up) >> 1)) & 0xFF
            elif kind == 4:
                p = left + up - corner
                pa, pb, pc = abs(p - left), abs(p - up), abs(p - corner)
                pred = left if pa <= pb and pa <= pc else (up if pb <= pc else corner)
                line[i] = (line[i] + pred) & 0xFF
            elif kind != 0:
                raise ValueError(f"{path}: unknown PNG filter {kind}")
        rows.append([tuple(line[i:i + 4]) for i in range(0, stride, 4)])
        prev = line
    return rows


class Canvas:
    def __init__(self, width, height, colour):
        self.w, self.h = width, height
        self.px = [[colour] * width for _ in range(height)]

    def blend(self, x, y, colour, alpha):
        if 0 <= x < self.w and 0 <= y < self.h and alpha > 0:
            base = self.px[y][x]
            a = min(alpha, 1.0)
            self.px[y][x] = tuple(round(b + (c - b) * a) for b, c in zip(base, colour))

    def paste(self, image, x0, y0):
        for dy, row in enumerate(image):
            for dx, (r, g, b, a) in enumerate(row):
                self.blend(x0 + dx, y0 + dy, (r, g, b), a / 255)

    def capsule(self, x, y, length, thickness, colour, alpha=1.0):
        """A bar with round ends, anti-aliased, from (x, y) (top left)."""
        r = thickness / 2
        cy = y + r
        for py in range(int(y) - 1, int(y + thickness) + 2):
            for px in range(int(x) - 1, int(x + length) + 2):
                # Distance from the pixel centre to the bar's centre line.
                qx = min(max(px + 0.5, x + r), x + length - r)
                d = math.hypot(px + 0.5 - qx, py + 0.5 - cy) - r
                self.blend(px, py, colour, alpha * min(max(0.5 - d, 0.0), 1.0))

    def write_bmp(self, path):
        """A 24-bit, bottom-up Windows bitmap."""
        pad = (4 - (self.w * 3) % 4) % 4
        body = bytearray()
        for row in reversed(self.px):
            for r, g, b in row:
                body += bytes((b, g, r))
            body += b"\0" * pad
        header = struct.pack("<2sIHHI", b"BM", 54 + len(body), 0, 0, 54)
        info = struct.pack("<IiiHHIIiiII", 40, self.w, self.h, 1, 24, 0, len(body), 2835, 2835, 0, 0)
        path.write_bytes(header + info + body)


def mix(a, b, t):
    return tuple(round(x + (y - x) * t) for x, y in zip(a, b))


def pipeline(canvas, x0, y0, step, bar, thickness, gap, rows, alpha=1.0):
    """The icon's motif repeated: each row is one instruction going through
    three stages, one step later than the row above."""
    colours = (BLUE, VIOLET, AMBER)
    for row in range(rows):
        y = y0 + row * (thickness + gap)
        for stage, colour in enumerate(colours):
            x = x0 + (row + stage) * step
            canvas.capsule(x, y, bar, thickness, colour, alpha)


def dialog_bitmap(out):
    """The welcome and finish dialogs: a slate panel on the left (the text
    starts 180 pixels in) with the icon and the pipeline motif."""
    w, h, panel = 493, 312, 164
    c = Canvas(w, h, WHITE)
    for y in range(h):
        row_colour = mix(SLATE_TOP, SLATE_BOTTOM, y / (h - 1))
        for x in range(panel):
            # A soft glow behind the icon, as in the icon itself.
            d = math.hypot(x - panel / 2, y - 100) / 190
            glow = 0.16 * max(0.0, 1 - d) ** 2
            c.px[y][x] = mix(row_colour, GLOW, glow)
    icon = read_png(ASSETS / "simpipe-128.png")
    c.paste(icon, (panel - 128) // 2, 36)
    pipeline(c, 20, 200, 20, 15, 8, 7, 5, alpha=0.9)
    c.write_bmp(out)


def banner_bitmap(out):
    """The banner of the inner dialogs: white (the title is drawn on the
    left in black), the icon on the right and a faint pipeline beside it."""
    w, h = 493, 58
    c = Canvas(w, h, WHITE)
    pipeline(c, 364, 17, 12, 9, 5, 4, 3, alpha=0.6)
    c.paste(read_png(ASSETS / "simpipe-48.png"), w - 48 - 10, (h - 48) // 2)
    c.write_bmp(out)


def rtf_escape(text):
    out = []
    for ch in text:
        if ch in "\\{}":
            out.append("\\" + ch)
        elif ord(ch) > 127:
            code = ord(ch)
            out.append(f"\\u{code if code < 32768 else code - 65536}?")
        else:
            out.append(ch)
    return "".join(out)


def license_rtf(out):
    """The license, reflowed into paragraphs so it wraps in the dialog."""
    paragraphs, current = [], []
    for line in (ROOT / "LICENSE").read_text(encoding="utf-8").splitlines():
        if line.strip():
            current.append(line.strip())
        elif current:
            paragraphs.append(" ".join(current))
            current = []
    if current:
        paragraphs.append(" ".join(current))
    notice = [
        r"{\b simpipe is free software.}",
        r"You can use it for any purpose, and you can share and change it under "
        r"the terms of the GNU General Public License as published by the Free "
        r"Software Foundation, either version 3 of the License or (at your "
        r"option) any later version (GPL-3.0-or-later).",
        r"simpipe comes with ABSOLUTELY NO WARRANTY. The full license follows; "
        r"the license notices of the libraries simpipe is built from are in "
        r"THIRD-PARTY-LICENSES.txt in the installation folder.",
    ]
    parts = [
        r"{\rtf1\ansi\ansicpg1252\deff0\nouicompat",
        r"{\fonttbl{\f0\fswiss\fcharset0 Segoe UI;}}",
        r"\viewkind4\uc1\pard\sa120\f0\fs17",
    ]
    for text in notice:
        parts.append(text + r"\par")
    parts.append(r"\pard\sa100\fs15")
    for i, text in enumerate(paragraphs):
        body = rtf_escape(text)
        # The title and the headings ("Preamble", "0. Definitions.", ...).
        if i == 0 or text in HEADINGS or re.fullmatch(r"\d+\. [A-Z][^.]{0,60}\.", text):
            body = r"{\b " + body + "}"
        parts.append(body + r"\par")
    parts.append("}")
    out.write_text("\n".join(parts) + "\n", encoding="ascii")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    outdir = Path(sys.argv[1])
    outdir.mkdir(parents=True, exist_ok=True)
    dialog_bitmap(outdir / "dialog.bmp")
    banner_bitmap(outdir / "banner.bmp")
    license_rtf(outdir / "license.rtf")
    for name in ("banner.bmp", "dialog.bmp", "license.rtf"):
        print(f"{outdir / name}: {(outdir / name).stat().st_size} bytes")


if __name__ == "__main__":
    main()

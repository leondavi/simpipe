#!/usr/bin/env python3
"""Write the artwork and the license page of the Windows setup program.

    python3 packaging/windows/make-setup-assets.py OUTDIR

OUTDIR receives:
  wizard-<w>x<h>.bmp       the panel on the left of the welcome and finish
                           pages, one file per display scale (164 x 314 at
                           100 %, up to 534 x 1022);
  small-<n>.bmp            the icon at the top right of the other pages, on
                           the white page of the light style (55 to 159 px);
  small-dark-<n>.png       the same icon with a transparent background, for
                           the dark style of Inno Setup 6.6 and newer;
  license.rtf              the GNU GPL 3.0 text, with simpipe's license
                           notice on top.

Everything is drawn from the shapes and colours of the simpipe icon
(packaging/assets/simpipe.svg): a dark slate panel with a soft blue glow
and three staggered pipeline bars in blue, violet and amber. The shapes are
drawn as vectors at each size, so every display scale gets a sharp image.
Only the Python standard library is used, so the script runs on a bare
build machine, and the output is the same on every run.
"""
import math
import re
import struct
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# The icon's palette (packaging/assets/simpipe.svg).
SLATE_TOP = (0x1B, 0x22, 0x30)
SLATE_BOTTOM = (0x0A, 0x0D, 0x13)
GLOW = (0x6A, 0xA6, 0xFF)
BARS = (
    ((0x6F, 0xA6, 0xFF), (0x4C, 0x8D, 0xFF)),  # blue
    ((0xB8, 0x9B, 0xFF), (0xA0, 0x7C, 0xFF)),  # violet
    ((0xFF, 0xC7, 0x66), (0xFF, 0xB2, 0x3E)),  # amber
)
WHITE = (0xFF, 0xFF, 0xFF)
BLACK = (0, 0, 0)

# The wizard image area keeps the 164:314 aspect ratio at every scale. These
# cover the sizes Inno Setup asks for before and since version 6.6; Setup
# picks the best fit for the display.
WIZARD_SIZES = [(164, 314), (202, 386), (269, 515), (336, 643), (430, 824), (534, 1022)]
SMALL_SIZES = [55, 58, 71, 77, 85, 97, 103, 116, 124, 143, 159]

HEADINGS = {"Preamble", "TERMS AND CONDITIONS", "END OF TERMS AND CONDITIONS",
            "How to Apply These Terms to Your New Programs"}


def mix(a, b, t):
    return tuple(x + (y - x) * t for x, y in zip(a, b))


def clamp01(v):
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)


def smoothstep(e0, e1, x):
    t = clamp01((x - e0) / (e1 - e0))
    return t * t * (3 - 2 * t)


def rounded_box_sdf(px, py, cx, cy, hw, hh, r):
    """Signed distance from (px, py) to a rounded box centred on (cx, cy)
    with half sizes hw, hh and corner radius r (negative inside)."""
    qx = abs(px - cx) - (hw - r)
    qy = abs(py - cy) - (hh - r)
    ox, oy = max(qx, 0.0), max(qy, 0.0)
    return math.hypot(ox, oy) + min(max(qx, qy), 0.0) - r


class Canvas:
    """An RGBA image in floating point (straight alpha, 0..255 colour)."""

    def __init__(self, width, height, colour=(0, 0, 0), alpha=0.0):
        self.w, self.h = width, height
        self.rgb = [list(colour) * width for _ in range(height)]
        self.a = [[alpha] * width for _ in range(height)]

    def over(self, x, y, colour, alpha):
        """Composite `colour` with coverage `alpha` over pixel (x, y)."""
        if alpha <= 0.0:
            return
        alpha = min(alpha, 1.0)
        row, arow = self.rgb[y], self.a[y]
        base_a = arow[x]
        out_a = alpha + base_a * (1 - alpha)
        i = 3 * x
        for k in range(3):
            row[i + k] = (colour[k] * alpha + row[i + k] * base_a * (1 - alpha)) / out_a
        arow[x] = out_a

    def shape(self, sdf, box, fill, alpha=1.0, soft=0.0):
        """Fill the shape given by the signed distance function `sdf` over
        the bounding box (x0, y0, x1, y1). `fill(px, py)` gives the colour.
        `soft` > 0 blurs the edge over that many pixels (a shadow)."""
        x0, y0, x1, y1 = box
        pad = int(soft) + 2
        for y in range(max(0, int(y0) - pad), min(self.h, int(y1) + pad + 1)):
            py = y + 0.5
            for x in range(max(0, int(x0) - pad), min(self.w, int(x1) + pad + 1)):
                px = x + 0.5
                d = sdf(px, py)
                if soft > 0.0:
                    cover = 1.0 - smoothstep(-soft, soft, d)
                else:
                    cover = clamp01(0.5 - d)
                if cover > 0.0:
                    self.over(x, y, fill(px, py), alpha * cover)

    def capsule(self, x, y, length, thickness, top, bottom, alpha=1.0, shadow=0.0):
        """A bar with round ends and a vertical gradient, (x, y) its top left
        corner. `shadow` > 0 first drops a soft shadow below it."""
        r = thickness / 2
        cx, cy = x + length / 2, y + r
        if shadow > 0.0:
            dy = shadow * 0.45
            self.shape(lambda px, py: rounded_box_sdf(px, py, cx, cy + dy, length / 2, r, r),
                       (x - shadow, y - shadow + dy, x + length + shadow, y + thickness + shadow + dy),
                       lambda px, py: BLACK, 0.40, soft=shadow)
        self.shape(lambda px, py: rounded_box_sdf(px, py, cx, cy, length / 2, r, r),
                   (x, y, x + length, y + thickness),
                   lambda px, py: mix(top, bottom, clamp01((py - y) / thickness)), alpha)

    def flat(self, background):
        """Rows of (r, g, b) bytes, composited over an opaque background."""
        rows = []
        for y in range(self.h):
            row, arow, out = self.rgb[y], self.a[y], bytearray()
            for x in range(self.w):
                a = arow[x]
                for k in range(3):
                    out.append(round(background[k] + (row[3 * x + k] - background[k]) * a))
            rows.append(bytes(out))
        return rows

    def write_bmp(self, path, background=WHITE):
        """A 24-bit, bottom-up Windows bitmap (any Inno Setup 6 reads it)."""
        pad = (4 - (self.w * 3) % 4) % 4
        body = bytearray()
        for row in reversed(self.flat(background)):
            for i in range(0, len(row), 3):
                body += bytes((row[i + 2], row[i + 1], row[i]))
            body += b"\0" * pad
        header = struct.pack("<2sIHHI", b"BM", 54 + len(body), 0, 0, 54)
        info = struct.pack("<IiiHHIIiiII", 40, self.w, self.h, 1, 24, 0, len(body), 2835, 2835, 0, 0)
        path.write_bytes(header + info + body)

    def write_png(self, path):
        """An 8-bit RGBA PNG with straight alpha."""
        raw = bytearray()
        for y in range(self.h):
            raw.append(0)
            row, arow = self.rgb[y], self.a[y]
            for x in range(self.w):
                a = arow[x]
                if a <= 0.0:
                    raw += b"\0\0\0\0"
                else:
                    raw += bytes((round(row[3 * x]), round(row[3 * x + 1]), round(row[3 * x + 2]), round(a * 255)))

        def chunk(kind, data):
            return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

        ihdr = struct.pack(">IIBBBBB", self.w, self.h, 8, 6, 0, 0, 0)
        path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
                         + chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b""))


def pipeline_bars(c, x0, y0, scale, shadow=0.0, alpha=1.0):
    """The icon's three bars: one instruction per row, each one stage later
    than the row above. `scale` maps the icon's 1024-unit grid to pixels."""
    length, thickness = 280.8 * scale, 93.6 * scale
    for i, (top, bottom) in enumerate(BARS):
        c.capsule(x0 + i * 93.6 * scale, y0 + i * 140.4 * scale, length, thickness,
                  top, bottom, alpha, shadow)


def draw_icon(c, size, ox=0.0, oy=0.0):
    """The simpipe icon (packaging/assets/simpipe.svg) at `size` pixels."""
    k = size / 1024.0
    half, radius = 412 * k, 186 * k
    cx, cy = ox + 512 * k, oy + 512 * k
    box = (cx - half, cy - half, cx + half, cy + half)

    def body(px, py):
        return rounded_box_sdf(px, py, cx, cy, half, half, radius)

    # The drop shadow under the tile, then the tile: a slate gradient with
    # a soft blue glow, and a faint light rim.
    blur = max(1.2, 16 * k)
    c.shape(lambda px, py: rounded_box_sdf(px, py, cx, cy + 14 * k, half, half, radius),
            (box[0] - blur, box[1] - blur, box[2] + blur, box[3] + blur + 14 * k),
            lambda px, py: BLACK, 0.45, soft=blur)

    def tile(px, py):
        t = clamp01((py - box[1]) / (2 * half))
        colour = mix(SLATE_TOP, SLATE_BOTTOM, t)
        d = math.hypot(px - cx, py - (oy + 430 * k)) / (520 * k)
        glow = 0.13 * (1 - d / 0.55) + 0.05 * (d / 0.55) if d < 0.55 else 0.05 * max(0.0, (1 - d) / 0.45)
        return mix(colour, GLOW, max(glow, 0.0))

    c.shape(body, box, tile)
    rim = max(0.8, 3 * k)
    c.shape(lambda px, py: abs(body(px, py) + rim / 2) - rim / 2, box,
            lambda px, py: WHITE, 0.13)
    pipeline_bars(c, ox + 278 * k, oy + 324.8 * k, k, shadow=max(0.8, 8 * k))


def wizard_image(w, h):
    """The panel beside the welcome and finish pages: the icon's slate and
    glow, its three bars large in the upper part, and below them a faint
    pipeline diagram (instructions flowing through the stages) that fades
    towards the bottom."""
    s = w / 164.0
    c = Canvas(w, h, SLATE_BOTTOM, 1.0)
    gx, gy, gr = w * 0.5, h * 0.30, w * 1.05
    for y in range(h):
        base = mix(SLATE_TOP, SLATE_BOTTOM, y / (h - 1))
        row = c.rgb[y]
        for x in range(w):
            d = math.hypot(x + 0.5 - gx, y + 0.5 - gy) / gr
            g = 0.20 * max(0.0, 1 - d) ** 2
            px = mix(base, GLOW, g)
            row[3 * x:3 * x + 3] = px

    # The stage columns of the diagram, as hairlines.
    rows, cols, step = 5, 7, 16.0 * s
    left = (w - (cols - 1) * step) / 2
    top, bottom = h * 0.62, h * 0.93
    for i in range(cols):
        x = left + i * step
        c.shape(lambda px, py, x=x: max(abs(px - x) - 0.5 * s, max(top - py, py - bottom)),
                (x - s, top, x + s, bottom),
                lambda px, py: WHITE,
                0.05)
    # Rows of the diagram: each instruction goes through the three stages,
    # starting one column later than the one above, fading as it goes down.
    bar, thick = 13.0 * s, 5.2 * s
    gap = (bottom - top - rows * thick) / (rows - 1)
    for r in range(rows):
        y = top + r * (thick + gap)
        fade = 0.50 * (1 - r / rows) ** 1.3 + 0.08
        for stage, (t, b) in enumerate(BARS):
            x = left + (r + stage) * step - bar / 2
            c.capsule(x, y, bar, thick, t, b, fade)

    # The icon's bars, large, in the upper part.
    scale = 118.0 * s / 468.0  # the three bars span 468 icon units across
    pipeline_bars(c, (w - 468 * scale) / 2, h * 0.215, scale, shadow=6 * s)

    # A hairline on the right edge, where the panel meets the page.
    for y in range(h):
        c.over(w - 1, y, WHITE, 0.06)
    return c


def small_image(n, background_alpha):
    c = Canvas(n, n, WHITE, background_alpha)
    draw_icon(c, n)
    return c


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
    """The license, reflowed into paragraphs so that it wraps in the page."""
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
        r"the license notices of the software simpipe is built from, and of the "
        r"setup program, are in THIRD-PARTY-LICENSES.txt in the installation folder.",
    ]
    parts = [
        r"{\rtf1\ansi\ansicpg1252\deff0\nouicompat",
        r"{\fonttbl{\f0\fswiss\fcharset0 Segoe UI;}}",
        r"\viewkind4\uc1\pard\sa120\f0\fs18",
    ]
    for text in notice:
        parts.append(text + r"\par")
    parts.append(r"\pard\sa100\fs16")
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
    written = []
    for w, h in WIZARD_SIZES:
        p = outdir / f"wizard-{w}x{h}.bmp"
        wizard_image(w, h).write_bmp(p)
        written.append(p)
    for n in SMALL_SIZES:
        p = outdir / f"small-{n}.bmp"
        small_image(n, 1.0).write_bmp(p)
        written.append(p)
        p = outdir / f"small-dark-{n}.png"
        small_image(n, 0.0).write_png(p)
        written.append(p)
    p = outdir / "license.rtf"
    license_rtf(p)
    written.append(p)
    total = sum(f.stat().st_size for f in written)
    print(f"{outdir}: {len(written)} files, {total / 1024:.0f} KiB")


if __name__ == "__main__":
    main()

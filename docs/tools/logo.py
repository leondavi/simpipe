#!/usr/bin/env python3
"""Generate the simpipe logo assets (standard library only).

Usage:
    python3 docs/tools/logo.py

Writes, under docs/assets/img/:
    logo-mark.svg          the mark alone (three staggered pipeline bars)
    logo-dark.svg          mark + wordmark for dark backgrounds
    logo-light.svg         mark + wordmark for light backgrounds
    app-icon.svg           1024x1024 application icon (render to PNG for the GUI)
    favicon.svg            32x32 site icon

The mark is three rounded bars stepping down and to the right, like
instructions moving through pipeline stages. Colours match the GUI's stage
palette (fetch blue, decode violet, execute amber).
"""
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "assets" / "img"
BLUE, VIOLET, AMBER = "#4C8DFF", "#A07CFF", "#FFB23E"
BLUE_HI, VIOLET_HI, AMBER_HI = "#6FA6FF", "#B89BFF", "#FFC766"
FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"

# Bar geometry on a 100x100 grid (same proportions as the GUI's 22 px mark:
# bars 12x4 with radius 2, stepping 4 right and 6 down).
BAR_W, BAR_H = 54.0, 18.0
STEP_X, STEP_Y = 18.0, 27.0
X0 = (100 - (BAR_W + 2 * STEP_X)) / 2
Y0 = (100 - (BAR_H + 2 * STEP_Y)) / 2


def bars(scale=1.0, dx=0.0, dy=0.0, gradient=False, ids=("b", "v", "a")):
    out = []
    cols = [(BLUE, BLUE_HI), (VIOLET, VIOLET_HI), (AMBER, AMBER_HI)]
    for k, (base, hi) in enumerate(cols):
        x = dx + (X0 + k * STEP_X) * scale
        y = dy + (Y0 + k * STEP_Y) * scale
        w, h = BAR_W * scale, BAR_H * scale
        fill = f"url(#g{ids[k]})" if gradient else base
        out.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{h / 2:.2f}" fill="{fill}"/>')
    return "\n  ".join(out)


def bar_gradients(ids=("b", "v", "a")):
    cols = [(BLUE, BLUE_HI), (VIOLET, VIOLET_HI), (AMBER, AMBER_HI)]
    return "\n    ".join(
        f'<linearGradient id="g{i}" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0" stop-color="{hi}"/><stop offset="1" stop-color="{base}"/></linearGradient>'
        for i, (base, hi) in zip(ids, cols)
    )


def mark_svg():
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" width="100" height="100" '
        'role="img" aria-label="simpipe">\n  ' + bars() + "\n</svg>\n"
    )


def wordmark_svg(text_color, sub_color):
    # Mark on the left (scaled into a 64 px tall box), "simpipe" to its right.
    s = 0.64
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 330 72" width="330" height="72" role="img" aria-label="simpipe">
  {bars(scale=s, dx=2, dy=4)}
  <text x="78" y="50" font-family="{FONT}" font-size="44" font-weight="700" letter-spacing="-1.2" fill="{text_color}">simpipe</text>
</svg>
"""


def app_icon_svg():
    # 1024 canvas with the body inset like a desktop app icon (824 px body).
    body, inset, radius = 824, 100, 186
    s = 5.2  # bars scaled to ~520 px wide inside the body
    span_w = (BAR_W + 2 * STEP_X) * s
    span_h = (BAR_H + 2 * STEP_Y) * s
    dx = (1024 - span_w) / 2 - X0 * s
    dy = (1024 - span_h) / 2 - Y0 * s
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024" width="1024" height="1024">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#1b2230"/><stop offset="1" stop-color="#0a0d13"/>
    </linearGradient>
    <radialGradient id="glow" gradientUnits="userSpaceOnUse" cx="512" cy="430" r="520">
      <stop offset="0" stop-color="#6aa6ff" stop-opacity="0.13"/>
      <stop offset="0.55" stop-color="#6aa6ff" stop-opacity="0.05"/>
      <stop offset="1" stop-color="#6aa6ff" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="rim" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#ffffff" stop-opacity="0.22"/><stop offset="0.5" stop-color="#ffffff" stop-opacity="0.04"/>
      <stop offset="1" stop-color="#ffffff" stop-opacity="0.10"/>
    </linearGradient>
    {bar_gradients()}
    <filter id="shadow" filterUnits="userSpaceOnUse" x="0" y="0" width="1024" height="1024">
      <feDropShadow dx="0" dy="14" stdDeviation="16" flood-color="#000000" flood-opacity="0.45"/>
    </filter>
    <filter id="drop" filterUnits="userSpaceOnUse" x="0" y="0" width="1024" height="1024">
      <feDropShadow dx="0" dy="6" stdDeviation="8" flood-color="#000000" flood-opacity="0.35"/>
    </filter>
  </defs>
  <g filter="url(#shadow)">
    <rect x="{inset}" y="{inset}" width="{body}" height="{body}" rx="{radius}" fill="url(#bg)"/>
  </g>
  <rect x="{inset}" y="{inset}" width="{body}" height="{body}" rx="{radius}" fill="url(#glow)"/>
  <rect x="{inset + 1.5}" y="{inset + 1.5}" width="{body - 3}" height="{body - 3}" rx="{radius - 1.5}" fill="none" stroke="url(#rim)" stroke-width="3"/>
  <g filter="url(#drop)">
  {bars(scale=s, dx=dx, dy=dy, gradient=True)}
  </g>
</svg>
"""


def favicon_svg():
    # 32x32: dark rounded tile with the mark.
    s = 0.25
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
        '<rect x="1" y="1" width="30" height="30" rx="8" fill="#0d1117"/>'
        '<rect x="1" y="1" width="30" height="30" rx="8" fill="none" stroke="#2b3443"/>'
        + bars(scale=s, dx=3.5, dy=3.5).replace("\n  ", "")
        + "</svg>\n"
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    files = {
        "logo-mark.svg": mark_svg(),
        "logo-dark.svg": wordmark_svg("#e6edf3", "#8d99a8"),
        "logo-light.svg": wordmark_svg("#1f2328", "#57606a"),
        "app-icon.svg": app_icon_svg(),
        "favicon.svg": favicon_svg(),
    }
    for name, svg in files.items():
        (OUT / name).write_text(svg)
        print(f"wrote docs/assets/img/{name}")


if __name__ == "__main__":
    main()

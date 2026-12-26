#!/usr/bin/env python3
"""Check WCAG 2.x contrast of the website's colour pairs in both themes.

    python3 docs/tools/check_contrast.py        # exit code 1 if a pair fails

Reads the theme tokens from docs/assets/css/site.css and docs.css, resolves
the colour pairs used for text (AA: 4.5:1 for body text, 3:1 for large text
and non-text graphics) and prints a table. Standard library only.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

CSS = Path(__file__).resolve().parents[1] / "assets" / "css"


def tokens(theme: str) -> dict[str, str]:
    """Custom properties for a theme: blocks that apply to :root first, then the theme's own block."""
    blocks = []
    for f in ("site.css", "docs.css"):
        text = re.sub(r"/\*[\s\S]*?\*/", "", (CSS / f).read_text())
        blocks += re.findall(r"([^{}]+)\{([^{}]*)\}", text)
    out: dict[str, str] = {}
    want = f'[data-theme="{theme}"]'
    for stage in ("root", "theme"):
        for sel, body in blocks:
            sels = [x.strip() for x in sel.split(",")]
            hit = (":root" in sels) if stage == "root" else (want in sels)
            if hit:
                out.update(dict((k, v.strip()) for k, v in re.findall(r"(--[\w-]+)\s*:\s*([^;]+);", body)))
    return out


def rgb(c: str, tok: dict[str, str]) -> tuple[float, float, float, float]:
    c = c.strip()
    m = re.match(r"var\((--[\w-]+)\)", c)
    if m:
        return rgb(tok[m.group(1)], tok)
    if c.startswith("#"):
        h = c[1:]
        if len(h) == 3:
            h = "".join(x * 2 for x in h)
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), 1.0)
    m = re.match(r"rgba?\(([^)]+)\)", c)
    if m:
        p = [float(x) for x in m.group(1).split(",")]
        return (p[0], p[1], p[2], p[3] if len(p) > 3 else 1.0)
    raise ValueError(c)


def over(fg, bg):
    a = fg[3]
    return tuple(fg[i] * a + bg[i] * (1 - a) for i in range(3)) + (1.0,)


def mix(c1, pct: float, c2):
    """color-mix(in srgb, c1 pct%, c2) for opaque colours."""
    p = pct / 100
    return tuple(c1[i] * p + c2[i] * (1 - p) for i in range(3)) + (1.0,)


def lum(c) -> float:
    def ch(v):
        v /= 255
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    return 0.2126 * ch(c[0]) + 0.7152 * ch(c[1]) + 0.0722 * ch(c[2])


def ratio(a, b) -> float:
    la, lb = lum(a), lum(b)
    return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)


def main() -> int:
    fails = 0
    for theme in ("dark", "light"):
        t = tokens(theme)
        C = lambda name: rgb(f"var(--{name})", t)  # noqa: E731
        pairs = []
        for fg in ("text", "text-2", "text-3", "accent"):
            for bg in ("bg", "bg-alt", "surface", "surface-2", "surface-3"):
                pairs.append((f"{fg} on {bg}", C(fg), C(bg), 4.5))
        for kind in ("tip", "note", "warning", "new"):
            cbg = mix(C(f"callout-{kind}"), 7, C("surface"))
            pairs.append((f"callout {kind}: text-2 on tinted background", C("text-2"), cbg, 4.5))
            pairs.append((f"callout {kind}: accent link on tinted background", C("accent"), cbg, 4.5))
            pairs.append((f"callout {kind}: icon and border on surface", C(f"callout-{kind}"), C("surface"), 3.0))
        badge_bg = over(C("badge-bg"), C("surface"))
        pairs.append(("badge text on badge", C("badge-text"), badge_bg, 4.5))
        pairs.append(("search mark: text on highlight", C("text"), over(C("mark-bg"), C("surface")), 4.5))
        pairs.append(("toc active (accent) on bg", C("accent"), C("bg"), 4.5))
        pairs.append(("sub-tab number (accent) on its tint", C("accent"), over(C("accent-soft"), C("surface")), 4.5))
        for name in ("green", "amber", "rose", "blue", "violet"):
            pairs.append((f"diagram {name} stroke on surface (graphics)", C(name), C("surface"), 3.0))
        # code surfaces are dark in both themes
        code_bg = rgb(t["--code-bg"], t)
        for name, val in [("code text", t["--code-text"]), ("code comment", "#96a3b5"), ("code string", t["--code-str"]),
                          ("code keyword", t["--code-key"]), ("code function", t["--code-fn"]), ("code label", t["--code-num"]),
                          ("code bar label", t["--code-dim"])]:
            pairs.append((f"{name} on code background", rgb(val, t), code_bg, 4.5))
        pairs.append(("output text on output background", rgb("#c9d3df", t), rgb("#080b11", t), 4.5))
        pairs.append(("output label on output bar", rgb("#a6b2c3", t), rgb(t["--code-bar"], t), 4.5))
        # pipeline diagram letters
        dark_letter, light_letter = rgb("#0b0f17", t), rgb("#f2f6fa", t)
        for st, col, letter in [("F", "#60a5fa", dark_letter), ("D", "#a78bfa", dark_letter), ("X", "#f59e0b", dark_letter),
                                ("long X", "#ff6a3d", dark_letter), ("R", "#e6edf3", dark_letter), ("Q", "#2b5670", light_letter),
                                ("C", "#2a6648", light_letter)]:
            pairs.append((f"pipeline letter on {st}", letter, rgb(col, t), 4.5))
        print(f"\n{theme} theme")
        for name, fg, bg, need in pairs:
            r = ratio(over(fg, bg), bg)
            ok = r >= need
            fails += not ok
            print(f"  {'ok  ' if ok else 'FAIL'} {r:5.2f} (need {need})  {name}")
    print(f"\n{'all pairs pass' if not fails else f'{fails} pair(s) below WCAG AA'}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Generate the Python figures of the website and the guide (light and dark SVG).

Usage:
    python3 docs/tools/python_figures.py           # write the figures
    python3 docs/tools/python_figures.py --check   # exit 1 if a committed figure is stale

Writes docs/assets/figures/py-{overview,mode,call,builder}-{light,dark}.svg:

* py-overview: how Python fits into the simulator (slots, the two kinds of
  unit, the Rust/Python boundary, in-process and delegated runs);
* py-mode: Python mode off and on, the turning-on steps and the trust gate;
* py-call: inside one call of a Python component, and the stability checks;
* py-builder: from CpuArch/GpuArch objects to runs, the CLI and the app.

The palette and the block colours are those of the architecture figures
(src_rs/simpipe-core/src/figure/theme.rs): compute blue, memory teal, DRAM
green, built-in Rust units amber, Python components rose. Every text is real
text in the site's font stack. The script checks, for each text, its WCAG
contrast against the surface it sits on (4.5:1, or 3:1 for large text) and
that it fits the width it was given, and fails on any miss. Standard library
only; the output is deterministic.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parents[1] / "assets" / "figures"
W = 1200
SANS = "Inter, ui-sans-serif, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"
MONO = "'JetBrains Mono', ui-monospace, 'SF Mono', Menlo, Consolas, 'Liberation Mono', monospace"

# The architecture figures' palettes (figure/theme.rs).
PALETTES: Dict[str, Dict[str, object]] = {
    "dark": dict(
        bg="#0d1117", card="#161b22", card2="#1c2330", border="#30363d", text="#e6edf3",
        text2="#aeb8c4", text3="#8d98a6", line="#5b6675", blue="#6aa6ff", teal="#3dd6c6",
        violet="#a78bfa", amber="#f7c04a", rose="#ff7eb6", green="#4ade9a", tint=0.13, edge=0.42,
        dark=True, shadow="#000000", shadow_op=0.45,
    ),
    "light": dict(
        bg="#ffffff", card="#f6f8fa", card2="#eef2f6", border="#d0d7de", text="#1f2328",
        text2="#4b5563", text3="#5f6672", line="#8b949e", blue="#2563eb", teal="#0b7a70",
        violet="#7c3aed", amber="#8a5a12", rose="#be185d", green="#137a3a", tint=0.08, edge=0.38,
        dark=False, shadow="#0f172a", shadow_op=0.10,
    ),
}

# Code surfaces stay dark in both themes, as on the site.
CODE_BG, CODE_LINE, CODE_TEXT = "#0b0f17", "#1f2836", "#dfe5ee"
CODE_KEY, CODE_FN, CODE_STR = "#c4b5fd", "#93c5fd", "#7ee0cb"

# Kinds of block and their accents, as in the architecture figures.
KIND = {"engine": "blue", "mem": "teal", "ic": "violet", "dram": "green", "rust": "amber", "py": "rose",
        "neutral": "line", "off": "text3"}


def _rgb(h: str) -> Tuple[int, int, int]:
    v = int(h.lstrip("#"), 16)
    return (v >> 16) & 255, (v >> 8) & 255, v & 255


def blend(a: str, b: str, t: float) -> str:
    """`a` over `b` with opacity `t`."""
    (ar, ag, ab), (br, bg, bb) = _rgb(a), _rgb(b)

    def m(x: int, y: int) -> int:
        return max(0, min(255, round(x * t + y * (1 - t))))

    return f"#{m(ar, br):02x}{m(ag, bg):02x}{m(ab, bb):02x}"


def contrast(a: str, b: str) -> float:
    def lum(h: str) -> float:
        def c(v: int) -> float:
            s = v / 255
            return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4

        r, g, bl = _rgb(h)
        return 0.2126 * c(r) + 0.7152 * c(g) + 0.0722 * c(bl)

    x, y = lum(a), lum(b)
    return (max(x, y) + 0.05) / (min(x, y) + 0.05)


def text_width(s: str, size: float, mono: bool = False) -> float:
    """Approximate advance width (the estimate of figure/theme.rs, a little generous)."""
    if mono:
        return len(s) * size * 0.61
    em = 0.0
    for c in s:
        if c in "il.,:;'|! j":
            em += 0.29
        elif c in "ftrI()[]-/":
            em += 0.38
        elif c in "mwMW":
            em += 0.84
        elif c.isupper() or c.isdigit():
            em += 0.64
        else:
            em += 0.55
    return em * size


def fmt(v: float) -> str:
    return f"{v:.1f}".rstrip("0").rstrip(".")


class Fig:
    """An SVG under construction, with contrast and fit checks for its text."""

    def __init__(self, theme: str, h: int, title: str, desc: str):
        self.theme = theme
        self.p = PALETTES[theme]
        self.h = h
        self.title = title
        self.desc = desc
        self.parts: List[str] = []
        self.markers: Dict[Tuple[str, bool], str] = {}
        self.problems: List[str] = []

    # -------------------------------------------------------------- colours
    def c(self, key: str) -> str:
        """A palette colour, by its name or by a kind of block."""
        return str(self.p[KIND.get(key, key)])

    def accent(self, kind: str) -> str:
        return self.c(KIND.get(kind, kind))

    def fill(self, kind: str, t: Optional[float] = None) -> str:
        return blend(self.accent(kind), self.c("bg"), float(self.p["tint"]) if t is None else t)

    def stroke(self, kind: str) -> str:
        return blend(self.accent(kind), self.c("bg"), float(self.p["edge"]))

    # -------------------------------------------------------------- shapes
    def add(self, s: str) -> None:
        self.parts.append(s)

    def rect(self, x: float, y: float, w: float, h: float, fill: str, stroke: Optional[str] = None,
             rx: float = 10, dash: Optional[str] = None, shadow: bool = False, sw: float = 1) -> None:
        a = f'<rect x="{fmt(x)}" y="{fmt(y)}" width="{fmt(w)}" height="{fmt(h)}" rx="{fmt(rx)}" fill="{fill}"'
        if stroke:
            a += f' stroke="{stroke}"'
            if sw != 1:
                a += f' stroke-width="{fmt(sw)}"'
        if dash:
            a += f' stroke-dasharray="{dash}"'
        if shadow:
            a += ' filter="url(#sh)"'
        self.add(a + "/>")

    def text(self, x: float, y: float, s: str, size: float = 12, color: str = "text", on: str = "card",
             weight: int = 400, anchor: str = "start", mono: bool = False, spacing: float = 0,
             maxw: Optional[float] = None) -> float:
        """Draw `s`; `on` is the surface behind it (a colour or a palette key), for the contrast check."""
        fg = self.c(color) if not color.startswith("#") else color
        bg = self.c(on) if not on.startswith("#") else on
        large = size >= 18.6 or (size >= 14 and weight >= 700)
        need = 3.0 if large else 4.5
        cr = contrast(fg, bg)
        if cr < need:
            self.problems.append(f"contrast {cr:.2f} < {need} for {s!r} ({fg} on {bg})")
        w = text_width(s, size, mono) + spacing * len(s)
        if maxw is not None and w > maxw:
            self.problems.append(f"{s!r} is about {w:.0f} px wide, more than {maxw:.0f}")
        a = f'<text x="{fmt(x)}" y="{fmt(y)}" font-size="{fmt(size)}"'
        if mono:
            a += ' class="m"'
        if weight != 400:
            a += f' font-weight="{weight}"'
        if anchor != "start":
            a += f' text-anchor="{anchor}"'
        if spacing:
            a += f' letter-spacing="{fmt(spacing)}"'
        self.add(a + f' fill="{fg}">{escape(s)}</text>')
        return w

    def caps(self, x: float, y: float, s: str, color: str, on: str = "bg", anchor: str = "start",
             size: float = 9.5) -> float:
        return self.text(x, y, s.upper(), size=size, color=color, on=on, weight=700, spacing=1.2,
                         anchor=anchor)

    def marker(self, color: str, start: bool = False) -> str:
        key = (color, start)
        if key not in self.markers:
            self.markers[key] = f"a{len(self.markers)}"
        return self.markers[key]

    def path(self, pts: Sequence[Tuple[float, float]], color: str = "line", width: float = 1.5,
             head: bool = True, dash: Optional[str] = None, start_head: bool = False) -> None:
        col = self.c(color) if not color.startswith("#") else color
        d = "M" + " L".join(f"{fmt(x)} {fmt(y)}" for x, y in pts)
        a = f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{fmt(width)}" stroke-linejoin="round"'
        if dash:
            a += f' stroke-dasharray="{dash}"'
        if head:
            a += f' marker-end="url(#{self.marker(col)})"'
        if start_head:
            a += f' marker-start="url(#{self.marker(col, True)})"'
        self.add(a + "/>")

    def card(self, x: float, y: float, w: float, h: float, kind: str, title: str, sub: str = "",
             shadow: bool = True, title_size: float = 14, tinted: bool = True) -> None:
        """A block in the architecture figures' style: tinted fill, accent bar on the left."""
        fill = self.fill(kind) if tinted else self.c("card")
        self.rect(x, y, w, h, fill, self.stroke(kind) if tinted else self.c("border"), shadow=shadow)
        self.rect(x, y + 10, 3, h - 20, self.accent(kind), rx=1.5)
        if title:
            self.text(x + 16, y + 25, title, size=title_size, weight=650, on=fill, maxw=w - 28)
        if sub:
            self.text(x + 16, y + 43, sub, size=11.5, color="text2", on=fill, maxw=w - 28)

    def chip(self, x: float, y: float, w: float, label: str, kind: str = "neutral", h: float = 24,
             mono: bool = False, size: float = 11, strong: bool = False, dash: Optional[str] = None,
             anchor: str = "middle", color: str = "text") -> None:
        if kind == "neutral":
            fill, stroke = self.c("card2"), self.c("border")
        else:
            fill = self.fill(kind, 0.24 if strong else None)
            stroke = self.stroke(kind)
        self.rect(x, y, w, h, fill, stroke, rx=6, dash=dash)
        tx = x + w / 2 if anchor == "middle" else x + 9
        self.text(tx, y + h / 2 + size * 0.36, label, size=size, mono=mono, on=fill, anchor=anchor,
                  maxw=w - 10, weight=600 if not mono else 400, color=color)

    def badge(self, x: float, y: float, label: str, kind: str, solid: bool = False, size: float = 10.5,
              dash: Optional[str] = None) -> float:
        """A pill-shaped text badge; returns its width."""
        w = text_width(label, size) + 0.8 * len(label) + 18
        h = size + 9
        if solid:
            fill = self.accent(kind)
            self.rect(x, y, w, h, fill, rx=h / 2)
            self.text(x + w / 2, y + h / 2 + size * 0.36, label, size=size, color="bg", on=fill,
                      weight=700, anchor="middle", spacing=0.4)
        else:
            fill = self.fill(kind, 0.2 if self.p["dark"] else 0.09)
            self.rect(x, y, w, h, fill, self.stroke(kind), rx=h / 2, dash=dash)
            self.text(x + w / 2, y + h / 2 + size * 0.36, label, size=size, color=KIND.get(kind, kind),
                      on=fill, weight=650, anchor="middle")
        return w

    def code(self, x: float, y: float, lines: Sequence[Sequence[Tuple[str, str]]], size: float = 11,
             lead: float = 19) -> None:
        """Syntax-coloured lines on a code surface; leading spaces become an indent (SVG drops them)."""
        for i, runs in enumerate(lines):
            cx = x
            for s, col in runs:
                stripped = s.lstrip(" ")
                cx += (len(s) - len(stripped)) * size * 0.6
                self.text(cx, y + i * lead, stripped, size=size, color=col, on=CODE_BG, mono=True)
                cx += len(stripped) * size * 0.6

    def num(self, cx: float, cy: float, n: str, kind: str) -> None:
        """A numbered step disc."""
        fill = self.accent(kind)
        self.add(f'<circle cx="{fmt(cx)}" cy="{fmt(cy)}" r="10" fill="{fill}"/>')
        self.text(cx, cy + 4, n, size=11, color="bg", on=fill, weight=750, anchor="middle")

    def header(self, title: str, sub: str) -> None:
        self.text(28, 46, title, size=21, weight=700, on="bg")
        self.text(28, 67, sub, size=12.5, color="text2", on="bg", maxw=W - 56)
        self.add(f'<line x1="28" y1="82" x2="{W - 28}" y2="82" stroke="{self.c("border")}"/>')

    def legend(self, y: float, items: Sequence[Tuple[str, str]], x: float = 28) -> None:
        for label, kind in items:
            self.rect(x, y - 9, 12, 12, self.fill(kind, 0.35), self.accent(kind), rx=3)
            x += 18 + self.text(x + 18, y + 1, label, size=11, color="text2", on="bg") + 22

    # -------------------------------------------------------------- output
    def svg(self) -> str:
        p = self.p
        defs = [
            '<filter id="sh" x="-4%" y="-6%" width="108%" height="118%">'
            f'<feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="{p["shadow"]}" '
            f'flood-opacity="{p["shadow_op"]}"/></filter>'
        ]
        for (col, start), mid in self.markers.items():
            if start:
                defs.append(f'<marker id="{mid}" viewBox="0 0 8 8" refX="1" refY="4" markerWidth="8" '
                            f'markerHeight="8" orient="auto" markerUnits="userSpaceOnUse">'
                            f'<path d="M8 0L0 4L8 8z" fill="{col}"/></marker>')
            else:
                defs.append(f'<marker id="{mid}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="8" '
                            f'markerHeight="8" orient="auto" markerUnits="userSpaceOnUse">'
                            f'<path d="M0 0L8 4L0 8z" fill="{col}"/></marker>')
        style = f"text{{font-family:{SANS}}}.m{{font-family:{MONO}}}"
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{self.h}" viewBox="0 0 {W} {self.h}" '
            f'role="img" aria-labelledby="t d">'
            f'<title id="t">{escape(self.title)}</title><desc id="d">{escape(self.desc)}</desc>'
            f"<style>{escape(style)}</style><defs>{''.join(defs)}</defs>"
            f'<rect x="0.5" y="0.5" width="{W - 1}" height="{self.h - 1}" rx="14" fill="{p["bg"]}" '
            f'stroke="{p["border"]}"/>' + "".join(self.parts) + "</svg>\n"
        )


# ====================================================================== figure 1
DEV_H = 330


def overview(theme: str) -> Fig:
    f = Fig(
        theme, 820, "How Python fits into the simulator",
        "The simulation engine, written in Rust, holds the CPU cores with their caches and DRAM, and the GPU "
        "compute units with their L1, L2 and DRAM. Programs reach custom-unit slots with cx instructions on "
        "the CPU and xop instructions on the GPU. Each slot holds either a built-in Rust unit, which runs at "
        "full speed and is always available, or a Python component: an hw.Accelerator or hw.GpuUnit class "
        "written with NumPy, optionally PyTorch. At the boundary the engine passes the operands and the ports "
        "as NumPy views, and the component returns its results with ctx.latency and ctx.busy; the timing "
        "model stays in the engine. From the Python API the engine and the components share one process; "
        "the simpipe command and the desktop app, which contain no Python, hand such runs to a delegate "
        "child process, python -m simpipe delegate, in the private environment of Python mode.",
    )
    f.header("How Python fits into the simulator",
             "Programs reach custom-unit slots with cx (CPU) and xop (GPU) instructions. A slot holds a "
             "built-in Rust unit or a Python component; timing always stays in the engine.")

    # ---------------------------------------------------------------- engine
    ex, ey, ew, eh = 28, 104, 536, 436
    f.rect(ex, ey, ew, eh, f.c("card"), f.c("border"), rx=14, dash="4 4")
    f.caps(ex + 16, ey + 24, "Simulation engine", "blue", on="card")
    f.badge(ex + ew - 16 - 52, ey + 10, "Rust", "engine")

    def device(x: float, y: float, w: float, name: str, sub: str, unit: str, pipes: Sequence[str],
               slot_label: str, slots: Sequence[Tuple[str, str]], mem: Sequence[Tuple[str, str]]) -> None:
        h = DEV_H
        f.card(x, y, w, h, "engine", name, sub, shadow=True)
        fill = f.fill("engine")
        # A stack of units: two offset outlines behind the first.
        ux, uy, uw, uh = x + 14, y + 62, w - 28, 116
        for k in (2, 1):
            f.rect(ux + 4 * k, uy - 4 * k, uw, uh, f.c("card2"), f.stroke("engine"), rx=9)
        f.rect(ux, uy, uw, uh, f.c("card"), f.stroke("engine"), rx=9)
        f.text(ux + 10, uy + 19, unit, size=12, weight=650, on="card")
        pw = (uw - 20 - 6 * (len(pipes) - 1)) / len(pipes)
        for i, pl in enumerate(pipes):
            f.chip(ux + 10 + i * (pw + 6), uy + 28, pw, pl, size=10.5, h=22)
        # The custom-unit slots, the hook for both kinds of unit.
        f.text(ux + 10, uy + 70, slot_label, size=10, color="text3", on="card", weight=600)
        sw = (uw - 20 - 6 * (len(slots) - 1)) / len(slots)
        for i, (sl, kind) in enumerate(slots):
            f.chip(ux + 10 + i * (sw + 6), uy + 78, sw, sl, kind=kind, size=10.5, h=24, mono=True,
                   dash=None if kind != "neutral" else "3 3",
                   color="text" if kind != "neutral" else "text3")
        # Memory below.
        my = uy + uh + 14
        for i, (a, kind) in enumerate(mem):
            cy = my + i * 33
            f.chip(ux, cy, uw, a, kind=kind, h=25, size=11)
            if i:
                f.path([(ux + uw / 2, cy - 8), (ux + uw / 2, cy)], color="line", width=1.2, head=False)

    device(ex + 14, ey + 42, 246, "CPU", "cores 1 to N", "Core 0",
                               ("Front end", "Window", "FUs"), "custom-unit slots (cx)",
                               (("0", "rust"), ("1", "py"), ("2", "neutral"), ("3", "neutral")),
                               (("L1I  ·  L1D", "mem"), ("L2", "mem"), ("L3, shared", "mem"),
                                ("DRAM", "dram")))
    device(ex + 276, ey + 42, 246, "GPU", "compute units 1 to N", "CU 0",
                               ("SG sched.", "ALU", "Matrix"), "custom units (xop.<name>)",
                               (("tmma", "rust"), ("pymma", "py"), ("+", "neutral")),
                               (("Local memory  ·  L1", "mem"), ("Crossbar  ·  L2", "mem"),
                                ("DRAM", "dram")))
    # The timing band.
    ty = ey + eh - 52
    tfill = f.fill("engine", 0.2)
    f.rect(ex + 14, ty, ew - 28, 40, tfill, f.stroke("engine"), rx=9)
    f.text(ex + 28, ty + 25, "Timing model", size=12.5, weight=700, on=tfill)
    f.text(ex + 124, ty + 25, "issue · latency · occupancy · cache traffic · completion, for every unit",
           size=11.5, color="text2", on=tfill, maxw=ew - 150)

    # ---------------------------------------------------------------- the two kinds of unit
    rx0, rw = 720, 452
    f.caps(rx0, ey + 24, "Each slot holds one of", "text3")
    # Built-in Rust unit.
    ry, rh = ey + 42, 146
    f.card(rx0, ry, rw, rh, "rust", "Built-in Rust unit", "Full speed, always available, no Python needed")
    rfill = f.fill("rust")
    names = ("builtin:mac_array", "builtin:dot", "builtin:tile_mma", "builtin:sg_dot")
    cw = (rw - 32 - 10) / 2
    for i, nm in enumerate(names):
        f.chip(rx0 + 16 + (i % 2) * (cw + 10), ry + 58 + (i // 2) * 32, cw, nm, kind="rust", mono=True,
               size=11, h=25)
    f.text(rx0 + 16, ry + rh - 14, "CPU: mac_array, dot   ·   GPU: tile_mma, sg_dot", size=10.5,
           color="text3", on=rfill)
    # "or"
    oy = ry + rh + 20
    f.add(f'<line x1="{rx0 + 40}" y1="{oy}" x2="{rx0 + rw / 2 - 22}" y2="{oy}" stroke="{f.c("border")}"/>')
    f.add(f'<line x1="{rx0 + rw / 2 + 22}" y1="{oy}" x2="{rx0 + rw - 40}" y2="{oy}" stroke="{f.c("border")}"/>')
    f.text(rx0 + rw / 2, oy + 4, "or", size=12, color="text3", on="bg", weight=600, anchor="middle")
    # Python component.
    py_y = oy + 20
    py_h = ey + eh - 12 - py_y
    f.card(rx0, py_y, rw, py_h, "py", "Python component", "")
    pfill = f.fill("py")
    f.badge(rx0 + 162, py_y + 11, "PY", "py", solid=True, size=9.5)
    f.text(rx0 + 16, py_y + 43, "A class with @hw.op methods, run on NumPy arrays", size=11.5,
           color="text2", on=pfill, maxw=rw - 28)
    # A few lines of code on a code surface (dark in both themes, like the site's code blocks).
    cx0, cy0, cwid, chh = rx0 + 16, py_y + 56, rw - 32, 72
    f.rect(cx0, cy0, cwid, chh, CODE_BG, CODE_LINE, rx=8)
    f.code(cx0 + 12, cy0 + 21, [
        (("class ", CODE_KEY), ("MacArray", CODE_FN), ("(hw.Accelerator):", CODE_TEXT)),
        (("    @hw.op", CODE_KEY), ("(0, ports={...})", CODE_TEXT)),
        (("    def ", CODE_KEY), ("mma", CODE_FN), ("(self, ctx, a, b, c): ...", CODE_TEXT)),
    ])
    by = cy0 + chh + 12
    bx = rx0 + 16
    bx += f.badge(bx, by, "NumPy", "py") + 8
    bx += f.badge(bx, by, "PyTorch, optional", "py", dash="3 3") + 8
    f.text(bx + 4, by + 13.5, "hw.Accelerator (cx)  ·  hw.GpuUnit (xop)", size=10.5, color="text3",
           on=pfill, maxw=rx0 + rw - bx - 16)
    f.text(rx0 + 16, py_y + py_h - 14, "Opt in: python_components=True in Python, or Python mode",
           size=10.5, color="text3", on=pfill, maxw=rw - 32)

    # ---------------------------------------------------------------- the boundary
    bxl, bxr = ex + ew, rx0
    mid = (bxl + bxr) / 2
    # Rust: a direct call.
    ry_mid = ry + 74
    f.path([(bxl + 4, ry_mid), (bxr - 4, ry_mid)], color="amber", width=1.8)
    f.text(mid, ry_mid - 8, "direct call", size=10.5, color="text3", on="bg", anchor="middle")
    # Python: the boundary with what crosses it.
    a1, a2 = py_y + 58, py_y + 136
    f.add(f'<line x1="{fmt(mid)}" y1="{py_y - 6}" x2="{fmt(mid)}" y2="{py_y + py_h}" '
          f'stroke="{f.stroke("py")}" stroke-width="1.5" stroke-dasharray="2 4"/>')
    # Labels sit on the background, over the boundary line.
    for top_, h_ in ((py_y - 24, 16), (a1 - 36, 33), (a2 - 36, 33), (a2 + 8, 30)):
        f.rect(mid - 72, top_, 144, h_, f.c("bg"), rx=4)
    f.caps(mid, py_y - 12, "Rust | Python", "rose", anchor="middle", size=9)
    f.path([(bxl + 4, a1), (bxr - 4, a1)], color="rose", width=1.8)
    f.text(mid, a1 - 22, "operands, ports", size=11, weight=650, on="bg", anchor="middle")
    f.text(mid, a1 - 8, "as NumPy views", size=10.5, color="text2", on="bg", anchor="middle")
    f.path([(bxr - 4, a2), (bxl + 4, a2)], color="rose", width=1.8)
    f.text(mid, a2 - 22, "results, timing", size=11, weight=650, on="bg", anchor="middle")
    f.text(mid, a2 - 8, "ctx.latency, ctx.busy", size=10.5, color="text2", on="bg", anchor="middle",
           mono=True)
    f.text(mid, a2 + 20, "zero-copy,", size=10, color="text3", on="bg", anchor="middle")
    f.text(mid, a2 + 33, "in-process", size=10, color="text3", on="bg", anchor="middle")

    # ---------------------------------------------------------------- where the Python side runs
    wy = ey + eh + 34
    f.caps(28, wy, "Where the Python side runs", "text3")
    ph = 178
    py0 = wy + 14

    def panel(x: float, w: float, kind: str, title: str, sub: str) -> str:
        f.card(x, py0, w, ph, kind, title, sub, tinted=False)
        return f.c("card")

    # In-process.
    lw = 560
    panel(28, lw, "engine", "From Python: one process", "import simpipe; opt in per run with python_components=True")
    fx, fy, fw, fh = 44, py0 + 60, lw - 32, 76
    f.rect(fx, fy, fw, fh, f.c("bg"), f.c("border"), rx=9, dash="4 4")
    f.caps(fx + 12, fy + 17, "Your Python process", "text3", on="bg", size=8.5)
    bw = (fw - 24 - 2 * 34) / 3
    xs = [fx + 12 + i * (bw + 34) for i in range(3)]
    f.chip(xs[0], fy + 30, bw, "Script or notebook", kind="neutral", h=32, size=11)
    f.chip(xs[1], fy + 30, bw, "Engine (simpipe._core)", kind="engine", h=32, size=11)
    f.chip(xs[2], fy + 30, bw, "Your component", kind="py", h=32, size=11)
    for i in range(2):
        f.path([(xs[i] + bw + 4, fy + 46), (xs[i + 1] - 4, fy + 46)], color="line", width=1.5,
               start_head=(i == 1))
    f.text(44, py0 + ph - 14, "No Python mode needed: NumPy comes from simpipe[components] in your own environment",
           size=10.5, color="text3", on="card", maxw=lw - 32)

    # Delegated.
    rx1, rw1 = 28 + lw + 24, W - 28 - (28 + lw + 24)
    panel(rx1, rw1, "py", "From the CLI and the desktop app", "No Python inside: the run is handed to a delegate process")
    hx = rx1 + 16
    f.chip(hx, fy + 22, 132, "simpipe CLI or app", kind="engine", h=48, size=11)
    dx = hx + 132 + 70
    dw = rx1 + rw1 - 16 - dx
    f.rect(dx, fy - 6, dw, fh + 12, f.c("bg"), f.stroke("py"), rx=9, dash="4 4")
    f.text(dx + 12, fy + 11, "python -m simpipe delegate", size=10.5, on="bg", mono=True, color="rose")
    f.text(dx + 12, fy + 25, "private environment of Python mode", size=9.5, on="bg", color="text3")
    iw = (dw - 24 - 10) / 2
    f.chip(dx + 12, fy + 36, iw, "Engine", kind="engine", h=28, size=11)
    f.chip(dx + 12 + iw + 10, fy + 36, iw, "Your component", kind="py", h=28, size=11)
    # The request and the streamed events.
    f.path([(hx + 136, fy + 36), (dx - 4, fy + 36)], color="line", width=1.5)
    f.path([(dx - 4, fy + 56), (hx + 136, fy + 56)], color="line", width=1.5)
    f.text((hx + 132 + dx) / 2, fy + 30, "request", size=9.5, color="text3", on="card", anchor="middle")
    f.text((hx + 132 + dx) / 2, fy + 69, "events", size=9.5, color="text3", on="card", anchor="middle")
    f.text(rx1 + 16, py0 + ph - 14, "JSON lines: progress, output and statistics stream back; trusted files only",
           size=10.5, color="text3", on="card", maxw=rw1 - 32)

    f.legend(f.h - 22, (("Rust engine", "engine"), ("Caches and local memory", "mem"), ("DRAM", "dram"),
                        ("Built-in Rust unit", "rust"), ("Python component", "py")))
    return f


# ====================================================================== figure 2
def mode(theme: str) -> Fig:
    f = Fig(
        theme, 622, "Python mode: off and on",
        "Python mode serves the simpipe command and the desktop app. Off, the default: no Python is "
        "installed, built-in Rust units run at full speed, architectures with Python components are refused "
        "with a message that says how to turn Python mode on, and nothing costs anything. Turning it on, from "
        "the Settings toggle, simpipe python enable or the installers' --with-python flag: consent, then a "
        "private virtual environment with the simpipe package of the same version, NumPy and optionally "
        "PyTorch, then a check. On: architectures that pass the trust gate (shipped with simpipe, installed, "
        "or allowed for one run with --allow-python or the app's confirmation) run their Python components, "
        "and simulation is slower. Turning it off disables components at once, and the environment is "
        "removed in one step. Python is installed only on demand.",
    )
    f.header("Python mode: off and on",
             "For the simpipe command and the desktop app. From Python, you opt in per run with "
             "python_components=True instead.")
    # The guarantee.
    gy = 98
    gfill = f.fill("mem", 0.16)
    f.rect(28, gy, W - 56, 40, gfill, f.stroke("mem"), rx=10)
    f.add(f'<circle cx="50" cy="{gy + 20}" r="9" fill="{f.c("teal")}"/>')
    f.add(f'<path d="M45.5 {gy + 20} l3 3 l6 -6.5" fill="none" stroke="{f.c("bg")}" stroke-width="2" '
          f'stroke-linecap="round" stroke-linejoin="round"/>')
    w = f.text(68, gy + 25, "Installed only on demand.", size=13, weight=700, on=gfill)
    f.text(68 + w + 8, gy + 25, "Default installs carry no Python, NumPy or PyTorch, and nothing changes "
           "until you turn Python mode on.", size=12.5, color="text2", on=gfill, maxw=W - 140 - w)

    top, ph = 164, 326
    lw = 318
    # OFF.
    f.card(28, top, lw, ph, "neutral", "", tinted=False)
    f.badge(44, top + 16, "OFF", "off", solid=True)
    f.text(94, top + 30, "The default", size=15, weight=700, on="card")
    items_off = [
        ("No Python installed", "nothing extra on disk or in memory"),
        ("Built-in Rust units", "mac_array, dot, tile_mma, sg_dot at full speed"),
        ("Python components refused", "with a clear message:"),
    ]
    yy = top + 66
    for a, b in items_off:
        f.add(f'<circle cx="49" cy="{yy - 4}" r="3" fill="{f.c("line")}"/>')
        f.text(60, yy, a, size=12.5, weight=650, on="card")
        f.text(60, yy + 17, b, size=11.5, color="text2", on="card", maxw=lw - 48)
        yy += 46
    f.rect(44, yy - 18, lw - 32, 46, CODE_BG, CODE_LINE, rx=8)
    f.code(56, yy + 1, [(("Python mode is off; turn it on", CODE_TEXT),),
                        (("with `simpipe python enable`", CODE_TEXT),)], size=10.5, lead=16)
    zy = top + ph - 46
    zfill = f.fill("dram", 0.16)
    f.rect(44, zy, lw - 32, 32, zfill, f.stroke("dram"), rx=8)
    f.text(44 + (lw - 32) / 2, zy + 20.5, "Zero overhead: Rust-only runs are unchanged", size=11.5,
           weight=650, on=zfill, anchor="middle", maxw=lw - 44)

    # Turning on: a stepper.
    sx, sw = 28 + lw + 46, W - 2 * (28 + lw + 46)
    f.caps(sx + sw / 2, top + 4, "Turning it on", "text3", anchor="middle")
    steps = [
        ("Ask", "Settings toggle  ·  simpipe python enable", "or the installers' --with-python"),
        ("Consent", "shows the Python found, the folder and the size", "--yes in scripts; the flag is consent"),
        ("Install", "a private venv: simpipe[components] of your", "version with NumPy; PyTorch with --torch"),
        ("Verify", "imports checked, versions shown", "a failure leaves nothing behind"),
    ]
    sh, sg = 64, 14
    s0 = top + 20
    for i, (a, b, c) in enumerate(steps):
        y = s0 + i * (sh + sg)
        kind = "py"
        f.rect(sx, y, sw, sh, f.c("card"), f.c("border"), rx=10, shadow=True)
        f.num(sx + 24, y + sh / 2, str(i + 1), kind)
        f.text(sx + 46, y + 22, a, size=13, weight=700, on="card")
        f.text(sx + 46, y + 39, b, size=11, color="text2", on="card", maxw=sw - 58)
        f.text(sx + 46, y + 54, c, size=11, color="text3", on="card", maxw=sw - 58)
        if i:
            f.path([(sx + 24, y - sg + 1), (sx + 24, y - 1)], color="rose", width=1.6, head=False)
    # Badges for the extras next to "Install".
    # Arrows OFF -> stepper -> ON.
    f.path([(28 + lw + 4, s0 + sh / 2), (sx - 4, s0 + sh / 2)], color="rose", width=1.8)
    last = s0 + 3 * (sh + sg) + sh / 2
    f.path([(sx + sw + 4, last), (W - 28 - lw - 4, last)], color="rose", width=1.8)

    # ON.
    ox = W - 28 - lw
    f.card(ox, top, lw, ph, "py", "", tinted=True)
    ofill = f.fill("py")
    f.badge(ox + 16, top + 16, "ON", "py", solid=True)
    f.text(ox + 66, top + 30, "Python components run", size=15, weight=700, on=ofill)
    f.text(ox + 16, top + 62, "Trusted architectures only, one of:", size=12, weight=650, on=ofill)
    gates = [("1", "shipped with simpipe", "mac-soc-py, tile-mma-gpu-py, hw.examples"),
             ("2", "installed by you", "simpipe arch install, which asks once"),
             ("3", "allowed for this run", "--allow-python, or the app's confirmation")]
    yy = top + 80
    for n, a, b in gates:
        f.rect(ox + 16, yy, lw - 32, 46, f.c("card"), f.stroke("py"), rx=8)
        # A small shield: the gate.
        sx_, sy_ = ox + 34, yy + 23
        f.add(f'<path d="M{fmt(sx_)} {fmt(sy_ - 9)} l7 3 v5 c0 5 -3 8 -7 10 c-4 -2 -7 -5 -7 -10 v-5 z" '
              f'fill="{f.fill("py", 0.3)}" stroke="{f.c("rose")}" stroke-width="1.3" stroke-linejoin="round"/>')
        f.text(ox + 52, yy + 19, a, size=12, weight=650, on="card")
        f.text(ox + 52, yy + 35, b, size=10.5, color="text2", on="card", maxw=lw - 80)
        yy += 54
    cfill = f.fill("rust", 0.2)
    f.rect(ox + 16, top + ph - 62, lw - 32, 48, cfill, f.stroke("rust"), rx=8)
    f.text(ox + 30, top + ph - 42, "The cost: slower simulation", size=12, weight=700, on=cfill)
    f.text(ox + 30, top + ph - 25, "about 1.04x to 3x, with how often a program calls", size=10.5,
           color="text2", on=cfill, maxw=lw - 56)

    # Turning off: back to OFF.
    by = top + ph + 30
    f.path([(ox + lw / 2, top + ph + 4), (ox + lw / 2, by + 26), (W / 2 + 270, by + 26)], color="line",
           width=1.6, head=False)
    f.path([(W / 2 - 270, by + 26), (28 + lw / 2, by + 26), (28 + lw / 2, top + ph + 6)], color="line",
           width=1.6)
    tw = 540
    f.rect(W / 2 - tw / 2, by, tw, 76, f.c("card"), f.c("border"), rx=10, shadow=True)
    f.caps(W / 2 - tw / 2 + 16, by + 22, "Turning it off", "text3", on="card")
    f.text(W / 2 - tw / 2 + 16, by + 43, "Untick in Settings, or simpipe python disable: components off at once.",
           size=11.5, color="text2", on="card", maxw=tw - 32)
    f.text(W / 2 - tw / 2 + 16, by + 61, "disable --remove (or the app's offer) deletes the environment cleanly.",
           size=11.5, color="text2", on="card", maxw=tw - 32)
    return f


# ====================================================================== figure 3
def call(theme: str) -> Fig:
    f = Fig(
        theme, 588, "Inside a Python component call",
        "A swimlane of one call. The program issues a cx instruction on a CPU, or an xop instruction on a GPU. "
        "The engine gathers the operands: the register values, the argument registers or the SG's registers, "
        "and the port arrays, read from guest memory or registers into buffers allocated once. The component's "
        "@hw.op method runs on NumPy arrays, or PyTorch tensors that share their memory, writes its outputs in "
        "place, and sets ctx.latency and ctx.busy. The engine checks the return value, the dtypes and the "
        "shapes, writes the outputs back, and its timing model schedules the completion: the result is ready "
        "after the latency, and the unit stays busy for the busy cycles. Stability checks report exceptions, "
        "wrong types or shapes, kept port arrays, slow calls, memory growth and non-deterministic results.",
    )
    f.header("Inside a Python component call",
             "One cx or xop instruction, from issue to completion. Python computes the values; the engine keeps "
             "the time.")
    lx, lw = 28, 136
    lanes = [("Program", "guest code", "neutral", 100, 90), ("Engine", "Rust", "engine", 202, 120),
             ("Component", "Python", "py", 334, 120)]
    x0 = lx + lw + 12
    for name, sub, kind, y, h in lanes:
        fill = f.fill(kind, 0.07) if kind != "neutral" else f.c("card")
        f.rect(lx, y, W - 56, h, fill, f.c("border") if kind == "neutral" else f.stroke(kind), rx=12)
        f.rect(lx, y, lw, h, f.fill(kind, 0.16) if kind != "neutral" else f.c("card2"), None, rx=12)
        f.rect(lx + lw - 12, y, 12, h, f.fill(kind, 0.16) if kind != "neutral" else f.c("card2"), None, rx=0)
        lab_bg = f.fill(kind, 0.16) if kind != "neutral" else f.c("card2")
        f.text(lx + 16, y + h / 2 - 2, name, size=14, weight=700, on=lab_bg)
        f.text(lx + 16, y + h / 2 + 15, sub, size=11, color="text2", on=lab_bg)
    # The boundary between engine and component.
    f.add(f'<line x1="{x0}" y1="328" x2="{W - 40}" y2="328" stroke="{f.stroke("py")}" stroke-width="1.5" '
          f'stroke-dasharray="2 4"/>')

    cols = 6
    cw = (W - 40 - x0 - 8) / cols
    bw = cw - 18

    def step(i: int, lane: int, n: str, title: str, lines: Sequence[Tuple[str, bool]], kind: str) -> Tuple[float, float, float]:
        _, _, lk, ly, lh = lanes[lane]
        x = x0 + 8 + i * cw
        h = lh - 20
        y = ly + 10
        f.rect(x, y, bw, h, f.c("card"), f.stroke(kind) if kind != "neutral" else f.c("border"), rx=9,
               shadow=True)
        f.num(x + 16, y + 17, n, kind if kind != "neutral" else "engine")
        f.text(x + 32, y + 21.5, title, size=12, weight=700, on="card", maxw=bw - 38)
        for j, (s, mono) in enumerate(lines):
            f.text(x + 10, y + 42 + j * 15, s, size=10.5 if not mono else 10, color="text2", on="card",
                   mono=mono, maxw=bw - 16)
        return x, y, h

    s1 = step(0, 0, "1", "Issue", (("cx.0.0 zero, a0, a1", True), ("xop.pymma D, A, B, C", True)), "neutral")
    s2 = step(1, 1, "2", "Gather operands", (("rs1, rs2, args, or", False), ("the SG's registers;", False),
                                              ("ports into buffers", False), ("allocated once", False)), "engine")
    s3 = step(2, 2, "3", "@hw.op runs", (("on NumPy views", False), ("(torch.from_numpy", False),
                                          ("for PyTorch)", False), ("c += a @ b, in place", True)), "py")
    s4 = step(3, 2, "4", "Report timing", (("ctx.latency = 4 + p", True), ("ctx.busy = p", True),
                                            ("return rd", True), ("(or None for 0)", False)), "py")
    s5 = step(4, 1, "5", "Check, write back", (("return type, dtype", False), ("and shape checked;", False),
                                                ("outputs to memory", False), ("or registers, rd", False)), "engine")
    s6 = step(5, 1, "6", "Schedule", (("result ready after", False), ("the latency; unit", False),
                                       ("busy for busy cycles;", False), ("cache traffic charged", False)), "engine")

    def right(s):
        return s[0] + bw

    def mid_y(s):
        return s[1] + s[2] / 2

    f.path([(right(s1) + 2, mid_y(s1)), (s2[0] - 9, mid_y(s1)), (s2[0] - 9, mid_y(s2)), (s2[0] - 3, mid_y(s2))],
           color="line", width=1.5)
    f.path([(right(s2) + 2, mid_y(s2)), (s3[0] - 9, mid_y(s2)), (s3[0] - 9, mid_y(s3)), (s3[0] - 3, mid_y(s3))],
           color="rose", width=1.8)
    f.path([(right(s3) + 2, mid_y(s3)), (s4[0] - 3, mid_y(s3))], color="rose", width=1.8)
    f.path([(right(s4) + 2, mid_y(s4)), (s5[0] - 9, mid_y(s4)), (s5[0] - 9, mid_y(s5)), (s5[0] - 3, mid_y(s5))],
           color="rose", width=1.8)
    f.path([(right(s5) + 2, mid_y(s5)), (s6[0] - 3, mid_y(s5))], color="line", width=1.5)
    # Completion back to the program.
    ex = s6[0] + bw / 2
    f.path([(ex, s6[1] - 2), (ex, 186)], color="blue", width=1.8)
    efill = f.fill("engine", 0.16)
    f.rect(s6[0] - 4, 120, bw + 8, 50, efill, f.stroke("engine"), rx=9)
    f.text(s6[0] + bw / 2, 141, "rd and outputs", size=11.5, weight=700, on=efill, anchor="middle")
    f.text(s6[0] + bw / 2, 157, "ready for consumers", size=10.5, color="text2", on=efill, anchor="middle")
    # What crosses the boundary.
    pl = f.fill("py", 0.07)
    f.caps(W - 52, 358, "Rust | Python boundary", "rose", on=pl, anchor="end", size=9)
    f.text(W - 52, 376, "in-process; ports are NumPy views, zero-copy", size=10.5, color="text2", on=pl,
           anchor="end")
    # Queued ops, in the free part of the component lane.
    qx = x0 + 12
    f.text(qx, 364, "Queued ops (queue=N, CPU)", size=11, weight=650, on=pl)
    f.text(qx, 381, "calls are stacked along a new first", size=10.5, color="text2", on=pl)
    f.text(qx, 396, "dimension and run as one batch at", size=10.5, color="text2", on=pl)
    f.text(qx, 411, "cx.fence, or when the queue is full", size=10.5, color="text2", on=pl)

    # Stability checks.
    sy = 476
    f.caps(28, sy, "Stability checks, each reported once per component and run", "text3")
    checks = [
        ("error", "Exception", "ComponentError with op, PC, traceback"),
        ("error", "Wrong type, dtype or shape", "ComponentError naming what it expected"),
        ("warn", "Port array kept after the call", "warning; the unit gets a fresh buffer"),
        ("warn", "Slow calls, memory growth", "performance warnings with the numbers"),
        ("warn", "Re-run differs (stateless units)", "determinism warning, first mismatch"),
    ]
    n = len(checks)
    gw = (W - 56 - (n - 1) * 10) / n
    for i, (sev, a, b) in enumerate(checks):
        x = 28 + i * (gw + 10)
        kind = "py" if sev == "error" else "rust"
        f.rect(x, sy + 12, gw, 76, f.c("card"), f.c("border"), rx=9)
        f.rect(x, sy + 22, 3, 56, f.accent(kind), rx=1.5)
        f.badge(x + 14, sy + 22, "error" if sev == "error" else "warning", kind, size=9.5)
        f.text(x + 14, sy + 58, a, size=11, weight=650, on="card", maxw=gw - 22)
        f.text(x + 14, sy + 74, b, size=10, color="text2", on="card", maxw=gw - 22)
    return f


# ====================================================================== figure 4
def builder(theme: str) -> Fig:
    f = Fig(
        theme, 432, "From Python to the simulator",
        "Describe an architecture with CpuArch or GpuArch objects, typed and frozen dataclasses. validate() "
        "reports every problem in one ArchError (run() validates for you). In Python, run() returns Stats, "
        "sweep() returns rows and figure() draws an SVG. Saved with save() or installed with install(), the "
        "architecture is available by name: simpipe run with -c NAME on the command line, the desktop app's "
        "machine picker, and simpipe arch figure NAME.",
    )
    f.header("From Python to the simulator",
             "Describe a machine once, check it, then run it from Python or share it by name with the command "
             "line and the app.")
    top = 112
    # 1. Describe.
    f.card(28, top, 300, 250, "engine", "Describe", "CpuArch  ·  GpuArch")
    fill = f.fill("engine")
    f.rect(44, top + 58, 268, 104, CODE_BG, CODE_LINE, rx=8)
    f.code(56, top + 78, [
        (("soc = ", CODE_TEXT), ("CpuArch", CODE_FN), (".from_preset(", CODE_TEXT)),
        (('    "inorder-dual"', CODE_STR), (",", CODE_TEXT)),
        (("    name=", CODE_TEXT), ('"mac-soc"', CODE_STR), (",", CODE_TEXT)),
        (("    custom_units=", CODE_TEXT), ("(...),", CODE_TEXT)),
        ((")", CODE_TEXT),),
    ], size=10.5, lead=18)
    for i, s in enumerate(("typed, frozen dataclasses", "cores, caches, DRAM, NoC, CUs", "custom units: Rust or Python")):
        f.add(f'<circle cx="49" cy="{top + 182 + i * 20}" r="2.5" fill="{f.c("blue")}"/>')
        f.text(58, top + 186 + i * 20, s, size=11.5, color="text2", on=fill, maxw=260)

    # 2. Validate.
    vx = 28 + 300 + 44
    f.card(vx, top + 70, 200, 110, "engine", "validate()", "")
    vfill = f.fill("engine")
    f.text(vx + 16, top + 116, "one ArchError lists", size=11.5, color="text2", on=vfill)
    f.text(vx + 16, top + 132, "every problem, by field", size=11.5, color="text2", on=vfill)
    f.text(vx + 16, top + 158, "run() validates for you", size=11, color="text3", on=vfill)
    f.path([(28 + 300 + 4, top + 125), (vx - 4, top + 125)], color="line", width=1.8)

    # Branches.
    bx = vx + 200 + 50
    bw = W - 28 - bx
    rows = [
        ("In Python", "engine", top - 4, [(".run()", "Stats", True), (".sweep()", "rows of results", True),
                                           (".figure()", "an SVG, inline in Jupyter", True)]),
        ("Shared by name", "mem", top + 138, [(".install()", "or .save() to a TOML file", True),
                                                ("-c NAME", "simpipe run, simpipe gpu", True),
                                                ("Machine picker", "the desktop app", False)]),
    ]
    jx = vx + 200 + 4
    for label, kind, y, items in rows:
        h = 112
        f.rect(bx, y, bw, h, f.c("card"), f.c("border"), rx=12, dash="4 4")
        f.caps(bx + 16, y + 22, label, kind, on="card")
        n = len(items)
        iw = (bw - 32 - (n - 1) * 26) / n
        for i, (a, b, mono) in enumerate(items):
            x = bx + 16 + i * (iw + 26)
            k = kind
            fill_k = f.fill(k)
            f.rect(x, y + 36, iw, 60, fill_k, f.stroke(k), rx=9, shadow=True)
            f.text(x + 12, y + 61, a, size=12 if not mono else 11.5, mono=mono, on=fill_k, maxw=iw - 20,
                   weight=650 if not mono else 600)
            f.text(x + 12, y + 80, b, size=11, color="text2", on=fill_k, maxw=iw - 20)
            if i and kind == "mem":
                f.path([(x - 24, y + 66), (x - 4, y + 66)], color="line", width=1.5)
        f.path([(jx, top + 125), (jx + 22, top + 125), (jx + 22, y + 66), (bx - 4, y + 66)], color="line",
               width=1.8)
    # The figure, from the name too.
    fy = top + 268
    ffill = f.fill("ic", 0.14)
    f.rect(bx, fy, bw, 34, ffill, f.stroke("ic"), rx=9)
    f.text(bx + 16, fy + 22, "simpipe arch figure NAME", size=11.5, mono=True, on=ffill, weight=600)
    f.text(bx + 16 + text_width("simpipe arch figure NAME", 11.5, True) + 14, fy + 22,
           "draws the installed design, the same SVG as .figure()", size=11, color="text2", on=ffill,
           maxw=bw - 260)
    f.path([(bx + bw / 2, top + 138 + 112 + 2), (bx + bw / 2, fy - 3)], color="line", width=1.5)
    return f


FIGURES = {"py-overview": overview, "py-mode": mode, "py-call": call, "py-builder": builder}


def render() -> Dict[str, str]:
    out: Dict[str, str] = {}
    problems: List[str] = []
    for name, fn in FIGURES.items():
        for theme in ("light", "dark"):
            fig = fn(theme)
            problems += [f"{name}-{theme}: {p}" for p in fig.problems]
            out[f"{name}-{theme}.svg"] = fig.svg()
    if problems:
        print("\n".join(problems), file=sys.stderr)
        raise SystemExit(1)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="fail if a committed figure differs")
    args = ap.parse_args()
    files = render()
    stale = []
    for fn, svg in files.items():
        p = OUT / fn
        if args.check:
            if not p.exists() or p.read_text(encoding="utf-8") != svg:
                stale.append(fn)
        else:
            OUT.mkdir(parents=True, exist_ok=True)
            p.write_text(svg, encoding="utf-8")
            print(f"wrote docs/assets/figures/{fn} ({len(svg.encode()) / 1024:.1f} KiB)")
    if stale:
        print("stale: " + ", ".join(stale) + "; run python3 docs/tools/python_figures.py", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

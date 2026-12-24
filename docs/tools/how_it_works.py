#!/usr/bin/env python3
"""Generate the "How it works" architecture figure (light and dark SVG).

Usage:
    python3 docs/tools/how_it_works.py

Writes docs/assets/figures/how-it-works-light.svg and -dark.svg. The README
shows them through a <picture> element so GitHub picks the variant that
matches the reader's theme. Standard library only.
"""
from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parents[1] / "assets" / "figures"
W, H = 1200, 664
FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"

THEMES = {
    "dark": dict(
        bg="#0d1117", card="#161b22", card2="#1c2330", border="#30363d", text="#e6edf3", text2="#aeb8c4",
        text3="#7d8896", line="#5b6675", group="#11161d",
        blue="#6aa6ff", teal="#3dd6c6", violet="#a78bfa", amber="#f7c04a", rose="#ff7eb6", green="#4ade9a",
    ),
    "light": dict(
        bg="#ffffff", card="#f6f8fa", card2="#eef2f6", border="#d0d7de", text="#1f2328", text2="#4b5563",
        text3="#6b7280", line="#8b949e", group="#fafbfc",
        blue="#2563eb", teal="#0f9488", violet="#7c3aed", amber="#b7791f", rose="#db2777", green="#15803d",
    ),
}


class Fig:
    def __init__(self, t):
        self.t = t
        self.parts = []

    def add(self, s):
        self.parts.append(s)

    def text(self, x, y, s, size=13, color=None, weight=400, anchor="start", mono=False, spacing=0):
        fam = MONO if mono else FONT
        ls = f' letter-spacing="{spacing}"' if spacing else ""
        self.add(
            f'<text x="{x}" y="{y}" font-family="{fam}" font-size="{size}" font-weight="{weight}" '
            f'fill="{color or self.t["text"]}" text-anchor="{anchor}"{ls}>{escape(s)}</text>'
        )

    def box(self, x, y, w, h, title, subs=(), accent="blue", fill=None, title_size=15):
        t = self.t
        self.add(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill or t["card"]}" '
            f'stroke="{t["border"]}" stroke-width="1"/>'
        )
        self.add(f'<rect x="{x}" y="{y + 10}" width="3" height="{h - 20}" rx="1.5" fill="{t[accent]}"/>')
        n = len(subs)
        block = title_size + 6 + n * 17
        ty = y + (h - block) / 2 + title_size
        self.text(x + 16, ty, title, size=title_size, weight=650)
        for i, s in enumerate(subs):
            self.text(x + 16, ty + 21 + i * 17, s, size=12, color=t["text2"])

    def group(self, x, y, w, h, label, accent):
        t = self.t
        self.add(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{t["group"]}" '
            f'stroke="{t["border"]}" stroke-width="1" stroke-dasharray="4 4"/>'
        )
        self.text(x + 14, y + 20, label.upper(), size=10.5, color=t[accent], weight=700, spacing=1.2)

    def arrow(self, pts, color=None, head=True, width=1.6):
        c = color or self.t["line"]
        d = "M " + " L ".join(f"{px} {py}" for px, py in pts)
        self.add(f'<path d="{d}" fill="none" stroke="{c}" stroke-width="{width}" stroke-linejoin="round"/>')
        if head:
            (x1, y1), (x2, y2) = pts[-2], pts[-1]
            if x1 == x2:  # vertical
                s = 1 if y2 > y1 else -1
                tri = [(x2 - 5, y2 - 8 * s), (x2 + 5, y2 - 8 * s), (x2, y2)]
            else:  # horizontal
                s = 1 if x2 > x1 else -1
                tri = [(x2 - 8 * s, y2 - 5), (x2 - 8 * s, y2 + 5), (x2, y2)]
            self.add(f'<path d="M {tri[0][0]} {tri[0][1]} L {tri[1][0]} {tri[1][1]} L {tri[2][0]} {tri[2][1]} Z" fill="{c}"/>')

    def fan_in(self, xs, y_from, y_join, x_to, y_to):
        """Short drops from several boxes into one bus, then one arrow down."""
        for x in xs:
            self.arrow([(x, y_from), (x, y_join)], head=False)
        self.arrow([(min(xs + [x_to]), y_join), (max(xs + [x_to]), y_join)], head=False)
        self.arrow([(x_to, y_join), (x_to, y_to)])

    def svg(self):
        t = self.t
        body = "\n".join(self.parts)
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
            f'role="img" aria-labelledby="title desc">\n'
            f"<title id=\"title\">How simpipe works</title>\n"
            f"<desc id=\"desc\">Programs enter functional frontends that execute them exactly and stream "
            f"correct-path micro-ops to cycle-level timing models (in-order multithreaded or out-of-order cores "
            f"with branch prediction) backed by a cache hierarchy and DRAM. A separate SIMT GPU path runs SIMT "
            f"assembly or OpenCL kernels on streaming multiprocessors. Both produce deterministic statistics, "
            f"pipeline views and results for the CLI, Python and GUI.</desc>\n"
            f'<rect width="{W}" height="{H}" rx="16" fill="{t["bg"]}"/>\n{body}\n</svg>\n'
        )


def build(theme):
    t = THEMES[theme]
    f = Fig(t)
    L, R = 32, 790          # CPU column
    GL, GR = 822, 1168      # GPU column

    # Column headers.
    f.text(L, 34, "CPU SIMULATION", size=11, color=t["blue"], weight=700, spacing=1.4)
    f.text(GL, 34, "GPU SIMULATION", size=11, color=t["green"], weight=700, spacing=1.4)
    f.add(f'<line x1="{L}" y1="44" x2="{R}" y2="44" stroke="{t["border"]}"/>')
    f.add(f'<line x1="{GL}" y1="44" x2="{GR}" y2="44" stroke="{t["border"]}"/>')

    # Inputs.
    y, h = 58, 58
    cw = (R - L - 3 * 12) / 4
    cpu_inputs = [
        ("RISC-V ELF", "RV64GC + Zba/Zbb/Zicond"),
        ("x86-64 ELF", "static binaries and objects"),
        ("Assembly", "built-in RISC-V assembler"),
        ("gem5 trace", "original simpipe format"),
    ]
    xs = []
    for i, (a, b) in enumerate(cpu_inputs):
        x = L + i * (cw + 12)
        f.box(x, y, cw, h, a, [b], accent="blue", title_size=14)
        xs.append(x + cw / 2)
    gw = (GR - GL - 12) / 2
    gpu_inputs = [("SIMT assembly", ".simt kernels"), ("OpenCL C", "via SPIR-V")]
    gxs = []
    for i, (a, b) in enumerate(gpu_inputs):
        x = GL + i * (gw + 12)
        f.box(x, y, gw, h, a, [b], accent="green", title_size=14)
        gxs.append(x + gw / 2)

    # Frontends.
    fy, fh = 152, 70
    f.fan_in(xs, y + h, 134, (L + R) / 2, fy)
    f.fan_in(gxs, y + h, 134, (GL + GR) / 2, fy)
    f.box(L, fy, R - L, fh, "Functional frontends",
          ["exact execution  ·  Linux system-call emulation  ·  ELF loader  ·  decode caches"], accent="teal")
    f.box(GL, fy, GR - GL, fh, "Assembler and reconvergence",
          ["reconvergence points from the CFG  ·  occupancy"], accent="green")

    # Micro-op stream label.
    my = fy + fh
    ty = 290
    f.arrow([((L + R) / 2, my), ((L + R) / 2, ty - 12)], color=t["teal"], width=2, head=False)
    f.text((L + R) / 2 + 14, my + 26, "correct-path micro-ops", size=12.5, color=t["text"], weight=600)
    f.text((L + R) / 2 + 14, my + 44, "class · registers · address · branch outcome", size=11.5,
           color=t["text3"], mono=True)
    f.arrow([((GL + GR) / 2, my), ((GL + GR) / 2, ty)])
    f.text((GL + GR) / 2 + 14, my + 35, "warps and blocks", size=12, color=t["text3"])

    # Timing models.
    th = 92
    f.arrow([((L + R) / 2, ty - 12), (L + 136, ty - 12), (L + 136, ty)], color=t["teal"], width=2)
    f.arrow([((L + R) / 2, ty - 12), (L + 425, ty - 12), (L + 425, ty)], color=t["teal"], width=2)
    f.box(L, ty, 272, th, "In-order pipeline", ["fine-grained multithreading", "RR · EVENT · COARSE · ICOUNT"],
          accent="violet")
    f.box(L + 288, ty, 274, th, "Out-of-order core", ["ROB · issue queue · LSQ", "store sets · top-down accounting"],
          accent="violet")
    f.box(L + 590, ty, R - L - 590, th, "Branch prediction", ["TAGE · gshare · bimodal", "BTB · RAS · indirect"],
          accent="amber")
    # Prediction link (both directions).
    bx0, bx1, by = L + 562, L + 590, ty + th / 2
    f.arrow([(bx0 + 2, by), (bx1, by)], color=t["amber"])
    f.arrow([(bx1 - 2, by), (bx0, by)], color=t["amber"])
    f.box(GL, ty, GR - GL, th, "Streaming multiprocessors",
          ["warp schedulers · scoreboard · pipes", "SIMT  ·  ITS  ·  MIMD execution"], accent="green")

    # Memory hierarchy.
    gy, gh = 420, 112
    f.arrow([(L + 136, ty + th), (L + 136, gy)])
    f.arrow([(L + 425, ty + th), (L + 425, gy)])
    f.group(L, gy, R - L, gh, "Memory hierarchy", "rose")
    iy, ih = gy + 34, 62
    chain = [
        ("L1I / L1D", "MSHRs · prefetchers", 172),
        ("L2", "private per core", 150),
        ("L3", "shared by all cores", 162),
        ("DRAM", "banks · rows · bus", 0),
    ]
    x = L + 14
    gap = 28
    total_fixed = sum(c[2] for c in chain[:-1]) + gap * 3
    last_w = (R - 14) - (L + 14) - total_fixed
    for i, (a, b, w) in enumerate(chain):
        w = w or last_w
        f.box(x, iy, w, ih, a, [b], accent="rose", fill=t["card2"], title_size=14)
        if i < len(chain) - 1:
            f.arrow([(x + w + 3, iy + ih / 2), (x + w + gap - 3, iy + ih / 2)], color=t["rose"])
        x += w + gap
    f.arrow([((GL + GR) / 2, ty + th), ((GL + GR) / 2, gy)])
    f.group(GL, gy, GR - GL, gh, "GPU memory", "green")
    f.box(GL + 14, iy, GR - GL - 28, ih, "Sectored L1 · shared memory", ["coalescing · bank conflicts · L2 · DRAM"],
          accent="green", fill=t["card2"], title_size=14)

    # Outputs.
    oy, oh = 568, 70
    f.arrow([((L + R) / 2, gy + gh), ((L + R) / 2, oy)])
    f.arrow([((GL + GR) / 2, gy + gh), ((GL + GR) / 2, oy)])
    outs = [
        ("Statistics", "IPC · top-down · caches · DRAM"),
        ("Pipeline view", "Kanata log · live diagram"),
        ("Interfaces", "CLI · Python API · native GUI"),
        ("Deterministic", "bit-identical at any thread count"),
    ]
    ow = (GR - L - 3 * 12) / 4
    for i, (a, b) in enumerate(outs):
        f.box(L + i * (ow + 12), oy, ow, oh, a, [b], accent="blue", title_size=14)
    return f.svg()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for theme in THEMES:
        p = OUT / f"how-it-works-{theme}.svg"
        p.write_text(build(theme))
        print(f"wrote {p.relative_to(OUT.parents[2])}")


if __name__ == "__main__":
    main()

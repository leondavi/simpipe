"""Architecture figures (SVG) and the notebook summary card."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, List, Tuple, Union

from .._text import write_text

if TYPE_CHECKING:  # pragma: no cover
    from ._base import Arch

__all__ = ["Figure"]

_THEMES = ("light", "dark")
_DETAILS = ("auto", "chip", "core")


class Figure:
    """An architecture figure: an SVG document drawn by the engine from a
    configuration's connectivity and compute.

    It displays inline in Jupyter; :meth:`save` writes it, ``str(fig)`` and
    :attr:`svg` give the SVG text.

    >>> fig = CpuArch(cores=4).figure(theme="dark")   # doctest: +SKIP
    >>> fig.save("quad.svg")                          # doctest: +SKIP
    """

    __slots__ = ("svg",)

    def __init__(self, svg: str):
        self.svg = svg

    @classmethod
    def of(cls, arch: "Arch", theme: str = "light", detail: str = "auto", width: int = 1200) -> "Figure":
        """The figure of ``arch`` (a :class:`CpuArch` or :class:`GpuArch`)."""
        from .. import _core
        from ._fields import ArchError

        if theme not in _THEMES:
            raise ArchError(f"theme must be 'light' or 'dark' (got {theme!r})")
        if detail not in _DETAILS:
            raise ArchError(f"detail must be 'auto', 'chip' or 'core' (got {detail!r})")
        if not isinstance(width, int) or isinstance(width, bool) or not 200 <= width <= 10000:
            raise ArchError(f"width must be an integer from 200 to 10000 (got {width!r})")
        draw = _core.arch_figure
        svg = draw(json.dumps(arch.to_dict(partial=False)), arch._KIND, theme, detail, width)
        return cls(str(svg))

    def save(self, path: Union[str, Path]) -> Path:
        """Write the SVG to ``path`` (``.svg``, or no extension); returns the path.

        Raster formats are not written: the figure is vector only. To get a
        PNG, convert the SVG with a tool such as ``rsvg-convert`` or Inkscape,
        or open it in a browser.
        """
        p = Path(path)
        ext = p.suffix.lower()
        if ext not in ("", ".svg"):
            hint = (
                " A PNG can be made from the SVG with a converter such as rsvg-convert or Inkscape."
                if ext in (".png", ".jpg", ".jpeg", ".pdf", ".webp")
                else ""
            )
            raise ValueError(f"Figure.save writes SVG only; use a .svg file name (got {str(path)!r}).{hint}")
        write_text(p, self.svg)
        return p

    def _repr_svg_(self) -> str:
        return self.svg

    def __str__(self) -> str:
        return self.svg

    def __repr__(self) -> str:
        return f"Figure({len(self.svg)} bytes of SVG)"


# ------------------------------------------------------------------ summary card
def _size(kib: int) -> str:
    return f"{kib // 1024} MiB" if kib >= 1024 and kib % 1024 == 0 else f"{kib} KiB"


def _rows(arch: Any) -> List[Tuple[str, str]]:
    from .cpu import CpuArch, OooCore

    rows: List[Tuple[str, str]] = []
    if isinstance(arch, CpuArch):
        c = arch.core
        if isinstance(c, OooCore):
            core = f"out-of-order, {c.fetch_width}-wide fetch, {c.issue_width}-wide issue, ROB {c.rob_size}"
        else:
            core = f"in-order, {c.issue_width}-wide issue, {c.execute_stages} execute stages"
        threads = c.threads
        rows.append(("Cores", f"{arch.cores} x {core}" + (f", {threads} threads" if threads > 1 else "")))
        rows.append(("Clock", f"{arch.freq_ghz:g} GHz"))
        rows.append(("Branch predictor", arch.bpred.kind))
        m = arch.mem
        caches = [f"L1I {_size(m.l1i.size_kb)}", f"L1D {_size(m.l1d.size_kb)}"]
        if m.l2 is not None:
            caches.append(f"L2 {_size(m.l2.size_kb)}")
        if m.l3 is not None:
            caches.append(f"L3 {_size(m.l3.size_kb)}")
        rows.append(("Caches", " / ".join(caches) + (" (perfect)" if m.perfect else "")))
        d = m.dram
        rows.append(("DRAM", f"{d.preset if d.preset != 'custom' else 'custom'}, {d.channels} channel{'s' if d.channels > 1 else ''}"))
        if m.noc.topology != "none":
            rows.append(("Interconnect", m.noc.topology))
        units = [f"{u.name} (slot {u.slot}, {u.impl_name})" for u in arch.custom_units]
        if units:
            rows.append(("Custom units", ", ".join(units)))
        if arch.gpu is not None:
            rows.append(("GPU", f"{arch.gpu.name}: {arch.gpu.cus} CUs"))
    else:
        rows.append(("Compute units", f"{arch.cus} CUs, {arch.schedulers_per_cu} schedulers each, SG size {arch.sg_size}"))
        rows.append(("Clock", f"{arch.clock_ghz:g} GHz"))
        rows.append(("ALU", f"{arch.alu.units} x {arch.alu.lanes} lanes per CU"))
        if arch.matrix.units:
            rows.append(("Matrix units", f"{arch.matrix.units} per CU, {arch.matrix.macs_per_cycle} MACs/cycle"))
        rows.append(("Local memory", f"{arch.local_mem_per_cu // 1024} KiB per CU"))
        rows.append(("Caches", f"L1 {_size(arch.l1.size_kb)} per CU / L2 {_size(arch.l2.size_kb)}"
                     + (f" in {arch.l2_slices} slices" if arch.l2_slices > 1 else "")))
        rows.append(("DRAM", f"{arch.dram.preset}, {arch.dram.channels} channels"))
        units = [f"{u.name} ({u.impl_name})" for u in arch.custom_units]
        if units:
            rows.append(("Custom units", ", ".join(units)))
    return rows


def summary_card(arch: Any) -> str:
    """A compact HTML summary of ``arch`` for notebooks."""
    title = html.escape(arch.name)
    sub = html.escape(arch.description or f"{arch._KIND.upper()} architecture, based on {arch.preset}")
    body = "".join(
        f'<tr><td style="padding:2px 12px 2px 0;color:#64748b;white-space:nowrap">{html.escape(k)}</td>'
        f'<td style="padding:2px 0">{html.escape(v)}</td></tr>'
        for k, v in _rows(arch)
    )
    py = arch.python_components()
    badge = (
        '<span style="margin-left:8px;padding:1px 6px;border-radius:4px;border:1px solid #b45309;color:#b45309;'
        'font-size:11px;font-weight:500">Python components</span>'
        if py else ""
    )
    return (
        '<div style="font-family:system-ui,-apple-system,Segoe UI,sans-serif;font-size:13px;'
        'border:1px solid #dfe4eb;border-left:3px solid #0f766e;border-radius:8px;padding:10px 14px;max-width:640px">'
        f'<div style="font-weight:600;font-size:14px;color:#0f766e">{title}{badge}</div>'
        f'<div style="color:#64748b;margin-bottom:6px">{sub}</div>'
        f'<table style="border-collapse:collapse">{body}</table></div>'
    )

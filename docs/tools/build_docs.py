#!/usr/bin/env python3
"""Build the simpipe guides (docs/guide/*.html) from Markdown sources.

    python3 docs/tools/build_docs.py                 # build pages + search index
    python3 docs/tools/build_docs.py --refresh-config  # also re-dump preset JSON
                                                     # with ./target/release/simpipe

Sources live in docs/guide/src/*.md. Each page is rendered into the shared
layout (header, sidebar, breadcrumbs, table of contents, previous/next links,
"Edit this page" link). The search index is written to
docs/guide/search-index.json. Standard library only: no Markdown package,
no network, no external assets.

Markdown dialect (small on purpose):
  ---  front matter: title, description, lede, badge (YAML scalars,
       plain, 'single-quoted' or "double-quoted")  ---
  ## Heading {#optional-id}      h2 / h3 / h4, ids are generated otherwise
  ```lang title="file.ext"       fenced code with copy button and highlighting
  :::tip Title ... :::           callouts: tip, note, warning, new
  | a | b |                      pipe tables (first row is the header)
  - item / 1. item               lists (nested by two-space indentation)
  {.steps}                       class for the next block (lists, tables)
  {{config-tables}}              generated content (see GENERATED below)
  <raw html ...>                 a block starting with "<" is copied verbatim
                                 up to the next blank line
  <!-- tab: Label -->            with "tabs: true" in the front matter, starts a
                                 sub-tab: the sections up to the next marker form
                                 one panel (see TABS below); ignored otherwise
Inline: `code`, **bold**, *italic*, [text](url), and inline HTML tags.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
GUIDE = DOCS / "guide"
SRC = GUIDE / "src"
DATA = DOCS / "tools" / "data"
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config_reference import config_tables, gpu_tables, preset_table  # noqa: E402

REPO = "https://github.com/leondavi/simpipe"
EDIT = REPO + "/edit/master/docs/guide/src/"
SITE = "https://leondavi.github.io/simpipe/"

# (section, [(slug, nav title)]) -- order defines sidebar and previous/next.
NAV = [
    ("Getting started", [("index", "Introduction"), ("quick-start", "Quick start")]),
    ("Using simpipe", [
        ("gui", "GUI tour"),
        ("running-programs", "Running programs"),
        ("multicore", "Multithreaded programs"),
        ("cli", "CLI reference"),
        ("configuration", "Configuration reference"),
        ("python", "Python guide"),
    ]),
    ("Custom architectures", [
        ("custom-architectures", "Architectures in Python"),
        ("python-components", "Python hardware components"),
        ("python-mode", "Python mode"),
        ("architecture-figures", "Architecture figures"),
    ]),
    ("Analysis", [("results", "Understanding results"), ("energy", "Energy and power")]),
    ("GPU", [
        ("gpu-simt", "GPU programming with SIMT"),
        ("opencl", "OpenCL kernels"),
        ("heterogeneous", "CPU + GPU simulation"),
    ]),
    ("Teaching", [("teaching", "Teaching with simpipe")]),
    ("Reference", [
        ("accuracy", "Accuracy and validation"),
        ("faq", "FAQ and troubleshooting"),
        ("cite", "Citing and credits"),
    ]),
    ("Developing", [
        ("extending", "Extending simpipe"),
        ("architecture", "Architecture guide"),
        ("api", "API reference"),
        ("python-api", "Python API reference"),
    ]),
]

ICONS = {
    "github": '<symbol id="i-github" viewBox="0 0 16 16"><path fill="currentColor" d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></symbol>',
    "arrow": '<symbol id="i-arrow" viewBox="0 0 24 24"><path fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" d="M5 12h14M13 6l6 6-6 6"/></symbol>',
    "copy": '<symbol id="i-copy" viewBox="0 0 24 24"><g fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"><rect x="8.5" y="8.5" width="12" height="12" rx="2.2"/><path d="M15.5 8.5V5.7a2.2 2.2 0 00-2.2-2.2H5.7a2.2 2.2 0 00-2.2 2.2v7.6a2.2 2.2 0 002.2 2.2h2.8"/></g></symbol>',
    "check": '<symbol id="i-check" viewBox="0 0 24 24"><path fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" d="M5 12.5l4.5 4.5L19 7.5"/></symbol>',
    "sun": '<symbol id="i-sun" viewBox="0 0 24 24"><g fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><circle cx="12" cy="12" r="4.2"/><path d="M12 2.5v2.2M12 19.3v2.2M2.5 12h2.2M19.3 12h2.2M5.3 5.3l1.6 1.6M17.1 17.1l1.6 1.6M5.3 18.7l1.6-1.6M17.1 6.9l1.6-1.6"/></g></symbol>',
    "moon": '<symbol id="i-moon" viewBox="0 0 24 24"><path fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" d="M20 14.5A8.5 8.5 0 019.5 4a8.5 8.5 0 1010.5 10.5z"/></symbol>',
    "menu": '<symbol id="i-menu" viewBox="0 0 24 24"><path fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" d="M4 7h16M4 12h16M4 17h16"/></symbol>',
    "close": '<symbol id="i-close" viewBox="0 0 24 24"><path fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" d="M6 6l12 12M18 6L6 18"/></symbol>',
    "left": '<symbol id="i-left" viewBox="0 0 24 24"><path fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" d="M15 5l-7 7 7 7"/></symbol>',
    "right": '<symbol id="i-right" viewBox="0 0 24 24"><path fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" d="M9 5l7 7-7 7"/></symbol>',
    "search": '<symbol id="i-search" viewBox="0 0 24 24"><g fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><circle cx="11" cy="11" r="6.5"/><path d="M16 16l4.5 4.5"/></g></symbol>',
    "edit": '<symbol id="i-edit" viewBox="0 0 24 24"><g fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M4 20h4L19 9l-4-4L4 16z"/><path d="M13.5 6.5l4 4"/></g></symbol>',
    "tip": '<symbol id="i-tip" viewBox="0 0 24 24"><g fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M9 18h6M10 21h4"/><path d="M12 3a6 6 0 00-3.6 10.8c.7.6 1.1 1.4 1.1 2.2h5c0-.8.4-1.6 1.1-2.2A6 6 0 0012 3z"/></g></symbol>',
    "note": '<symbol id="i-note" viewBox="0 0 24 24"><g fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"><circle cx="12" cy="12" r="9"/><path d="M12 11v5.5M12 7.6v.01"/></g></symbol>',
    "warning": '<symbol id="i-warning" viewBox="0 0 24 24"><g fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M10.3 4.2L2.6 18a2 2 0 001.7 3h15.4a2 2 0 001.7-3L13.7 4.2a2 2 0 00-3.4 0z"/><path d="M12 9.5v4.5M12 17.5v.01"/></g></symbol>',
    "new": '<symbol id="i-new" viewBox="0 0 24 24"><g fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round"><path d="M12 3l2.3 5.3L20 9l-4.3 3.9L17 19l-5-3-5 3 1.3-6.1L4 9l5.7-.7z"/></g></symbol>',
    "link": '<symbol id="i-link" viewBox="0 0 24 24"><g fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><path d="M10 14a4.5 4.5 0 006.4 0l3-3a4.5 4.5 0 00-6.4-6.4l-1 1"/><path d="M14 10a4.5 4.5 0 00-6.4 0l-3 3a4.5 4.5 0 006.4 6.4l1-1"/></g></symbol>',
    "book": '<symbol id="i-book" viewBox="0 0 24 24"><g fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"><path d="M3 5.5C5.5 4 8.5 4 12 6c3.5-2 6.5-2 9-.5V19c-2.5-1.5-5.5-1.5-9 .5-3.5-2-6.5-2-9-.5z"/><path d="M12 6v13.5"/></g></symbol>',
    "cpu": '<symbol id="i-cpu" viewBox="0 0 24 24"><g fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><rect x="5.5" y="5.5" width="13" height="13" rx="2"/><rect x="9" y="9" width="6" height="6" rx="1"/><path d="M9 2.5v3M15 2.5v3M9 18.5v3M15 18.5v3M2.5 9h3M2.5 15h3M18.5 9h3M18.5 15h3"/></g></symbol>',
    "gpu": '<symbol id="i-gpu" viewBox="0 0 24 24"><g fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"><rect x="3" y="3" width="7.5" height="7.5" rx="1.5"/><rect x="13.5" y="3" width="7.5" height="7.5" rx="1.5"/><rect x="3" y="13.5" width="7.5" height="7.5" rx="1.5"/><rect x="13.5" y="13.5" width="7.5" height="7.5" rx="1.5"/></g></symbol>',
    "window": '<symbol id="i-window" viewBox="0 0 24 24"><g fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"><rect x="2.5" y="4" width="19" height="16" rx="2"/><path d="M2.5 8.5h19M9 8.5V20"/><path d="M12 12.5h6M12 16h4" stroke-linecap="round"/></g></symbol>',
    "code": '<symbol id="i-code" viewBox="0 0 24 24"><g fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M8.5 4.5C6 4.5 6 6 6 8s-.5 4-2.5 4C5.5 12 6 14 6 16s0 3.5 2.5 3.5M15.5 4.5C18 4.5 18 6 18 8s.5 4 2.5 4c-2 0-2.5 2-2.5 4s0 3.5-2.5 3.5"/></g></symbol>',
    "terminal": '<symbol id="i-terminal" viewBox="0 0 24 24"><g fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><rect x="2.5" y="4" width="19" height="16" rx="2"/><path d="M7 9.5l3 2.5-3 2.5M12.5 15h4.5"/></g></symbol>',
    "chart": '<symbol id="i-chart" viewBox="0 0 24 24"><g fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M3.5 3.5v17h17"/><path d="M8 16v-4M12 16V8M16 16v-6M20 16V6"/></g></symbol>',
    "sliders": '<symbol id="i-sliders" viewBox="0 0 24 24"><g fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M4 6h10M18 6h2M4 12h4M12 12h8M4 18h12"/><circle cx="16" cy="6" r="2"/><circle cx="10" cy="12" r="2"/><circle cx="18" cy="18" r="2"/></g></symbol>',
    "school": '<symbol id="i-school" viewBox="0 0 24 24"><g fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M2.5 9L12 4.5 21.5 9 12 13.5z"/><path d="M6.5 11v5c1.5 1.5 3.5 2.3 5.5 2.3s4-.8 5.5-2.3v-5M21.5 9v5"/></g></symbol>',
    "quote": '<symbol id="i-quote" viewBox="0 0 24 24"><g fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"><path d="M4 18h5l1-6V6H4v6h3zM14 18h5l1-6V6h-6v6h3z"/></g></symbol>',
}
# Fix an accidental typo guard: keep the GitHub path identical to the landing page.
ICONS["github"] = ICONS["github"].replace("-1.07-1.78", "-1.07-1.78")


def esc(s: str) -> str:
    return html.escape(s, quote=True)


def slugify(text: str) -> str:
    t = re.sub(r"<[^>]+>", "", text)
    t = html.unescape(t).lower()
    t = re.sub(r"[`'\"().,:;!?/\\*+]", "", t)
    t = re.sub(r"[^a-z0-9]+", "-", t).strip("-")
    return t or "section"


# ----------------------------------------------------------------- highlighting
def _hl(code: str, rules: list[tuple[str, str]]) -> str:
    """Tokenize ``code`` with (css class, regex) rules; unmatched text is escaped."""
    pat = re.compile("|".join(f"(?P<g{i}>{r})" for i, (_, r) in enumerate(rules)), re.M)
    out, pos = [], 0
    for m in pat.finditer(code):
        if m.start() > pos:
            out.append(esc(code[pos:m.start()]))
        cls = rules[int(m.lastgroup[1:])][0]
        tok = esc(m.group(0))
        out.append(f'<span class="{cls}">{tok}</span>' if cls else tok)
        pos = m.end()
    out.append(esc(code[pos:]))
    return "".join(out)


PY_KW = r"\b(?:import|from|as|def|class|return|for|in|if|elif|else|while|with|try|except|finally|raise|lambda|not|and|or|is|None|True|False|yield|pass|break|continue|assert)\b"
C_KW = r"\b(?:__kernel|kernel|__global|global|__local|local|__constant|constant|__private|void|int|uint|unsigned|float|char|short|long|double|const|static|inline|return|if|else|for|while|do|break|continue|struct|typedef|sizeof|size_t|bool|volatile|register|switch|case|default)\b"
LANGS: dict[str, list[tuple[str, str]]] = {
    "shell": [("c", r"(?:(?<=\s)|^)#[^\n]*"), ("s", r"'[^'\n]*'|\"[^\"\n]*\"")],
    "python": [("c", r"#[^\n]*"), ("s", r"[rbf]?\"\"\"[\s\S]*?\"\"\"|[rbf]?'[^'\n]*'|[rbf]?\"[^\"\n]*\""), ("k", PY_KW), ("f", r"\b(?:print|range|len|zip|dict|list|sorted|sum|open|float|int|str|enumerate|max|min)\b(?=\()")],
    "simt": [("c", r"//[^\n]*|#[^\n]*"), ("k", r"^\s*\.(?:kernel|local|shared|regs?|params?)\b"), ("lbl", r"^[A-Za-z_][\w]*:"), ("f", r"%[a-z]+(?:\.[xyz])?"), ("s", r"@!?p\d")],
    "c": [("c", r"//[^\n]*|/\*[\s\S]*?\*/"), ("k", r"^\s*#\s*\w+"), ("s", r"\"[^\"\n]*\"|'[^'\n]'"), ("k", C_KW), ("f", r"\b(?:get_global_id|get_local_id|get_group_id|get_local_size|get_num_groups|get_global_size|barrier|atomic_\w+|atomic_add|fabs|fmin|fmax|sqrt|rsqrt|sin|cos|exp|log|mad|fma|printf|simpipe_roi)\b")],
    "toml": [("c", r"#[^\n]*"), ("k", r"^\s*\[\[?[^\]\n]+\]\]?"), ("s", r"\"[^\"\n]*\"")],
    "json": [("k", r"\"[^\"\n]*\"(?=\s*:)"), ("s", r"\"[^\"\n]*\"")],
    "asm": [("c", r"#[^\n]*"), ("lbl", r"^[A-Za-z_][\w.]*:"), ("k", r"^\s*\.\w+")],
    "bibtex": [("k", r"@\w+"), ("s", r"\{[^{}\n]*(?:\{[^{}\n]*\}[^{}\n]*)*\}(?=,?\s*$)")],
    "rust": [("c", r"//[^\n]*"), ("s", r"\"[^\"\n]*\""), ("k", r"\b(?:use|let|mut|fn|pub|impl|struct|for|in|if|else|match|return|as)\b")],
}
ALIASES = {"bash": "shell", "sh": "shell", "console": "shell", "py": "python", "opencl": "c", "cl": "c", "s": "asm", "riscv": "asm"}
LANG_LABEL = {"shell": "shell", "python": "python", "simt": "simt", "c": "c", "opencl": "opencl c", "toml": "toml",
              "json": "json", "asm": "risc-v assembly", "bibtex": "bibtex", "text": "text", "output": "output",
              "rust": "rust", "yaml": "yaml", "cff": "citation.cff", "csv": "csv"}


def highlight(code: str, lang: str) -> str:
    rules = LANGS.get(ALIASES.get(lang, lang))
    return _hl(code, rules) if rules else esc(code)


# ----------------------------------------------------------------- markdown
INLINE_TAGS = re.compile(r"</?(?:kbd|br|span|abbr|sup|sub|em|strong|a|svg|use|small|mark|code)\b[^>]*>")


LINK = re.compile(r"\[((?:[^\[\]`]|`[^`]*`)+)\]\(([^)\s]+)\)")


def inline(text: str) -> str:
    """Render inline Markdown: links (whose labels may contain code), then code spans, then emphasis."""
    links: list[str] = []

    def stash_link(m: re.Match) -> str:
        url = m.group(2)
        rel = ' rel="noopener"' if url.startswith("http") else ""
        links.append(f'<a href="{esc(url)}"{rel}>{_inline_code(m.group(1))}</a>')
        return f"\x01{len(links) - 1}\x01"

    out = _inline_code(LINK.sub(stash_link, text))
    return re.sub(r"\x01(\d+)\x01", lambda m: links[int(m.group(1))], out)


def _inline_code(text: str) -> str:
    parts = re.split(r"(`+)(.+?)\1", text)
    out = []
    i = 0
    while i < len(parts):
        seg = parts[i]
        out.append(_inline_plain(seg))
        if i + 2 < len(parts):
            out.append(f"<code>{esc(parts[i + 2])}</code>")
        i += 3
    return "".join(out)


def _inline_plain(s: str) -> str:
    # protect inline HTML tags and entities
    keep: list[str] = []

    def stash(m: re.Match) -> str:
        keep.append(m.group(0))
        return f"\x00{len(keep) - 1}\x00"

    s = INLINE_TAGS.sub(stash, s)
    s = re.sub(r"&(?:[a-zA-Z]+|#\d+|#x[0-9a-fA-F]+);", stash, s)
    s = esc(s).replace("&quot;", '"').replace("&#x27;", "'")

    def link(m: re.Match) -> str:
        label, url = m.group(1), m.group(2)
        ext = url.startswith("http")
        attrs = ' rel="noopener"' if ext else ""
        return f'<a href="{url}"{attrs}>{label}</a>'

    s = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", link, s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<![\w*])\*(?!\s)([^*\n]+?)(?<!\s)\*(?![\w*])", r"<em>\1</em>", s)
    s = s.replace(" -- ", " &ndash; ")
    return re.sub(r"\x00(\d+)\x00", lambda m: keep[int(m.group(1))], s)


class Page:
    def __init__(self, slug: str, nav_title: str, section: str):
        self.slug, self.nav_title, self.section = slug, nav_title, section
        self.meta: dict[str, str] = {}
        self.headings: list[tuple[int, str, str]] = []  # level, id, text(html)
        self.sections: list[dict] = []  # for search
        self.body = ""
        self.tabs: list[tuple[str, str]] = []  # (panel id, label) of a tabbed page
        self.heading_tab: dict[str, str] = {}  # heading id -> panel id

    @property
    def url(self) -> str:
        return f"{self.slug}.html"


GENERATED = {}


def render_blocks(lines: list[str], page: Page) -> str:
    out: list[str] = []
    i = 0
    pending_class = ""
    used_ids = {h[1] for h in page.headings}

    def para_end(j: int) -> bool:
        if j >= len(lines):
            return True
        ln = lines[j]
        return (not ln.strip() or ln.startswith(("#", "```", ":::", "|", "<", "{{", "{."))
                or re.match(r"^\s*(?:[-*]|\d+\.)\s", ln) is not None)

    while i < len(lines):
        line = lines[i]
        s = line.strip()
        if not s:
            i += 1
            continue
        m = re.match(r"^\{\.([\w -]+)\}$", s)
        if m:
            pending_class = m.group(1)
            i += 1
            continue
        m = re.match(r"^\{\{([\w-]+)\}\}$", s)
        if m:
            gen = GENERATED[m.group(1)]()
            for hm in re.finditer(r'<h([23]) id="([^"]+)">([\s\S]*?)<a class="anchor"', gen):
                page.headings.append((int(hm.group(1)), hm.group(2), hm.group(3)))
            out.append(gen)
            i += 1
            continue
        m = re.match(r"^(#{2,4})\s+(.*?)(?:\s+\{#([\w-]+)\})?\s*$", line)
        if m:
            level = len(m.group(1))
            text_html = inline(m.group(2))
            hid = m.group(3) or slugify(m.group(2))
            base, k = hid, 2
            while hid in used_ids:
                hid = f"{base}-{k}"
                k += 1
            used_ids.add(hid)
            page.headings.append((level, hid, text_html))
            out.append(f'<h{level} id="{hid}">{text_html}<a class="anchor" href="#{hid}" aria-label="Link to this section">'
                       f'<svg class="icon" aria-hidden="true"><use href="#i-link"/></svg></a></h{level}>')
            i += 1
            continue
        if s.startswith("```"):
            info = s[3:].strip()
            lang = info.split()[0] if info else "text"
            tm = re.search(r'title="([^"]+)"', info)
            title = tm.group(1) if tm else LANG_LABEL.get(lang, lang)
            j = i + 1
            buf = []
            while j < len(lines) and not lines[j].strip().startswith("```"):
                buf.append(lines[j])
                j += 1
            code = "\n".join(buf)
            cls = "code"
            if lang == "output":
                cls += " code--output"
            if pending_class:
                cls += " " + pending_class
                pending_class = ""
            out.append(
                f'<div class="{cls}"><div class="code__bar"><span class="code__lang">{esc(title)}</span>'
                f'<button class="copy-btn" type="button" aria-label="Copy {esc(title)} snippet">'
                f'<svg class="icon" aria-hidden="true"><use href="#i-copy"/></svg><span class="copy-btn__label">Copy</span></button></div>'
                f'<pre tabindex="0"><code>{highlight(code, lang)}</code></pre></div>')
            i = j + 1
            continue
        if s.startswith(":::"):
            m = re.match(r"^:::(\w+)\s*(.*)$", s)
            kind, title = m.group(1), m.group(2).strip()
            j, depth, buf = i + 1, 1, []
            while j < len(lines):
                t = lines[j].strip()
                if re.match(r"^:::\w+", t):
                    depth += 1
                elif t == ":::":
                    depth -= 1
                    if depth == 0:
                        break
                buf.append(lines[j])
                j += 1
            default = {"tip": "Tip", "note": "Note", "warning": "Warning", "new": "New"}.get(kind, kind.title())
            inner = render_blocks(buf, page)
            role = ' role="note"'
            out.append(f'<aside class="callout callout--{kind}"{role}><p class="callout__title">'
                       f'<svg class="icon" aria-hidden="true"><use href="#i-{kind if kind in ICONS else "note"}"/></svg>'
                       f'{inline(title or default)}</p>{inner}</aside>')
            i = j + 1
            continue
        if s.startswith("|"):
            rows = []
            j = i
            while j < len(lines) and lines[j].strip().startswith("|"):
                rows.append(lines[j].strip())
                j += 1
            cells = [[c.strip() for c in re.split(r"(?<!\\)\|", r.strip("|"))] for r in rows]
            head, body = cells[0], [r for r in cells[1:] if not all(re.match(r"^:?-{2,}:?$", c) for c in r)]
            cls = "dtable" + (" " + pending_class if pending_class else "")
            pending_class = ""
            th = "".join(f'<th scope="col">{inline(c.replace(chr(92) + "|", "|"))}</th>' for c in head)
            trs = []
            for r in body:
                tds = []
                for k, c in enumerate(r):
                    c = inline(c.replace("\\|", "|"))
                    label = re.sub(r"<[^>]+>", "", inline(head[k])) if k < len(head) else ""
                    tds.append(f'<td data-label="{esc(html.unescape(label))}">{c}</td>')
                trs.append("<tr>" + "".join(tds) + "</tr>")
            out.append(f'<div class="table-scroll" tabindex="0" role="region" aria-label="Table"><table class="{cls}">'
                       f'<thead><tr>{th}</tr></thead><tbody>{"".join(trs)}</tbody></table></div>')
            i = j
            continue
        if re.match(r"^\s*(?:[-*]|\d+\.)\s", line):
            j = i
            buf = []
            while j < len(lines) and (lines[j].strip() == "" and j + 1 < len(lines) and re.match(r"^\s+\S|^\s*(?:[-*]|\d+\.)\s", lines[j + 1])
                                      or re.match(r"^\s*(?:[-*]|\d+\.)\s", lines[j]) or (lines[j].startswith("  ") and lines[j].strip())):
                buf.append(lines[j])
                j += 1
            out.append(render_list(buf, page, pending_class))
            pending_class = ""
            i = j
            continue
        if s.startswith("<"):
            j = i
            buf = []
            while j < len(lines) and lines[j].strip():
                buf.append(lines[j])
                j += 1
            out.append("\n".join(buf))
            i = j
            continue
        # paragraph
        j = i
        buf = []
        while not para_end(j) or j == i:
            buf.append(lines[j].strip())
            j += 1
            if j >= len(lines):
                break
        cls = f' class="{pending_class}"' if pending_class else ""
        pending_class = ""
        out.append(f"<p{cls}>{inline(' '.join(buf))}</p>")
        i = j
    return "\n".join(out)


def render_list(buf: list[str], page: Page, cls: str = "") -> str:
    first = buf[0]
    indent = len(first) - len(first.lstrip())
    ordered = bool(re.match(r"^\s*\d+\.", first))
    items: list[list[str]] = []
    for ln in buf:
        cur = len(ln) - len(ln.lstrip())
        m = re.match(r"^\s*(?:[-*]|\d+\.)\s+(.*)$", ln)
        if m and cur == indent:
            items.append([m.group(1)])
        elif items:
            items[-1].append(ln[indent + 2:] if ln.strip() else "")
    tag = "ol" if ordered else "ul"
    lis = []
    for it in items:
        head = [it[0]]
        rest_start = 1
        while rest_start < len(it) and it[rest_start].strip() and not re.match(r"^\s*(?:[-*]|\d+\.)\s|^\s*```|^\s*<", it[rest_start]):
            head.append(it[rest_start].strip())
            rest_start += 1
        rest = textwrap.dedent("\n".join(it[rest_start:])).splitlines()
        inner = inline(" ".join(head))
        if any(x.strip() for x in rest):
            sub = render_blocks(rest, page)
            lis.append(f"<li><p>{inner}</p>{sub}</li>" if sub.strip() else f"<li>{inner}</li>")
        else:
            lis.append(f"<li>{inner}</li>")
    c = f' class="{cls}"' if cls else ""
    return f"<{tag}{c}>{''.join(lis)}</{tag}>"


_DQ_ESCAPES = {"\\": "\\", '"': '"', "/": "/", "n": "\n", "t": "\t", "r": "\r", "0": "\0", " ": " "}


def yaml_scalar(v: str) -> str:
    """Value of a one-line YAML scalar from the front matter.

    Plain scalars are returned stripped. A single-quoted scalar ('...') loses
    its quotes and '' becomes '; a double-quoted scalar ("...") loses its
    quotes and its backslash escapes are decoded. A quote that opens without
    a matching close is an error, so a typo cannot leak quotes onto a page.
    """
    v = v.strip()
    if not v or v[0] not in "'\"":
        return v
    q = v[0]
    if len(v) < 2 or v[-1] != q:
        raise ValueError(f"unterminated {q}-quoted value: {v}")
    body = v[1:-1]
    if q == "'":
        if "'" in body.replace("''", ""):
            raise ValueError(f"single quote inside a single-quoted value must be doubled (''): {v}")
        return body.replace("''", "'")
    out, i = [], 0
    while i < len(body):
        c = body[i]
        if c == '"':
            raise ValueError(f'unescaped " inside a double-quoted value: {v}')
        if c == "\\":
            if i + 1 >= len(body):
                raise ValueError(f"dangling backslash in a double-quoted value: {v}")
            n = body[i + 1]
            if n in _DQ_ESCAPES:
                out.append(_DQ_ESCAPES[n])
                i += 2
                continue
            if n in "xuU":
                width = {"x": 2, "u": 4, "U": 8}[n]
                hexd = body[i + 2 : i + 2 + width]
                if len(hexd) != width or not all(h in "0123456789abcdefABCDEF" for h in hexd):
                    raise ValueError(f"bad \\{n} escape in a double-quoted value: {v}")
                out.append(chr(int(hexd, 16)))
                i += 2 + width
                continue
            raise ValueError(f"unknown escape \\{n} in a double-quoted value: {v}")
        out.append(c)
        i += 1
    return "".join(out)


def parse_front_matter(fm: str, where: str = "") -> dict[str, str]:
    """Parse the `key: value` lines of a page's front matter."""
    meta: dict[str, str] = {}
    for ln in fm.strip().splitlines():
        if not ln.strip() or ln.lstrip().startswith("#"):
            continue
        k, sep, v = ln.partition(":")
        if not sep:
            raise ValueError(f"{where}: front matter line without a colon: {ln}")
        try:
            meta[k.strip()] = yaml_scalar(v)
        except ValueError as e:
            raise ValueError(f"{where}: front matter key {k.strip()!r}: {e}") from None
    return meta


def parse_page(page: Page) -> None:
    text = (SRC / f"{page.slug}.md").read_text()
    if text.startswith("---"):
        _, fm, text = text.split("---", 2)
        page.meta.update(parse_front_matter(fm, f"{page.slug}.md"))
    page.body = render_blocks(text.strip("\n").splitlines(), page)


# ----------------------------------------------------------------- tabs
# A long page can be split into sub-tabs. It opts in with "tabs: true" in its
# front matter and marks where each tab starts with a line
#     <!-- tab: Short label -->
# placed before a group of h2 sections. Content before the first marker stays
# above the tabs. The builder renders a tab bar (links to #tab-<label>), one
# <section class="subtab-panel"> per tab ending with previous/next links, and tags
# every heading and table-of-contents entry with its panel; docs.js turns this
# into an accessible tab widget. Without JavaScript, and in print, every section
# shows in order.
TAB_MARK = re.compile(r"^<!--\s*tab:\s*(.+?)\s*-->$")
INLINE_TOC = "<!--inline-toc-->"


def tabs_enabled(page: Page) -> bool:
    return page.meta.get("tabs", "").lower() in ("true", "yes", "1")


def split_tabs(lines: list[str]) -> tuple[list[str], list[tuple[str, list[str]]]]:
    """Split page lines at tab markers (outside fenced code): (preface, [(label, lines)])."""
    preface: list[str] = []
    groups: list[tuple[str, list[str]]] = []
    fence = False
    for ln in lines:
        s = ln.strip()
        if s.startswith("```"):
            fence = not fence
        m = None if fence else TAB_MARK.match(s)
        if m:
            groups.append((m.group(1), []))
        else:
            (groups[-1][1] if groups else preface).append(ln)
    return preface, groups


def render_tabs(preface: list[str], groups: list[tuple[str, list[str]]], page: Page) -> str:
    out = [render_blocks(preface, page)] if any(ln.strip() for ln in preface) else []
    panels: list[tuple[str, str, str]] = []
    for label, lines in groups:
        if not any(ln.strip() for ln in lines):
            sys.exit(f"{page.slug}.md: tab '{label}' is empty")
        tid = "tab-" + slugify(label)
        if any(tid == p[0] for p in panels):
            sys.exit(f"{page.slug}.md: two tabs are labelled '{label}'")
        start = len(page.headings)
        body = render_blocks(lines, page)
        for h in page.headings[start:]:
            page.heading_tab[h[1]] = tid
        panels.append((tid, label, body))
    clash = {p[0] for p in panels} & {h[1] for h in page.headings}
    if clash:
        sys.exit(f"{page.slug}.md: tab id clashes with a heading id: {', '.join(sorted(clash))}")
    page.tabs = [(tid, label) for tid, label, _ in panels]
    n = len(panels)
    bar = ['<div class="subtabs__bar"><div class="subtabs__track">'
           '<button class="subtabs__scroll subtabs__scroll--prev" type="button" tabindex="-1" aria-hidden="true">'
           '<svg class="icon" aria-hidden="true"><use href="#i-left"/></svg></button>'
           '<div class="subtabs__list">']
    for k, (tid, label, _) in enumerate(panels):
        bar.append(f'<a class="subtabs__tab" href="#{tid}"><span class="subtabs__num" aria-hidden="true">{k + 1}</span>'
                   f'<span class="subtabs__label">{esc(label)}</span></a>')
    bar.append('</div><button class="subtabs__scroll subtabs__scroll--next" type="button" tabindex="-1" aria-hidden="true">'
               '<svg class="icon" aria-hidden="true"><use href="#i-right"/></svg></button></div></div>')
    out.append('<div class="subtabs" data-subtabs>')
    out.append("".join(bar))
    out.append(INLINE_TOC)
    for k, (tid, label, body) in enumerate(panels):
        pn = ['<nav class="pager subtab-pager" aria-label="Previous and next part">']
        if k > 0:
            ptid, plabel, _ = panels[k - 1]
            pn.append(f'<a class="pager__link pager__prev" href="#{ptid}" data-tab-step="-1"><small>Previous part</small>'
                      f'<span><svg class="icon" aria-hidden="true"><use href="#i-left"/></svg>{esc(plabel)}</span></a>')
        else:
            pn.append("<span></span>")
        if k + 1 < n:
            ntid, nlabel, _ = panels[k + 1]
            pn.append(f'<a class="pager__link pager__next" href="#{ntid}" data-tab-step="1"><small>Next part, {k + 2} of {n}</small>'
                      f'<span>{esc(nlabel)}<svg class="icon" aria-hidden="true"><use href="#i-right"/></svg></span></a>')
        pn.append("</nav>")
        out.append(f'<section class="subtab-panel" id="{tid}" data-tab-label="{esc(label)}">\n{body}\n{"".join(pn)}</section>')
    out.append("</div>")
    return "\n".join(out)


def apply_tabs(page: Page) -> None:
    """Render a page that opts in to sub-tabs again, split into panels (after parse_page read its front matter)."""
    if not tabs_enabled(page):
        return
    text = (SRC / f"{page.slug}.md").read_text()
    if text.startswith("---"):
        text = text.split("---", 2)[2]
    preface, groups = split_tabs(text.strip("\n").splitlines())
    if groups:
        page.headings = []
        page.body = render_tabs(preface, groups, page)


# ----------------------------------------------------------------- layout
def sprite() -> str:
    return ('<svg class="sprite" aria-hidden="true" focusable="false" xmlns="http://www.w3.org/2000/svg">'
            + "".join(ICONS.values()) + "</svg>")


BRAND = ('<svg class="brand__mark" viewBox="0 0 32 32" aria-hidden="true"><rect x="1" y="1" width="30" height="30" rx="8" class="brand__bg"/>'
         '<rect x="5" y="8" width="13.5" height="4.5" rx="2.25" fill="#4C8DFF"/><rect x="9.5" y="14.75" width="13.5" height="4.5" rx="2.25" fill="#A07CFF"/>'
         '<rect x="14" y="21.5" width="13.5" height="4.5" rx="2.25" fill="#FFB23E"/></svg>')


def sidebar(pages: dict[str, Page], current: str) -> str:
    out = ['<nav class="docs-nav" aria-label="Guides">']
    for section, items in NAV:
        out.append(f'<p class="docs-nav__section">{esc(section)}</p><ul>')
        for slug, title in items:
            p = pages[slug]
            badge = f' <span class="badge">{esc(p.meta["badge"])}</span>' if p.meta.get("badge") else ""
            cur = ' aria-current="page"' if slug == current else ""
            out.append(f'<li><a href="{p.url}"{cur}>{esc(title)}{badge}</a></li>')
        out.append("</ul>")
    out.append("</nav>")
    return "".join(out)


def toc(page: Page) -> str:
    hs = [h for h in page.headings if h[0] in (2, 3)]
    if len(hs) < 2:
        return ""
    out = ['<nav class="toc" aria-labelledby="toc-title"><p class="toc__title" id="toc-title">On this page</p><ul>']
    for level, hid, text in hs:
        plain = re.sub(r"<a class=\"anchor\".*$", "", text)
        tab = f' data-tab="{page.heading_tab[hid]}"' if hid in page.heading_tab else ""
        out.append(f'<li class="toc__l{level}"{tab}><a href="#{hid}">{plain}</a></li>')
    out.append("</ul></nav>")
    return "".join(out)


def layout(page: Page, pages: dict[str, Page], order: list[str]) -> str:
    idx = order.index(page.slug)
    prev_p = pages[order[idx - 1]] if idx > 0 else None
    next_p = pages[order[idx + 1]] if idx + 1 < len(order) else None
    title = page.meta.get("title", page.nav_title)
    desc = page.meta.get("description", "")
    lede = page.meta.get("lede", "")
    badge = page.meta.get("badge", "")
    full_title = f"{title} | simpipe docs" if page.slug != "index" else "simpipe documentation"
    crumbs = (f'<nav class="crumbs" aria-label="Breadcrumb"><ol><li><a href="../index.html">simpipe</a></li>'
              f'<li><a href="index.html">Docs</a></li><li>{esc(page.section)}</li>'
              f'<li><span aria-current="page">{esc(page.nav_title)}</span></li></ol></nav>')
    pn = ['<nav class="pager" aria-label="Previous and next page">']
    if prev_p:
        pn.append(f'<a class="pager__link pager__prev" href="{prev_p.url}" rel="prev"><small>Previous</small>'
                  f'<span><svg class="icon" aria-hidden="true"><use href="#i-left"/></svg>{esc(prev_p.nav_title)}</span></a>')
    else:
        pn.append("<span></span>")
    if next_p:
        pn.append(f'<a class="pager__link pager__next" href="{next_p.url}" rel="next"><small>Next</small>'
                  f'<span>{esc(next_p.nav_title)}<svg class="icon" aria-hidden="true"><use href="#i-right"/></svg></span></a>')
    pn.append("</nav>")
    badge_html = f' <span class="badge badge--lg">{esc(badge)}</span>' if badge else ""
    t = toc(page)
    inline_toc = (t.replace('class="toc"', 'class="toc toc--inline"').replace('id="toc-title"', 'id="toc-title-inline"')
                  .replace('aria-labelledby="toc-title"', 'aria-labelledby="toc-title-inline"')) if t else ""
    return f"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(full_title)}</title>
<meta name="description" content="{esc(desc)}">
<meta name="author" content="David Leon">
<meta name="color-scheme" content="dark light">
<meta name="theme-color" content="#0a0d13" media="(prefers-color-scheme: dark)">
<meta name="theme-color" content="#f7f8fa" media="(prefers-color-scheme: light)">
<link rel="canonical" href="{SITE}guide/{page.url}">
<meta property="og:type" content="article">
<meta property="og:title" content="{esc(full_title)}">
<meta property="og:description" content="{esc(desc)}">
<meta property="og:image" content="{SITE}assets/video/demo-poster.png">
<link rel="icon" href="../assets/img/favicon.svg" type="image/svg+xml">
<link rel="stylesheet" href="../assets/css/site.css">
<link rel="stylesheet" href="../assets/css/docs.css">
<script>
  (function () {{
    try {{
      var t = localStorage.getItem("simpipe-theme");
      if (t !== "light" && t !== "dark") {{
        t = window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
      }}
      document.documentElement.setAttribute("data-theme", t);
    }} catch (e) {{}}
    document.documentElement.classList.add("js");
  }})();
</script>
<script src="../assets/js/site.js" defer></script>
<script src="../assets/js/docs.js" defer></script>
</head>
<body class="docs-body">
{sprite()}
<a class="skip-link" href="#main">Skip to content</a>

<header class="nav nav--docs" id="top">
  <div class="nav__inner nav__inner--wide">
    <a class="brand" href="../index.html" aria-label="simpipe home">{BRAND}<span class="brand__name">simpipe</span><span class="brand__tag">docs</span></a>
    <nav class="nav__links" id="nav-links" aria-label="Primary">
      <a href="../index.html">Overview</a>
      <a href="index.html" aria-current="true" class="is-active">Docs</a>
      <a href="gpu-simt.html">GPU</a>
      <a href="python.html">Python</a>
      <a href="cite.html">Cite</a>
    </nav>
    <div class="search" data-search role="search">
      <label class="sr-only" for="search-input">Search the docs</label>
      <svg class="icon search__icon" aria-hidden="true"><use href="#i-search"/></svg>
      <input id="search-input" class="search__input" type="search" placeholder="Search the docs" autocomplete="off" spellcheck="false"
        role="combobox" aria-expanded="false" aria-controls="search-results" aria-autocomplete="list">
      <kbd class="search__key" aria-hidden="true">/</kbd>
      <div class="search__panel" id="search-results" role="listbox" aria-label="Search results" hidden></div>
    </div>
    <div class="nav__actions">
      <button class="icon-btn theme-toggle" type="button" aria-label="Switch to light theme" title="Toggle color theme">
        <svg class="icon icon--sun" aria-hidden="true"><use href="#i-sun"/></svg>
        <svg class="icon icon--moon" aria-hidden="true"><use href="#i-moon"/></svg>
      </button>
      <a class="icon-btn" href="{REPO}" aria-label="simpipe on GitHub" title="GitHub"><svg class="icon" aria-hidden="true"><use href="#i-github"/></svg></a>
      <button class="icon-btn nav__menu" type="button" aria-expanded="false" aria-controls="nav-links" aria-label="Open menu">
        <svg class="icon" aria-hidden="true"><use href="#i-menu"/></svg>
      </button>
    </div>
  </div>
</header>

<div class="docs-bar">
  <button class="docs-bar__btn" type="button" aria-expanded="false" aria-controls="docs-sidebar" data-sidebar-toggle>
    <svg class="icon" aria-hidden="true"><use href="#i-menu"/></svg><span>Guides</span>
  </button>
  <span class="docs-bar__here">{esc(page.section)} <span aria-hidden="true">/</span> {esc(page.nav_title)}</span>
</div>

<div class="docs">
  <aside class="docs-sidebar" id="docs-sidebar" aria-label="Guides navigation">
    <div class="docs-sidebar__head"><span>Guides</span>
      <button class="icon-btn" type="button" aria-label="Close guides menu" data-sidebar-close><svg class="icon" aria-hidden="true"><use href="#i-close"/></svg></button>
    </div>
    {sidebar(pages, page.slug)}
  </aside>
  <div class="docs-scrim" data-sidebar-close hidden></div>

  <main id="main" class="docs-main">
    <article class="prose{' prose--wide' if page.meta.get('wide') else ''}">
      {crumbs}
      <header class="prose__head">
        <h1>{esc(title)}{badge_html}</h1>
        {f'<p class="lede">{inline(lede)}</p>' if lede else ''}
      </header>
      {'' if page.tabs else inline_toc}
{page.body.replace(INLINE_TOC, inline_toc, 1)}
      <footer class="prose__foot">
        <a class="edit-link" href="{EDIT}{page.slug}.md"><svg class="icon" aria-hidden="true"><use href="#i-edit"/></svg>Edit this page on GitHub</a>
        <a class="edit-link" href="{REPO}/issues/new?title={esc('Docs: ' + page.nav_title)}"><svg class="icon" aria-hidden="true"><use href="#i-note"/></svg>Report a problem</a>
      </footer>
      {''.join(pn)}
    </article>
  </main>

  <aside class="docs-toc" aria-label="On this page">{t}</aside>
</div>

<footer class="docs-footer">
  <div class="docs-footer__inner">
    <p>simpipe is created, developed and maintained by <a href="https://github.com/leondavi">David Leon</a>.
    Co-author: <a href="https://www.linkedin.com/in/yossi-eni-b2aa96133/" rel="noopener">Yossi Eni</a>, who co-developed the original simpipe (v1) pipeline model.
    Released under the <a href="{REPO}/blob/master/LICENSE">GPL-3.0-or-later</a> license. <a href="cite.html">Cite simpipe</a>.</p>
  </div>
</footer>
</body>
</html>
"""


# ----------------------------------------------------------------- search index
def text_of(html_s: str) -> str:
    s = re.sub(r"<svg[\s\S]*?</svg>", " ", html_s)
    s = re.sub(r"<button[\s\S]*?</button>", " ", s)
    s = re.sub(r"<[^>]+>", " ", s)
    s = html.unescape(s)
    return re.sub(r"\s+", " ", s).strip()


def search_entries(page: Page) -> list[dict]:
    """One entry for the page intro and one per h2/h3 section (text capped to keep the index small)."""
    title = page.meta.get("title", page.nav_title)
    src = re.sub(r'<div class="subtabs__bar">[\s\S]*?</div></div>|<nav class="pager subtab-pager"[\s\S]*?</nav>', " ", page.body)
    tab_label = dict(page.tabs)
    chunks = re.split(r'(<h[23] id="[^"]+">[\s\S]*?</h[23]>)', src)
    entries = [{"p": title, "s": page.section, "h": "", "u": page.url,
                "x": text_of(page.meta.get("lede", "") + " " + chunks[0])[:400]}]
    parent = ""
    for k in range(1, len(chunks), 2):
        hm = re.match(r'<h([23]) id="([^"]+)">([\s\S]*?)<a class="anchor"', chunks[k])
        level, hid, head = hm.group(1), hm.group(2), text_of(hm.group(3))
        body = text_of(chunks[k + 1] if k + 1 < len(chunks) else "")
        if level == "2":
            parent = head
        e = {"p": title, "s": page.section, "h": head, "u": f"{page.url}#{hid}", "x": body[:400]}
        if level == "3" and parent:
            e["k"] = parent
        if hid in page.heading_tab:
            e["t"] = tab_label[page.heading_tab[hid]]
        entries.append(e)
    return entries


# ----------------------------------------------------------------- main
def refresh_config() -> None:
    exe = ROOT / "target" / "release" / "simpipe"
    if not exe.exists():
        sys.exit("build the CLI first: cargo build --release -p simpipe-cli")
    names = [l.split()[0] for l in subprocess.run([str(exe), "presets"], capture_output=True, text=True).stdout.splitlines()
             if l.startswith("  ")]
    for n in names:
        gpu = n.startswith(("edu-", "research-"))
        args = [str(exe), "config", n] + (["--gpu"] if gpu else [])
        out = subprocess.run(args, capture_output=True, text=True, check=True).stdout
        (DATA / f"{'gpu' if gpu else 'cpu'}-{n}.json").write_text(out)
    print(f"refreshed {len(names)} preset dumps in {DATA.relative_to(ROOT)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--refresh-config", action="store_true", help="re-dump preset JSON with the release CLI first")
    a = ap.parse_args()
    if a.refresh_config:
        refresh_config()
    GENERATED["config-tables"] = lambda: config_tables(DATA)
    GENERATED["preset-table"] = lambda: preset_table(DATA)
    GENERATED["gpu-config-tables"] = lambda: gpu_tables(DATA)

    pages: dict[str, Page] = {}
    order: list[str] = []
    for section, items in NAV:
        for slug, title in items:
            pages[slug] = Page(slug, title, section)
            order.append(slug)
    for p in pages.values():
        parse_page(p)
        apply_tabs(p)
    index = []
    for p in pages.values():
        (GUIDE / p.url).write_text(layout(p, pages, order))
        index.extend(search_entries(p))
    (GUIDE / "search-index.json").write_text(json.dumps(index, ensure_ascii=False, separators=(",", ":")))
    size = (GUIDE / "search-index.json").stat().st_size
    print(f"built {len(pages)} pages, search index {len(index)} entries ({size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()

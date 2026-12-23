#!/usr/bin/env python3
"""Check internal links of the project website (docs/).

    python3 docs/tools/check_links.py            # exit code 1 if anything is broken

For every HTML file under docs/ (except docs/tools), checks that
  * every relative href/src points to an existing file,
  * every #fragment exists as an id in the target page,
  * every <use href="#icon"> refers to a symbol defined in the same page,
  * every page has exactly one <h1> and no duplicate ids.
External links (http, https, mailto) are listed but not fetched.
Standard library only.
"""

from __future__ import annotations

import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

DOCS = Path(__file__).resolve().parents[1]


class Collector(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.ids: list[str] = []
        self.links: list[tuple[str, str, int]] = []  # (attr, value, line)
        self.uses: list[tuple[str, int]] = []
        self.h1 = 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if "id" in a and a["id"]:
            self.ids.append(a["id"])
        if tag == "h1":
            self.h1 += 1
        if tag == "use":
            self.uses.append((a.get("href") or a.get("xlink:href") or "", self.getpos()[0]))
            return
        for attr in ("href", "src", "poster"):
            if attr in a and a[attr] is not None:
                self.links.append((attr, a[attr], self.getpos()[0]))

    handle_startendtag = handle_starttag


def parse(path: Path) -> Collector:
    c = Collector()
    c.feed(path.read_text(encoding="utf-8"))
    return c


def main() -> int:
    pages = sorted(p for p in DOCS.rglob("*.html") if "tools" not in p.relative_to(DOCS).parts)
    parsed = {p: parse(p) for p in pages}
    errors: list[str] = []
    external: set[str] = set()
    checked = 0
    for page, c in parsed.items():
        rel = page.relative_to(DOCS)
        dupes = {i for i in c.ids if c.ids.count(i) > 1}
        if dupes:
            errors.append(f"{rel}: duplicate ids {sorted(dupes)}")
        if c.h1 != 1:
            errors.append(f"{rel}: {c.h1} <h1> elements (expected 1)")
        symbols = set(c.ids)
        for href, line in c.uses:
            if href.startswith("#") and href[1:] not in symbols:
                errors.append(f"{rel}:{line}: <use> refers to missing symbol {href}")
        for attr, value, line in c.links:
            if attr == "href" and value.startswith(("http://", "https://", "mailto:")):
                external.add(value)
                continue
            if value.startswith(("data:", "javascript:")) or value == "":
                continue
            checked += 1
            parts = urlsplit(value)
            target = page if not parts.path else (page.parent / unquote(parts.path)).resolve()
            if target.is_dir():
                target = target / "index.html"
            if not target.exists():
                errors.append(f"{rel}:{line}: {attr}=\"{value}\" -> missing file {target.relative_to(DOCS) if DOCS in target.parents else target}")
                continue
            if parts.fragment and target.suffix == ".html":
                tc = parsed.get(target) or parse(target)
                if unquote(parts.fragment) not in tc.ids:
                    errors.append(f"{rel}:{line}: {attr}=\"{value}\" -> no id \"{parts.fragment}\" in {target.relative_to(DOCS)}")
    print(f"checked {len(pages)} pages, {checked} internal links, {len(external)} distinct external links (not fetched)")
    if "-v" in sys.argv:
        for e in sorted(external):
            print("  external:", e)
    for e in errors:
        print("ERROR", e)
    if errors:
        print(f"{len(errors)} problem(s)")
        return 1
    print("no broken internal links")
    return 0


if __name__ == "__main__":
    sys.exit(main())

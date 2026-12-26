"""Sub-tabs of long guide pages: grouping of sections in docs/tools/build_docs.py."""

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "docs" / "tools"))

import build_docs as bd  # noqa: E402

PAGE = """Intro before the tabs.

<!-- tab: First steps -->

## Alpha

Text of alpha.

### Alpha detail

```text
<!-- tab: Not a tab -->
```

<!-- tab: Going further -->

## Beta

See [alpha](#alpha).

## Gamma {#custom-gamma}

Last words.
"""


def tabbed_page(text: str = PAGE) -> bd.Page:
    page = bd.Page("demo", "Demo", "Testing")
    page.meta = {"title": "Demo", "tabs": "true"}
    preface, groups = bd.split_tabs(text.splitlines())
    page.body = bd.render_tabs(preface, groups, page)
    return page


def test_markers_split_the_page_outside_code_fences():
    preface, groups = bd.split_tabs(PAGE.splitlines())
    assert [label for label, _ in groups] == ["First steps", "Going further"]
    assert "Intro before the tabs." in preface
    assert "<!-- tab: Not a tab -->" in groups[0][1]


def test_every_heading_belongs_to_its_tab():
    page = tabbed_page()
    assert page.tabs == [("tab-first-steps", "First steps"), ("tab-going-further", "Going further")]
    assert page.heading_tab == {"alpha": "tab-first-steps", "alpha-detail": "tab-first-steps",
                                "beta": "tab-going-further", "custom-gamma": "tab-going-further"}


def test_panels_bar_and_part_links():
    body = tabbed_page().body
    assert body.index("Intro before the tabs.") < body.index('<div class="subtabs" data-subtabs>')
    assert re.findall(r'<a class="subtabs__tab" href="#([\w-]+)"', body) == ["tab-first-steps", "tab-going-further"]
    panels = re.findall(r'<section class="subtab-panel" id="([\w-]+)"', body)
    assert panels == ["tab-first-steps", "tab-going-further"]
    first, second = body.split('<section class="subtab-panel" id="tab-going-further"')
    assert 'id="alpha"' in first and 'id="beta"' in second
    assert 'href="#tab-going-further" data-tab-step="1"' in first and "Next part, 2 of 2" in first
    assert 'href="#tab-first-steps" data-tab-step="-1"' in second and 'data-tab-step="1"' not in second
    assert body.count(bd.INLINE_TOC) == 1


def test_table_of_contents_and_search_know_the_tab():
    page = tabbed_page()
    toc = bd.toc(page)
    assert '<li class="toc__l2" data-tab="tab-first-steps"><a href="#alpha">' in toc
    assert '<li class="toc__l2" data-tab="tab-going-further"><a href="#custom-gamma">' in toc
    entries = {e["u"]: e for e in bd.search_entries(page)}
    assert entries["demo.html#beta"]["t"] == "Going further"
    assert entries["demo.html#alpha-detail"]["t"] == "First steps"
    assert "t" not in entries["demo.html"]
    # the tab bar and the part links stay out of the indexed text
    assert all("Next part" not in e["x"] and "First steps" not in e["x"] for e in entries.values())


def test_pages_without_the_switch_keep_markers_as_comments():
    page = bd.Page("demo", "Demo", "Testing")
    page.body = bd.render_blocks(PAGE.splitlines(), page)
    assert not page.tabs and not page.heading_tab
    assert "subtabs" not in page.body and "<!-- tab: First steps -->" in page.body


@pytest.mark.parametrize("text, message", [
    ("<!-- tab: A -->\n## One\n<!-- tab: A -->\n## Two\n", "two tabs"),
    ("<!-- tab: A -->\n\n<!-- tab: B -->\n## Two\n", "is empty"),
    ("<!-- tab: B -->\n## Tab b\n", "clashes"),
])
def test_bad_tab_layouts_are_rejected(text, message, capsys):
    with pytest.raises(SystemExit) as e:
        tabbed_page(text)
    assert message in str(e.value)


def test_the_gpu_guide_is_grouped_into_tabs():
    page = bd.Page("gpu-simt", "GPU programming with SIMT", "GPU")
    bd.parse_page(page)
    bd.apply_tabs(page)
    assert bd.tabs_enabled(page) and 6 <= len(page.tabs) <= 10
    h2 = [hid for level, hid, _ in page.headings if level == 2]
    assert h2 and all(hid in page.heading_tab for hid in h2)
    # tabs follow the page order: the panel of each h2 never goes back
    order = [t for t, _ in page.tabs]
    seen = [order.index(page.heading_tab[hid]) for hid in h2]
    assert seen == sorted(seen) and set(seen) == set(range(len(order)))
    # every anchor other pages link to opens a tab
    links = set()
    for f in (ROOT / "docs" / "guide" / "src").glob("*.md"):
        links |= set(re.findall(r"gpu-simt\.html#([\w-]+)", f.read_text()))
    assert links and all(frag in page.heading_tab for frag in links)

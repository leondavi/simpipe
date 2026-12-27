"""Front-matter parsing of the guide builder and the stray-quote check of the
link checker (docs/tools). Standard library only: no simpipe import."""

import importlib.util
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[2] / "docs" / "tools"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"_docs_{name}", TOOLS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


build_docs = _load("build_docs")
check_links = _load("check_links")


@pytest.mark.parametrize(
    "raw, value",
    [
        ("plain text", "plain text"),
        ("  padded  ", "padded"),
        ("has: a colon", "has: a colon"),
        ("'single'", "single"),
        ("'`simpipe.arch` lets you'", "`simpipe.arch` lets you"),
        ("'the program''s memory'", "the program's memory"),
        ("''", ""),
        ('"double"', "double"),
        ('"say \\"hi\\" \\\\ there"', 'say "hi" \\ there'),
        ('"caf\\u00e9\\tok"', "caf\u00e9\tok"),
        ('"it\'s fine"', "it's fine"),
        ("don't quote me", "don't quote me"),
    ],
)
def test_front_matter_scalars_are_unquoted(raw, value):
    assert build_docs.yaml_scalar(raw) == value


@pytest.mark.parametrize("raw", ["'open", '"open', "'it's'", '"a"b"', '"bad \\q escape"', '"\\u12"'])
def test_malformed_quoted_scalars_are_errors(raw):
    with pytest.raises(ValueError):
        build_docs.yaml_scalar(raw)


def test_front_matter_parses_every_key():
    meta = build_docs.parse_front_matter(
        "title: 'A title'\nbadge: new\nlede: 'It''s here'\ndescription: \"One - two\"\n", "page.md"
    )
    assert meta == {"title": "A title", "badge": "new", "lede": "It's here", "description": "One - two"}


def test_every_guide_page_has_clean_front_matter():
    for src in sorted((TOOLS.parent / "guide" / "src").glob("*.md")):
        text = src.read_text(encoding="utf-8")
        assert text.startswith("---"), src.name
        meta = build_docs.parse_front_matter(text.split("---", 2)[1], src.name)
        for key in ("title", "description", "lede", "badge"):
            if key in meta:
                assert check_links.stray_quote(meta[key].strip("`")) is None, (src.name, key)


def test_stray_quotes_are_found_in_titles_ledes_and_descriptions():
    page = check_links.Collector()
    page.feed(
        '<html><head><title>Fine title</title>'
        '<meta name="description" content="\'quoted\'">'
        '<meta property="og:title" content="Fine"></head>'
        '<body><h1>Heading <span class="badge">new</span></h1>'
        "<p class=\"lede\">'<code>simpipe.arch</code> lets you <em>build</em>'</p></body></html>"
    )
    found = {what: check_links.stray_quote(text) for what, text, _ in page.texts}
    assert found["<title>"] is None
    assert found["<h1>"] is None
    assert found["<meta og:title>"] is None
    assert found["<meta description>"] == "starts with \"'\""
    assert found["lede"] == "starts with \"'\""

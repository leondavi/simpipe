"""The notebook runner (docs/tools/run_notebooks.py): outputs, masking of
host-dependent text, tags, magics, and idempotent --write."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOKS = sorted((ROOT / "docs" / "notebooks").glob("*.ipynb"))


def load_runner():
    spec = importlib.util.spec_from_file_location("run_notebooks", ROOT / "docs" / "tools" / "run_notebooks.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_notebooks"] = mod
    spec.loader.exec_module(mod)
    return mod


def cell(kind, src, tags=()):
    c = {"cell_type": kind, "metadata": {"tags": list(tags)} if tags else {}, "source": src.splitlines(True)}
    if kind == "code":
        c.update(outputs=[], execution_count=None)
    return c


def notebook(tmp_path, cells):
    nb = {"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    p = tmp_path / "t.ipynb"
    p.write_text(json.dumps(nb))
    return p


class Rich:
    pass


def test_write_stores_outputs_masks_and_is_idempotent(tmp_path):
    run = load_runner()
    p = notebook(tmp_path, [
        cell("markdown", "# Title"),
        cell("code", "%matplotlib inline\nimport os, warnings\n"
                     "print('ci', os.environ.get('SIMPIPE_NOTEBOOK_CI'))\n"
                     "print('took 12.5 ms and 3 us')\n"
                     "warnings.warn('p99 2.1 ms (42.5% of host time)')\n"
                     "x = 6 * 7\nx"),
        cell("code", "class R:\n"
                     "    def _repr_svg_(self): return '<svg/>'\n"
                     "    def _repr_html_(self): return '<b>r</b>'\n"
                     "    def __repr__(self): return 'R()'\n"
                     "display(R())\nobject()"),
        cell("code", "import torch\nprint(torch.__version__)", tags=["requires-torch"]),
    ])
    assert run.main(["--write", str(p)]) == 0
    first = p.read_text()
    assert run.main(["--write", str(p)]) == 0
    assert p.read_text() == first, "a second --write changed the notebook"

    cells = [c for c in json.loads(first)["cells"] if c["cell_type"] == "code"]
    outs = cells[0]["outputs"]
    text = "".join("".join(o.get("text", [])) for o in outs)
    assert "ci None" in text
    assert "took … and …" in text
    assert "UserWarning: p99 … (…% of host time)" in text
    assert outs[-1]["output_type"] == "execute_result"
    assert outs[-1]["data"]["text/plain"] == ["42"]
    d = cells[1]["outputs"][0]["data"]
    assert d["image/svg+xml"] == ["<svg/>"] and d["text/html"] == ["<b>r</b>"] and d["text/plain"] == ["R()"]
    assert "0x…" in "".join(cells[1]["outputs"][1]["data"]["text/plain"])
    if importlib.util.find_spec("torch") is None:
        assert cells[2]["outputs"] == [], "a requires-torch cell ran without PyTorch"


def test_check_sets_ci_skips_and_fails_on_errors_and_stale_versions(tmp_path):
    run = load_runner()
    p = notebook(tmp_path, [
        cell("code", "import os\nassert os.environ['SIMPIPE_NOTEBOOK_CI'] == '1'"),
        cell("code", "raise SystemError('not run')", tags=["skip-ci"]),
    ])
    nb = json.loads(p.read_text())
    import simpipe
    nb["metadata"]["simpipe_version"] = simpipe.__version__
    p.write_text(json.dumps(nb))
    assert run.main(["--check", str(p)]) == 0
    nb["metadata"]["simpipe_version"] = "0.0.0"
    p.write_text(json.dumps(nb))
    assert run.main(["--check", str(p)]) == 1
    nb["metadata"]["simpipe_version"] = simpipe.__version__
    nb["cells"].append(cell("code", "1 / 0"))
    p.write_text(json.dumps(nb))
    assert run.main(["--check", str(p)]) == 1


@pytest.mark.parametrize("path", NOTEBOOKS, ids=[p.name for p in NOTEBOOKS])
def test_shipped_notebooks_are_well_formed(path):
    nb = json.loads(path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert nb["metadata"].get("simpipe_version"), "outputs were not written with run_notebooks.py --write"
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            for o in c["outputs"]:
                assert o["output_type"] != "error", f"{path.name} stores an error output"

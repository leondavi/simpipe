"""The Python package on every host system: text files are UTF-8 with Unix
line endings whatever the locale (Windows defaults to a legacy code page),
paths may hold spaces and non-ASCII letters, guest files the host cannot
name are written under valid names with a warning, and the package works in
processes started with ``spawn`` (the only start method on Windows)."""

import ast
import json
import multiprocessing
import pickle
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest

import simpipe as sp
from simpipe import _core
from simpipe.sim import execute

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "src_py" / "simpipe"


def test_every_text_file_names_its_encoding():
    """open(), Path.read_text() and Path.write_text() in the package never fall back to
    the locale's encoding, which is not UTF-8 on many Windows systems."""
    missing = []
    for path in sorted(PKG.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            # open(...) and pathlib's Path.read_text / Path.write_text
            # (simpipe._text's own helpers of those names set it).
            f = node.func
            if isinstance(f, ast.Name) and f.id == "open":
                name = "open"
            elif isinstance(f, ast.Attribute) and f.attr in ("read_text", "write_text", "open"):
                name = f.attr
            else:
                continue
            kws = {k.arg for k in node.keywords}
            mode = node.args[1] if len(node.args) > 1 else next((k.value for k in node.keywords if k.arg == "mode"), None)
            binary = isinstance(mode, ast.Constant) and "b" in str(mode.value)
            # Doctest-style examples in docstrings are not parsed as code.
            if not binary and "encoding" not in kws:
                missing.append(f"{path.name}:{node.lineno} {name}()")
    assert not missing, missing


def test_files_round_trip_in_folders_with_spaces_and_accents(tmp_path):
    d = tmp_path / "Dossier de José Müller" / "配置"
    d.mkdir(parents=True)
    cfg = sp.Config.preset("ooo-small")
    cfg["ooo.rob_size"] = 77
    for name in ("machine é.toml", "machine é.json", "MACHINE.TOML"):
        p = d / name
        cfg.save(p)
        raw = p.read_bytes()
        assert b"\r" not in raw, "Unix line endings on every system"
        if p.suffix.lower() == ".toml":
            assert not raw.lstrip().startswith(b"{"), "written as TOML, whatever the case of the suffix"
        if sys.version_info >= (3, 11) or p.suffix == ".json":
            assert sp.Config.from_file(p)["ooo.rob_size"] == 77
    # A configuration written elsewhere with Windows line endings and a
    # UTF-8 comment.
    crlf = d / "crlf.toml"
    crlf.write_bytes("# réglage\r\npreset = \"ooo-small\"\r\n[ooo]\r\nrob_size = 55\r\n".encode("utf-8"))
    if sys.version_info >= (3, 11):
        assert sp.Config.from_file(crlf)["ooo.rob_size"] == 55
    # Statistics saved with non-ASCII text read back exactly.
    st = d / "stats ü.json"
    st.write_bytes(json.dumps({"cycles": 5, "note": "µs → ns"}, ensure_ascii=False).encode("utf-8"))
    assert sp.Stats.load(st)["note"] == "µs → ns"


def test_a_program_in_a_folder_with_spaces(tmp_path):
    d = tmp_path / "my programs é"
    d.mkdir()
    prog = d / "hello world.s"
    prog.write_bytes((ROOT / "examples" / "riscv" / "hello.s").read_bytes().replace(b"\n", b"\r\n"))
    n, code, out = execute(prog)
    assert (code, out) == (0, "Hello from simpipe!\n")
    st = sp.Simulator(str(prog), sp.Config.preset("inorder-scalar")).run()
    assert st.exit_code == 0


# mkdirat(AT_FDCWD, "/out"), then create and write /out/CON and /out/a:b.
NAMES = ["/out/CON", "/out/a:b"]


def _writer() -> str:
    asm = ".text\n_start:\n  li a0, -100\n  la a1, d\n  li a2, 0x1ed\n  li a7, 34\n  ecall\n"
    for i, _ in enumerate(NAMES):
        asm += (
            f"  li a0, -100\n  la a1, p{i}\n  li a2, 0x241\n  li a3, 0x1a4\n  li a7, 56\n  ecall\n"
            f"  mv s0, a0\n  la a1, p{i}\n  li a2, 4\n  li a7, 64\n  ecall\n  mv a0, s0\n  li a7, 57\n  ecall\n"
        )
    asm += "  li a0, 0\n  li a7, 93\n  ecall\n.data\nd:\n  .string \"/out\"\n"
    for i, n in enumerate(NAMES):
        asm += f"p{i}:\n  .string \"{n}\"\n"
    return asm


def test_guest_files_the_host_cannot_name_are_renamed_with_a_warning(tmp_path):
    out = tmp_path / "sortie é"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _core.run_functional(asm=_writer(), out_dir=str(out))
    msgs = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
    if sys.platform == "win32":
        assert (out / "out" / "CON_").read_bytes() == b"/out"
        assert (out / "out" / "a%3Ab").read_bytes() == b"/out"
        assert any("/out/CON" in m for m in msgs) and any("/out/a:b" in m for m in msgs), msgs
    else:
        assert (out / "out" / "CON").read_bytes() == b"/out"
        assert (out / "out" / "a:b").read_bytes() == b"/out"
        assert not msgs, msgs
    # The same through a Simulator.
    s = sp.Simulator(sp.Program.asm(_writer()), "inorder-scalar")
    s.run()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert s.write_files(tmp_path / "again") == 2
    assert len([w for w in caught if issubclass(w.category, UserWarning)]) == (2 if sys.platform == "win32" else 0)


def test_results_pickle_for_worker_processes():
    """Configurations and statistics cross process boundaries (the
    ``spawn`` start method pickles everything it sends)."""
    cfg = sp.Config.preset("inorder-scalar")
    assert pickle.loads(pickle.dumps(cfg)).to_dict() == cfg.to_dict()
    st = sp.Simulator(sp.Program.asm("li a0, 3\nli a7, 93\necall\n"), cfg).run()
    back = pickle.loads(pickle.dumps(st))
    assert back.cycles == st.cycles and back.exit_code == 3


def test_runs_in_spawned_worker_processes():
    """Windows starts worker processes with ``spawn``: each imports simpipe
    afresh. Module-level functions of the package run there unchanged."""
    hello = str(ROOT / "examples" / "riscv" / "hello.s")
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as ex:
        results = list(ex.map(execute, [hello, hello]))
    assert [r[1:] for r in results] == [(0, "Hello from simpipe!\n")] * 2
    assert results[0][0] == results[1][0] == execute(hello)[0]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows paths")
def test_windows_paths_with_either_separator(tmp_path):
    d = tmp_path / "x y"
    d.mkdir()
    p = d / "c.toml"
    sp.Config.preset("ooo-small").save(p)
    for form in (str(p), str(p).replace("\\", "/")):
        assert sp.Config.from_file(form)["ooo.rob_size"] == sp.Config.preset("ooo-small")["ooo.rob_size"]

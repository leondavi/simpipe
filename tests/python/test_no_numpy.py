"""The base package works without NumPy.

Each check runs in a fresh interpreter where importing NumPy fails (an
import hook blocks it), so this test is meaningful whether or not NumPy is
installed; CI also runs it in an environment without NumPy.
"""

import subprocess
import sys
import textwrap

import pytest

BLOCK = textwrap.dedent(
    """
    import sys, importlib.abc

    class _NoNumpy(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name == "numpy" or name.startswith("numpy.") or name == "torch" or name.startswith("torch."):
                raise ModuleNotFoundError(f"No module named {name!r}", name=name)
            return None

    sys.meta_path.insert(0, _NoNumpy())
    for m in [m for m in sys.modules if m == "numpy" or m.startswith("numpy.")]:
        del sys.modules[m]
    """
)


def run_without_numpy(code: str) -> str:
    src = BLOCK + textwrap.dedent(code) + "\nassert 'numpy' not in sys.modules, 'numpy was imported'\nprint('ok')\n"
    out = subprocess.run([sys.executable, "-c", src], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0 and out.stdout.strip().endswith("ok"), out.stdout + out.stderr
    return out.stdout


def test_import_and_run():
    run_without_numpy(
        """
        import simpipe as sp
        st = sp.run("coremark", "inorder-scalar", sim__max_insts=20_000)
        assert st.insts > 0
        """
    )


def test_arch_without_numpy(tmp_path):
    run_without_numpy(
        f"""
        import simpipe as sp
        from simpipe.arch import CpuArch, GpuArch, CustomUnit
        a = CpuArch.preset("inorder-dual", name="edge", cores=2)
        a.save({str(tmp_path / "edge.toml")!r})
        assert CpuArch.load({str(tmp_path / "edge.toml")!r}) == a
        assert a.run("coremark", max_insts=20_000).insts > 0
        assert GpuArch(cus=2).to_config()["num_sms"] == 2
        """
    )


def test_blocker_blocks():
    with pytest.raises(AssertionError):
        run_without_numpy("import numpy")


HW = """
import simpipe as sp
from simpipe import hw

class Mac(hw.Accelerator):
    latency = 2

    @hw.op(0, {"a": hw.Port((4, 4), "int8", at="rs1"), "c": hw.Port((4, 4), "int32", at="rs2", io="inout")})
    def mma(self, ctx, a, c):
        c += a
"""


def test_hw_class_definition_without_numpy():
    run_without_numpy(HW + "\nassert hw.available() is False\n")


def test_running_a_python_component_without_numpy_is_a_clear_error():
    run_without_numpy(
        HW
        + """
from simpipe.arch import CpuArch, CustomUnit
a = CpuArch.preset("inorder-dual", custom_units=(CustomUnit.python(Mac, name="mac"),))
try:
    a.run("coremark", max_insts=1000, python_components=True)
except Exception as e:  # noqa: BLE001
    msg = str(e)
    assert "numpy" in msg.lower() and "pip install" in msg, msg
else:
    raise AssertionError("ran without NumPy")
"""
    )

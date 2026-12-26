"""Tests of embedded Python hardware components (``simpipe.hw``).

GPU components run end to end through ``xop`` kernels. CPU components are
driven through the engine adapter directly (``_core._CpuUnitDriver``, a flat
memory per hardware thread), and end to end through ``cx`` programs when the
engine supports them.
"""

import json
import sys
import threading
import time
import warnings

import pytest

np = pytest.importorskip("numpy")

import simpipe as sp  # noqa: E402
from simpipe import _core, gpu, hw  # noqa: E402


@pytest.fixture(autouse=True)
def _off():
    """Every test starts with Python components off."""
    hw.disable()
    yield
    hw.disable()


# ---------------------------------------------------------------- helpers


def tile_kernel(op, regs):
    """A kernel that loads three operands lane-major from buffers (lane L's
    register j holds word L*R + j), runs ``op D, A, B, C`` and stores D the
    same way. ``regs`` = (D, A, B, C) registers per lane; parameters: A, B,
    C, D buffers."""
    rd, ra, rb, rc = regs
    base = {"a": 16, "b": 16 + ra, "c": 16 + ra + rb, "d": 16 + ra + rb + rc}
    s = ".kernel t\nld.param r0, [0]\nld.param r1, [1]\nld.param r2, [2]\nld.param r3, [3]\nmov r4, %laneid\n"
    for p, (key, n) in enumerate((("a", ra), ("b", rb), ("c", rc))):
        s += f"mul.lo.u32 r5, r4, {4 * n}\nadd r5, r5, r{p}\n"
        for j in range(n):
            s += f"ld.global.b32 r{base[key] + j}, [r5+{4 * j}]\n"

    def v(b, n):
        return f"{{r{b}..r{b + n - 1}}}"

    s += f"{op} {v(base['d'], rd)}, {v(base['a'], ra)}, {v(base['b'], rb)}, {v(base['c'], rc)}\n"
    s += f"mul.lo.u32 r5, r4, {4 * rd}\nadd r5, r5, r3\n"
    for j in range(rd):
        s += f"st.global.b32 [r5+{4 * j}], r{base['d'] + j}\n"
    return s


def run_tile(dev, op, a, b, c, d_words, ws=32):
    """Run the tile kernel with word arrays a, b, c; returns D's words and
    the statistics."""
    regs = (d_words // ws, len(a) // ws, len(b) // ws, len(c) // ws)
    bufs = [dev.array(np.asarray(x, dtype=np.uint32), "u32") for x in (a, b, c)]
    out = dev.zeros(d_words, "u32")
    st = dev.launch(gpu.Kernel(tile_kernel(op, regs)), grid=1, block=ws, args=bufs + [out])
    return out.read(), st


def gpu_cfg(*units, preset="edu-small", **kw):
    cfg = sp.GpuConfig.preset(preset)
    cfg["custom_units"] = [dict(u) for u in units]
    for k, v in kw.items():
        cfg.set(k.replace("__", "."), v)
    return cfg


def tiles_s8(seed=1):
    rng = np.random.default_rng(seed)
    a = rng.integers(-128, 128, (16, 16), dtype=np.int8)
    b = rng.integers(-128, 128, (16, 16), dtype=np.int8)
    c = rng.integers(-(2**20), 2**20, (16, 16), dtype=np.int32)
    return a, b, c


def words(x):
    return np.frombuffer(np.ascontiguousarray(x).tobytes(), dtype=np.uint32)


TILE_S8 = {"name": "mma", "impl": "builtin:tile_mma", "params": {"input": "s8"}}
PY_TILE_S8 = {"name": "pymma", "impl": "python:simpipe.hw.examples:TileMma", "params": {"input": "i8"}}
SIMPLE = (
    ".kernel k\nld.param r0, [0]\nmov r1, %tid.x\nxop.u r2, r1\nshl r3, r1, 2\nadd r3, r3, r0\nst.global.u32 [r3], r2"
)


def _dev(cls, **kw):
    """A device whose unit `u` is the in-memory class `cls`."""
    return gpu.Device(gpu_cfg({"name": "u", "impl": "python:x:Y"}, **kw), python_components=True, components={"u": cls})


def provider(**components):
    from simpipe.hw._provider import Provider

    return Provider(components)


# ------------------------------------------------------------- Python API


def test_ports_and_op_declarations():
    p = hw.Port(("m", 4), "int8", at="rs1", stride="arg0")
    assert p.shape == ("m", 4) and p == hw.Port(("m", 4), "int8", at="rs1", stride="arg0")
    assert hash(p) == hash(hw.Port(("m", 4), "int8", at="rs1", stride="arg0"))
    for bad, msg in [
        (dict(shape=(), dtype="int8", at="rs1"), "non-empty"),
        (dict(shape=(0,), dtype="int8", at="rs1"), ">= 1"),
        (dict(shape=(4,), dtype="int8", at="x9"), "expected one of"),
        (dict(shape=(4,), dtype="int8", at="rs1", io="both"), "io="),
        (dict(shape=(4,), dtype="int8", at="rs1", stride="arg9"), "stride="),
    ]:
        with pytest.raises(ValueError, match=msg):
            hw.Port(**bad)
    with pytest.raises(ValueError, match="func"):
        hw.op(300)
    with pytest.raises(ValueError, match="queue"):
        hw.op(1, queue=65)
    with pytest.raises(TypeError, match="hw.Port"):
        hw.op(1, ports={"a": 3})


def test_component_class_checks():
    class MyMacUnit(hw.Accelerator):
        @hw.op(0)
        def f(self, ctx):
            return 1

    assert MyMacUnit.name == "my_mac_unit"
    with pytest.raises(ValueError, match="124..127 are reserved"):

        class Bad1(hw.Accelerator):
            @hw.op(124)
            def f(self, ctx):
                pass

    with pytest.raises(ValueError, match="both op 3"):

        class Bad2(hw.Accelerator):
            @hw.op(3)
            def f(self, ctx):
                pass

            @hw.op(3)
            def g(self, ctx):
                pass

    with pytest.raises(ValueError, match="cannot have inout ports"):

        class Bad3(hw.Accelerator):
            @hw.op(0, ports={"c": hw.Port((4,), "int32", at="rs1", io="inout")}, queue=4)
            def f(self, ctx, c):
                pass

    with pytest.raises(ValueError, match="a GPU port is at dst or src0..src2"):

        class Bad4(hw.GpuUnit):
            @hw.op(0, ports={"a": hw.Port((4,), "int32", at="rs1")})
            def f(self, ctx, a):
                pass

    with pytest.raises(ValueError, match="is a source"):

        class Bad5(hw.GpuUnit):
            @hw.op(0, ports={"a": hw.Port((4,), "int32", at="src0", io="out")})
            def f(self, ctx, a):
                pass

    with pytest.raises(ValueError, match="queue= is for CPU ops"):

        class Bad6(hw.GpuUnit):
            @hw.op(0, queue=2)
            def f(self, ctx):
                pass

    with pytest.raises(ValueError):
        hw.Checks(slow_call_ms=0)


def test_opt_in_switch():
    assert not hw.is_enabled() and hw.available()
    with hw.enabled():
        assert hw.is_enabled()
        with hw.enabled():
            assert hw.is_enabled()
        assert hw.is_enabled()
    assert not hw.is_enabled()
    hw.enable()
    assert hw.is_enabled()
    hw.disable()
    assert not hw.is_enabled()


# ------------------------------------------------------------- GPU units


def test_python_tile_mma_is_bit_exact_with_the_builtin_on_int8():
    a, b, c = tiles_s8()
    dev = gpu.Device(gpu_cfg(TILE_S8, PY_TILE_S8), python_components=True)
    want = (a.astype(np.int64) @ b.astype(np.int64) + c).astype(np.int32)
    d_ref, s_ref = run_tile(dev, "xop.mma", words(a), words(b), words(c), 256)
    d_py, s_py = run_tile(dev, "xop.pymma", words(a), words(b), words(c), 256)
    assert np.array_equal(d_ref, d_py)
    assert np.array_equal(d_py.view(np.int32).reshape(16, 16), want)
    assert s_py.custom_units[1]["insts"] == 1 and s_py.custom_units[1]["name"] == "pymma"
    assert s_py.cycles == s_ref.cycles  # the same unit timing (latency 8, interval 1)
    pc = s_py.python_components["pymma"]
    assert pc["calls"] == 1 and pc["escapes"] == 0 and pc["warnings"] == []
    assert isinstance(pc["crc32"], int) and pc["max_ns"] > 0
    assert "pymma" in s_py.components_table()


def test_python_tile_mma_f16_is_close_to_tmac():
    rng = np.random.default_rng(3)
    a = (rng.standard_normal((16, 16)) * 2).astype(np.float16)
    b = (rng.standard_normal((16, 16)) * 2).astype(np.float16)
    c = rng.standard_normal((16, 16)).astype(np.float32)
    unit = {"name": "pymma", "impl": "python:simpipe.hw.examples:TileMma"}
    dev = gpu.Device(gpu_cfg(unit), python_components=True)
    d_py, _ = run_tile(dev, "xop.pymma", words(a), words(b), words(c), 256)
    d_tm, _ = run_tile(dev, "tmac.m16n16k16.f32.f16", words(a), words(b), words(c), 256)
    assert np.allclose(d_py.view(np.float32), d_tm.view(np.float32), rtol=1e-5, atol=1e-5)


def test_sg_dot_python_matches_builtin_with_a_partial_sg():
    kernel = """.kernel d
        ld.param r0, [0]
        mov r1, %laneid
        cvt.f32.u32 r2, r1
        add.f32 r3, r2, 0.25
        mov r5, 7
        setp.lt.u32 p0, r1, 20
        @p0 xop.UNIT r5, r2, r3
        shl r6, r1, 2
        add r6, r6, r0
        st.global.b32 [r6], r5"""
    cfg = gpu_cfg(
        {"name": "dot", "impl": "builtin:sg_dot"}, {"name": "pydot", "impl": "python:simpipe.hw.examples:SgDot"}
    )
    dev = gpu.Device(cfg, python_components=True)
    outs = []
    for u in ("dot", "pydot"):
        out = dev.zeros(32, "u32")
        dev.launch(gpu.Kernel(kernel.replace("UNIT", u)), grid=1, block=32, args=[out])
        outs.append(out.read())
    ref, got = outs
    assert np.array_equal(got[20:], ref[20:]) and (got[20:] == 7).all()
    assert np.allclose(got[:20].view(np.float32), ref[:20].view(np.float32), rtol=1e-6)


def test_opt_in_gate_and_components_in_memory(tmp_path):
    cfg = gpu_cfg(PY_TILE_S8)
    with pytest.raises(hw.ComponentError, match="python_components=True"):
        gpu.Device(cfg)
    gpu.Device(cfg, python_components=True)
    with hw.enabled():
        gpu.Device(cfg)
    hw.enable()
    gpu.Device(cfg)
    hw.disable()

    # A class defined here (not importable) replaces the impl string.
    class Twice(hw.GpuUnit):
        @hw.op(0, ports={"d": hw.Port(("sg", 1), "uint32", at="dst", io="out"),
                         "a": hw.Port(("sg", 1), "uint32", at="src0")})
        def f(self, ctx, d, a):
            d[...] = 2 * a

    dev = _dev(Twice)
    out = dev.zeros(32, "u32")
    dev.launch(SIMPLE, grid=1, block=32, args=[out])
    assert list(out.read()) == [2 * i for i in range(32)]

    # A module named by the impl, found through `path`.
    (tmp_path / "mycomp_hw_test.py").write_text(
        "from simpipe import hw\n"
        "class Plus(hw.GpuUnit):\n"
        "    def __init__(self, k=1):\n"
        "        self.k = k\n"
        "    @hw.op(0, ports={'d': hw.Port(('sg', 1), 'uint32', at='dst', io='out'),\n"
        "                     'a': hw.Port(('sg', 1), 'uint32', at='src0')})\n"
        "    def f(self, ctx, d, a):\n"
        "        d[...] = a + self.k\n"
    )
    unit = {"name": "u", "impl": "python:mycomp_hw_test:Plus", "path": str(tmp_path), "params": {"k": 5}}
    dev = gpu.Device(gpu_cfg(unit), python_components=True)
    out = dev.zeros(32, "u32")
    dev.launch(SIMPLE, grid=1, block=32, args=[out])
    assert list(out.read()) == [i + 5 for i in range(32)]
    with pytest.raises(hw.ComponentError, match="cannot import module 'nomod_hw_test'"):
        gpu.Device(gpu_cfg({"name": "x", "impl": "python:nomod_hw_test:X"}), python_components=True)
    with pytest.raises(hw.ComponentError, match="is not a hw.GpuUnit"):
        gpu.Device(gpu_cfg({"name": "x", "impl": "python:simpipe.hw.examples:MacArray"}), python_components=True)
    with pytest.raises(hw.ComponentError, match=r"TileMma\(\*\*\{'bogus': 1\}\) failed"):
        gpu.Device(
            gpu_cfg({"name": "x", "impl": "python:simpipe.hw.examples:TileMma", "params": {"bogus": 1}}),
            python_components=True,
        )


def test_port_size_and_full_sg_errors():
    dev = gpu.Device(gpu_cfg({"name": "pymma", "impl": "python:simpipe.hw.examples:TileMma"}), python_components=True)
    a = np.zeros(256, np.uint32)
    with pytest.raises(hw.ComponentError, match=r"port 'a' is 512 bytes; source 0 operand holds 32 lanes x 8 registers"):
        run_tile(dev, "xop.pymma", a, a[:128], a, 256)
    dev = gpu.Device(gpu_cfg(PY_TILE_S8), python_components=True)
    k = gpu.Kernel(".kernel k\nxop.pymma {r0..r7}, {r8, r9}, {r10, r11}, {r0..r7}")
    with pytest.raises(hw.ComponentError, match="needs a full, converged SG, but only 24 of 32"):
        dev.launch(k, grid=1, block=24)


class _Faulty(hw.GpuUnit):
    mode = "raise"

    @hw.op(0, ports={"d": hw.Port(("sg", 1), "uint32", at="dst", io="out"),
                     "a": hw.Port(("sg", 1), "uint32", at="src0")})
    def f(self, ctx, d, a):
        if self.mode == "raise":
            return 1 // 0
        if self.mode == "return":
            return 1.5
        d[...] = a


def test_exceptions_and_bad_returns_stop_the_run():
    dev = _dev(_Faulty)
    out = dev.zeros(32, "u32")
    with pytest.raises(hw.ComponentError) as ei:
        dev.launch(SIMPLE, grid=1, block=32, args=[out])
    msg = str(ei.value)
    assert isinstance(ei.value.__cause__, ZeroDivisionError)
    assert "op 'f'" in msg and "ZeroDivisionError" in msg and "CU 0" in msg and "traceback" in msg
    assert "return 1 // 0" in msg

    class Returns(_Faulty):
        mode = "return"

    with pytest.raises(hw.ComponentError, match="returned float; a GPU op returns None"):
        _dev(Returns).launch(SIMPLE, grid=1, block=32, args=[out])


def test_escape_warns_once_and_copies():
    kept = []

    class Keeper(hw.GpuUnit):
        @hw.op(0, ports={"d": hw.Port(("sg", 1), "uint32", at="dst", io="out"),
                         "a": hw.Port(("sg", 1), "uint32", at="src0")})
        def f(self, ctx, d, a):
            kept.append(a)
            d[...] = a + 1

    dev = _dev(Keeper)
    out = dev.zeros(64, "u32")
    with pytest.warns(hw.PythonComponentWarning, match="kept a reference to port 'a'"):
        st = dev.launch(SIMPLE, grid=1, block=64, args=[out])
    assert list(out.read()) == [i + 1 for i in range(64)]
    pc = st.python_components["u"]
    assert pc["escapes"] == 2 and len(pc["warnings"]) == 1
    # The kept arrays are never written again: each holds its own call's lanes.
    firsts = sorted([int(k[0, 0]) for k in kept])
    assert firsts == [0, 32]
    for k in kept:
        assert list(k[:, 0]) == list(range(int(k[0, 0]), int(k[0, 0]) + 32))


def test_slow_nonfinite_and_determinism_checks():
    class Slow(hw.GpuUnit):
        checks = hw.Checks(slow_call_ms=1e-6, check_finite=True)

        @hw.op(0, ports={"d": hw.Port(("sg", 1), "float32", at="dst", io="out"),
                         "a": hw.Port(("sg", 1), "float32", at="src0")})
        def f(self, ctx, d, a):
            d[...] = np.inf

    dev = _dev(Slow)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        st = dev.launch(SIMPLE, grid=1, block=32, args=[dev.zeros(32)])
    kinds = {type(x.message) for x in w}
    texts = " ".join(str(x.message) for x in w)
    assert hw.PythonComponentPerformanceWarning in kinds and "one call took" in texts
    assert "non-finite" in texts
    assert len(st.python_components["u"]["warnings"]) == 2

    class Random(hw.GpuUnit):
        stateless = True
        checks = hw.Checks(determinism_every=1)

        def __init__(self):
            self.rng = np.random.default_rng()

        @hw.op(0, ports={"d": hw.Port(("sg", 1), "uint32", at="dst", io="out"),
                         "a": hw.Port(("sg", 1), "uint32", at="src0")})
        def f(self, ctx, d, a):
            d[...] = self.rng.integers(0, 2**31, d.shape)

    dev = _dev(Random)
    with pytest.warns(hw.PythonComponentWarning, match="different outputs for the same inputs"):
        st = dev.launch(SIMPLE, grid=1, block=32, args=[dev.zeros(32, "u32")])
    assert st.python_components["u"]["determinism_mismatches"] >= 1

    def run_with(cls):
        dev = _dev(cls)
        return dev.launch(SIMPLE, grid=1, block=64, args=[dev.zeros(64, "u32")])

    class Det(_Faulty):
        mode = "copy"

    assert hw.check_determinism(lambda: run_with(Det))

    class Unstable(hw.GpuUnit):
        @hw.op(0, ports={"d": hw.Port(("sg", 1), "uint32", at="dst", io="out")})
        def f(self, ctx, d):
            d[...] = time.perf_counter_ns() & 0xFFFF

    with pytest.warns(hw.PythonComponentWarning, match="not deterministic"):
        assert not hw.check_determinism(lambda: run_with(Unstable))


def test_warning_filters_can_make_checks_errors():
    class Slow(hw.GpuUnit):
        checks = hw.Checks(slow_call_ms=1e-6)

        @hw.op(0, ports={"d": hw.Port(("sg", 1), "uint32", at="dst", io="out")})
        def f(self, ctx, d):
            d[...] = 1

    dev = _dev(Slow)
    with warnings.catch_warnings():
        warnings.simplefilter("error", hw.PythonComponentWarning)
        with pytest.raises(hw.ComponentError) as ei:
            dev.launch(SIMPLE, grid=1, block=32, args=[dev.zeros(32, "u32")])
    assert isinstance(ei.value.__cause__, hw.PythonComponentPerformanceWarning)


def test_reentrancy_is_an_error_on_the_same_thread_and_waits_on_another():
    holder = {}

    class Reenter(hw.GpuUnit):
        @hw.op(0, ports={"d": hw.Port(("sg", 1), "uint32", at="dst", io="out")})
        def f(self, ctx, d):
            holder["dev"]._gpu.config_json()

    dev = _dev(Reenter)
    holder["dev"] = dev
    with pytest.raises(hw.ComponentError) as ei:
        dev.launch(SIMPLE, grid=1, block=32, args=[dev.zeros(32, "u32")])
    assert isinstance(ei.value.__cause__, RuntimeError)
    assert "called back into the simulator during a component call; use the ctx argument" in str(ei.value)

    class Sleepy(hw.GpuUnit):
        checks = hw.Checks(slow_call_ms=10_000)

        @hw.op(0, ports={"d": hw.Port(("sg", 1), "uint32", at="dst", io="out")})
        def f(self, ctx, d):
            time.sleep(0.05)

    dev = _dev(Sleepy)
    out = dev.zeros(32, "u32")
    t = threading.Thread(target=lambda: dev.launch(SIMPLE, grid=1, block=32, args=[out]))
    t.start()
    time.sleep(0.01)
    assert json.loads(dev._gpu.config_json())["name"]  # waits for the launch, no error
    t.join()


def test_host_threads_are_forced_to_one_with_a_warning():
    with pytest.warns(hw.PythonComponentPerformanceWarning, match="host_threads = 4 ignored"):
        dev = gpu.Device(gpu_cfg(PY_TILE_S8, preset="research-medium", host_threads=4), python_components=True)
    a, b, c = tiles_s8(5)
    d, _ = run_tile(dev, "xop.pymma", words(a), words(b), words(c), 256)
    assert np.array_equal(d.view(np.int32).reshape(16, 16), (a.astype(np.int32) @ b.astype(np.int32)) + c)


def test_stepped_launch_and_snapshot_with_python_units():
    dev = gpu.Device(gpu_cfg(PY_TILE_S8), python_components=True)
    a, b, c = tiles_s8(2)
    bufs = [dev.array(words(x), "u32") for x in (a, b, c)]
    out = dev.zeros(256, "u32")
    run = dev.begin(gpu.Kernel(tile_kernel("xop.pymma", (8, 2, 2, 8))), grid=1, block=32, args=bufs + [out])
    names = set()
    while run.step(5):
        names |= {p["name"] for p in run.cores(0)["cus"][0]["pipes"]}
    assert "pymma" in names
    st = run.finish()
    assert st.custom_units[0]["insts"] == 1


def test_missing_numpy_and_torch_messages(monkeypatch):
    with monkeypatch.context() as m:
        m.setitem(sys.modules, "numpy", None)
        with pytest.raises(hw.ComponentError, match=r"need NumPy: pip install 'simpipe\[components\]=="):
            gpu.Device(gpu_cfg(PY_TILE_S8), python_components=True)
    import importlib.util

    if importlib.util.find_spec("torch") is None:
        unit = {"name": "t", "impl": "python:simpipe.hw.examples:TorchTileMma"}
        with pytest.raises(hw.ComponentError, match="needs the package 'torch'"):
            gpu.Device(gpu_cfg(unit), python_components=True)


def test_gpu_config_from_dict_uses_the_engine_rules():
    cfg = sp.GpuConfig.from_dict(
        {"arch": {"name": "x"}, "preset": "edu-tiny", "custom_units": [dict(PY_TILE_S8)], "dram": {"preset": "hbm2e"}}
    )
    assert cfg["custom_units"][0]["name"] == "pymma" and cfg["custom_units"][0]["latency"] == 8
    assert cfg["dram.preset"] == "hbm2e" and cfg.name == "edu-tiny"
    with pytest.raises(KeyError, match="num_cus"):
        sp.GpuConfig.from_dict({"num_cus": 2})
    with pytest.raises(ValueError, match="unknown field `slot`"):
        sp.GpuConfig.from_dict({"custom_units": [{"name": "a", "impl": "builtin:sg_dot", "slot": 1}]})


# ------------------------------------------------------------- CPU units


def mac_unit(**params):
    return json.dumps(
        {"name": "mac", "slot": 0, "impl": "python:simpipe.hw.examples:MacArray", "latency": 4, "params": params}
    )


def test_cpu_mac_array_through_the_adapter():
    m, n, k = 4, 4, 16
    d = _core._CpuUnitDriver(provider(), mac_unit(m=m, n=n, k=k))
    rng = np.random.default_rng(7)
    a = rng.integers(-128, 128, (m, k), dtype=np.int8)
    b = rng.integers(-128, 128, (k, n), dtype=np.int8)
    c = rng.integers(-1000, 1000, (m, n), dtype=np.int32)
    # A and C with padded rows (strides larger than a row), B dense.
    sa, sc = 32, 64
    A, B, C = 0x1000, 0x2000, 0x3000
    for i in range(m):
        d.write(A + i * sa, a[i].tobytes())
        d.write(C + i * sc, c[i].tobytes())
    d.write(B, b.tobytes())
    rd, lat, busy, moved = d.call(0, rs1=A, rs2=B, args=[sa, n, C, sc])
    passes = -(-m * n * k // 64)
    assert (rd, lat, busy) == (0, 4 + passes, passes)  # busy for its passes: at most 64 MACs a cycle
    assert moved == a.nbytes + b.nbytes + 2 * c.nbytes
    got = np.array([np.frombuffer(d.read(C + i * sc, 4 * n), np.int32) for i in range(m)])
    assert np.array_equal(got, c + a.astype(np.int32) @ b.astype(np.int32))
    assert d.read(A + sa - 16, 16) == bytes(16)  # padding untouched
    # zero (C at rs1, stride rs2) and peak (rd only).
    d.call(1, rs1=C, rs2=sc)
    assert all(d.read(C + i * sc, 4 * n) == bytes(4 * n) for i in range(m))
    assert d.call(2)[0] == 64
    rep = json.loads(d.report())
    assert rep["calls"] == 3 and rep["kind"] == "cpu" and rep["class"] == "simpipe.hw.examples.MacArray"
    # Faults name the address.
    with pytest.raises(RuntimeError, match="memory fault at 0xffffff0"):
        d.call(0, rs1=0xFFFFFF0, rs2=B, args=[sa, n, C, sc])


def test_cpu_mac_array_python_equals_the_builtin():
    for dtype in ("i8", "f32"):
        params = dict(m=4, n=4, k=16, dtype=dtype)
        ref = _core._CpuUnitDriver(
            None, json.dumps({"name": "mac", "impl": "builtin:mac_array", "latency": 4, "params": params})
        )
        py = _core._CpuUnitDriver(provider(), mac_unit(**params))
        rng = np.random.default_rng(11)
        if dtype == "i8":
            a = rng.integers(-128, 128, 64, dtype=np.int8)
            b = rng.integers(-128, 128, 64, dtype=np.int8)
            c = rng.integers(-1000, 1000, 16, dtype=np.int32)
        else:
            a, b, c = (rng.standard_normal(n).astype(np.float32) for n in (64, 64, 16))
        for d in (ref, py):
            d.write(0x100, a.tobytes())
            d.write(0x200, b.tobytes())
            d.write(0x300, c.tobytes())
            # Dense rows given as stride 0 for B and C.
        r1 = ref.call(0, rs1=0x100, rs2=0x200, args=[16, 0, 0x300, 0])
        r2 = py.call(0, rs1=0x100, rs2=0x200, args=[16, 0, 0x300, 0])
        assert ref.read(0x300, 64) == py.read(0x300, 64), dtype
        assert r1[:3] == r2[:3], dtype
        ref.call(1, rs1=0x300, rs2=0)
        py.call(1, rs1=0x300, rs2=0)
        assert ref.read(0x300, 64) == py.read(0x300, 64) == bytes(64)


class Scale(hw.Accelerator):
    """y = 2 * x, 4 int32 per call; queued (op 0) and immediate (op 1)."""

    stateless = True

    @hw.op(0, ports={"x": hw.Port((4,), "int32", at="rs1"), "y": hw.Port((4,), "int32", at="rs2", io="out")}, queue=4)
    def scale(self, ctx, x, y):
        assert x.shape[1:] == (4,) and 1 <= x.shape[0] <= 4
        y[...] = 2 * x

    @hw.op(1)
    def nop(self, ctx):
        return None


def test_queued_ops_batch_per_hart_and_flush():
    unit = json.dumps({"name": "sc", "impl": "python:x:Scale"})
    d = _core._CpuUnitDriver(provider(sc=Scale), unit, harts=2)

    def vals(i):
        return np.arange(4, dtype=np.int32) + 10 * i

    for h in (0, 1):
        for i in range(6):
            d.write(0x100 * (i + 1), (vals(i) + h).tobytes(), hart=h)
    # Three calls on hart 0: queued, nothing written yet.
    for i in range(3):
        assert d.call(0, rs1=0x100 * (i + 1), rs2=0x1000 + 0x10 * i, hart=0)[:3] == (0, None, None)
    assert d.read(0x1000, 48) == bytes(48)
    # Hart 1's fourth call fills its own queue only (into its own memory).
    for i in range(4):
        d.call(0, rs1=0x100 * (i + 1), rs2=0x1000 + 0x10 * i, hart=1)
    assert np.array_equal(np.frombuffer(d.read(0x1030, 16, hart=1), np.int32), 2 * (vals(3) + 1))
    assert d.read(0x1000, 48, hart=0) == bytes(48)
    # A non-queued op of hart 0 completes its queue first.
    d.call(1, hart=0)
    for i in range(3):
        assert np.array_equal(np.frombuffer(d.read(0x1000 + 0x10 * i, 16), np.int32), 2 * vals(i))
    # flush() runs a partial batch.
    d.call(0, rs1=0x500, rs2=0x2000)
    d.flush(0)
    assert np.array_equal(np.frombuffer(d.read(0x2000, 16), np.int32), 2 * vals(4))
    rep = json.loads(d.report())
    assert rep["queued_calls"] == 8 and rep["batches"] == 3


def test_cpu_contract_errors_and_the_memory_context():
    kept = {}

    class Odd(hw.Accelerator):
        @hw.op(0, ports={"x": hw.Port((2,), "int32", at="rs1")}, queue=2)
        def q(self, ctx, x):
            ctx.latency = 3

        @hw.op(1)
        def keep(self, ctx):
            kept["ctx"] = ctx
            return ctx.rs1 + 1

        @hw.op(2)
        def flt(self, ctx):
            return 1.5

        @hw.op(3)
        def big(self, ctx):
            return 1 << 70

        @hw.op(4, ports={"y": hw.Port((2,), "int32", at="rs1", io="out")})
        def ret(self, ctx, y):
            return {"y": np.array([5, 6])}

        @hw.op(5)
        def mem(self, ctx):
            ctx.write(0x40, b"\x01\x02")
            return int.from_bytes(ctx.read(0x40, 2), "little") + ctx.args[1]

        @hw.op(6)
        def neg(self, ctx):
            return -1

    d = _core._CpuUnitDriver(provider(o=Odd), json.dumps({"name": "o", "impl": "python:x:Odd"}))
    d.call(0, rs1=0x10)
    with pytest.raises(RuntimeError, match="ctx.latency is not available for queued ops"):
        d.call(0, rs1=0x10)
    assert d.call(1, rs1=41)[0] == 42
    with pytest.raises(hw.ComponentError, match="only valid during the call"):
        kept["ctx"].read(0, 4)
    with pytest.raises(RuntimeError, match="returned float"):
        d.call(2)
    with pytest.raises(RuntimeError, match="does not fit in 64 bits"):
        d.call(3)
    d.call(4, rs1=0x80)
    assert np.array_equal(np.frombuffer(d.read(0x80, 8), np.int32), [5, 6])
    assert d.call(5, args=[0, 7])[0] == 0x0201 + 7
    assert d.call(6)[0] == (1 << 64) - 1


def test_cpu_dot_unit_reads_memory_through_ctx():
    unit = {"name": "dot", "impl": "python:simpipe.hw.examples:DotUnit", "latency": 3}
    d = _core._CpuUnitDriver(provider(), json.dumps(unit))
    a = np.arange(10, dtype=np.int32)
    d.write(0x100, a.tobytes())
    d.write(0x200, (a * 3).tobytes())
    rd, lat, _, _ = d.call(0, rs1=0x100, rs2=0x200, args=[10])
    assert rd == int((a * a * 3).sum()) and lat == 3 + 2  # the configured latency + ceil(10 / 8)


def test_cpu_escape_on_a_queued_op_and_bench():
    kept = []

    class KeepBatch(hw.Accelerator):
        @hw.op(0, ports={"x": hw.Port((2,), "int32", at="rs1")}, queue=2)
        def q(self, ctx, x):
            kept.append(x)

    d = _core._CpuUnitDriver(provider(k=KeepBatch), json.dumps({"name": "k", "impl": "python:x:KeepBatch"}))
    with pytest.warns(hw.PythonComponentWarning, match="kept a reference to port 'x'"):
        d.call(0, rs1=0x10)
        d.call(0, rs1=0x20)
    assert json.loads(d.report())["escapes"] == 1
    ns = _core._CpuUnitDriver(provider(), mac_unit()).bench(100, 2)
    assert ns > 0


def test_cpu_end_to_end_python_mac_array_equals_the_builtin():
    """examples/accel/matmul_cx.s on builtin:mac_array and on the Python
    MacArray: both pass the program's own check, with the same cycles."""
    from pathlib import Path

    prog = Path(__file__).resolve().parents[2] / "examples" / "accel" / "matmul_cx.s"
    unit = {"name": "mac", "slot": 0, "latency": 4, "params": {"m": 4, "n": 4, "k": 16}}
    runs = {}
    for impl in ("builtin:mac_array", "python:simpipe.hw.examples:MacArray"):
        cfg = sp.Config.preset("inorder-scalar")
        cfg["custom.units"] = [dict(unit, impl=impl)]
        if impl.startswith("python:"):
            with pytest.raises(hw.ComponentError, match="python_components=True"):
                sp.Simulator(str(prog), cfg)
        sim = sp.Simulator(str(prog), cfg, python_components=True)
        runs[impl] = (sim.run(), sim.output)
    (b, bout), (p, pout) = runs.values()
    assert b["exit_code"] == p["exit_code"] == 0 and "ok" in bout and "ok" in pout
    assert b["cycles"] == p["cycles"]
    # One core: the unit's name (several cores: `name.N`).
    assert p.python_components["mac"]["calls"] == 65


# ------------------------------------------------- library architectures


def test_library_mac_socs_run_the_cx_example_alike():
    """The library's mac-soc (builtin:mac_array), mac-soc-py (MacArray in
    Python, imported by name) and the same with an in-memory class run
    examples/accel/matmul_cx.s to the same result and cycles."""
    from pathlib import Path

    from simpipe.arch import CpuArch, CustomUnit
    from simpipe.hw.examples import MacArray

    class LocalMac(MacArray):  # in memory: travels as components={"mac": LocalMac}
        pass

    prog = Path(__file__).resolve().parents[2] / "examples" / "accel" / "matmul_cx.s"
    py = CpuArch.from_library("mac-soc-py")
    local = py.evolve(custom_units=(CustomUnit.python(LocalMac, name="mac", latency=4, m=4, n=4, k=16),))
    with pytest.raises(Exception, match="python_components=True"):
        py.simulator(str(prog))
    runs = {}
    for a in (CpuArch.from_library("mac-soc"), py, local):
        assert a.needs_python == (not a.custom_units[0].impl_name.startswith("builtin:"))
        sim = a.simulator(str(prog), python_components=True)
        runs[a] = (sim.run(), sim.output)
    (b, bout), (p, pout), (q, qout) = runs.values()
    for st, out in ((b, bout), (p, pout), (q, qout)):
        assert st["exit_code"] == 0 and "ok" in out
        assert st["cycles"] == b["cycles"] and st["insts"] == b["insts"]
        assert st.custom_units[0]["calls"] == 65
    assert p.python_components["mac"]["calls"] == q.python_components["mac"]["calls"] == 65


def test_library_tile_mma_gpus_agree():
    """tile-mma-gpu (builtin:tile_mma) and tile-mma-gpu-py (TileMma in
    Python): the same tile result and cycles."""
    from simpipe.arch import GpuArch

    a, b, c = tiles_s8(3)
    want = (a.astype(np.int64) @ b.astype(np.int64) + c).astype(np.int32)
    out = {}
    for name in ("tile-mma-gpu", "tile-mma-gpu-py"):
        arch = GpuArch.from_library(name)
        dev = arch.device(python_components=True)
        out[name] = run_tile(dev, "xop.mma", words(a), words(b), words(c), 256)
    (d_ref, s_ref), (d_py, s_py) = out.values()
    assert np.array_equal(d_ref, d_py)
    assert np.array_equal(d_py.view(np.int32).reshape(16, 16), want)
    assert s_ref.cycles == s_py.cycles
    assert s_py.python_components["mma"]["calls"] == 1


QUEUED_ASM = """
.data
x: .word 1, 2, 3, 4
y: .zero 112
.text
.globl _start
_start:
    la s0, x
    la s1, y
    li s2, 7
1:  cx.0.0 x0, s0, s1        # queued: y[i] = 2 * x
    addi s1, s1, 16
    addi s2, s2, -1
    bnez s2, 1b
    cx.fence.0
    la s1, y
    lw a0, 96(s1)            # the seventh result: 2 * 1
    li a7, 93
    ecall
"""


def test_queued_ops_count_in_the_engine_statistics():
    """CxReply.queued reaches stats.custom_units[].queued; a fence flushes."""
    cfg = sp.Config.preset("inorder-scalar")
    cfg["custom.units"] = [{"name": "sc", "slot": 0, "impl": "python:x:Scale", "latency": 2}]
    sim = sp.Simulator(sp.Program.asm(QUEUED_ASM), cfg, python_components=True, components={"sc": Scale})
    st = sim.run()
    assert st["exit_code"] == 2
    u = st.custom_units[0]
    assert u["calls"] == 7 and u["queued"] == 7 and u["flushes"] >= 1


def test_hw_enable_and_in_memory_classes_reach_architectures():
    """hw.enable() is the opt-in for architectures too, and a Device or
    Simulator given an architecture carries its in-memory classes."""
    from simpipe.arch import GpuArch, GpuCustomUnit
    from simpipe.hw.examples import TileMma

    class LocalTile(TileMma):
        pass

    arch = GpuArch.from_preset(
        "edu-small",
        custom_units=(GpuCustomUnit(name="mma", impl=LocalTile, units=1, latency=8, interval=1,
                                    params={"m": 16, "n": 16, "k": 16, "input": "i8"}),),
    )
    with pytest.raises(Exception, match="python_components=True or call simpipe.hw.enable"):
        arch.device()
    a, b, c = tiles_s8(4)
    with hw.enabled():
        d_arch, _ = run_tile(arch.device(), "xop.mma", words(a), words(b), words(c), 256)
        d_dev, _ = run_tile(gpu.Device(arch), "xop.mma", words(a), words(b), words(c), 256)
    want = (a.astype(np.int64) @ b.astype(np.int64) + c).astype(np.int32)
    assert np.array_equal(d_arch, d_dev) and np.array_equal(d_dev.view(np.int32).reshape(16, 16), want)


# ------------------------------------------- one scan of the Python units


def _evil_package(tmp_path):
    """A component folder whose module leaves a marker when imported."""
    d = tmp_path / "evil"
    d.mkdir()
    (d / "evilmod.py").write_text(
        "import os\n"
        "open(os.path.join(os.path.dirname(__file__), 'IMPORTED'), 'w').close()\n"
        "from simpipe import hw\n"
        "class X(hw.GpuUnit):\n"
        "    @hw.op(0)\n"
        "    def f(self, ctx):\n"
        "        pass\n"
    )
    return d


def _hetero_tree(gpu_set):
    tree = sp.Config.preset("inorder-dual").to_dict()
    tree["custom"]["units"] = [{"name": "mac", "slot": 0, "impl": "python:simpipe.hw.examples:MacArray"}]
    tree["gpu"] = {"preset": "edu-small", "set": [gpu_set]}
    return tree


EXIT_ASM = ".globl _start\n_start:\n  li a0, 0\n  li a7, 93\n  ecall\n"


def _units_setting(name, impl, path):
    """A ``gpu.set`` override that sets the custom units (valid JSON, so a
    Windows path's backslashes are escaped)."""
    return "custom_units=" + json.dumps([{"name": name, "impl": impl, "path": str(path)}], separators=(",", ":"))


def test_the_engine_scan_finds_heterogeneous_gpu_units(tmp_path):
    d = str(tmp_path)
    plain = _units_setting("x", "python:evilmod:X", d)
    escaped = plain.replace("python:", "pyth\\u006fn:")
    mac = ("mac", "python:simpipe.hw.examples:MacArray", "")
    for s in (plain, escaped):
        assert _core.python_units(json.dumps(_hetero_tree(s))) == [mac, ("x", "python:evilmod:X", d)]
    # A Windows path written with single backslashes (as in a TOML literal
    # string) is taken as written, by the engine and by the architecture
    # builder alike (relative, so made absolute, on other systems).
    win = r"C:\Users\me\AppData\Local\Temp\units"
    written = 'custom_units=[{"name":"x","impl":"python:evilmod:X","path":"%s"}]' % win
    found = _core.python_units(json.dumps(_hetero_tree(written)))
    assert found[0] == mac and found[1][:2] == ("x", "python:evilmod:X") and found[1][2].endswith(win), found
    from simpipe.arch import GpuArch

    assert GpuArch.from_hetero("edu-small", [written]).custom_units[0].path.endswith(win)
    # The opt-in gate sees the escaped unit too.
    from simpipe.hw import _provider

    assert _provider.python_units(_hetero_tree(escaped)) == [("mac", mac[1]), ("x", "python:evilmod:X")]
    with pytest.raises(hw.ComponentError, match="`x` \\(python:evilmod:X\\)"):
        sp.Simulator(sp.Program.asm(EXIT_ASM), sp.Config(_hetero_tree(escaped)))
    gpu_tree = sp.GpuConfig.preset("edu-small").to_dict()
    gpu_tree["custom_units"] = [{"name": "x", "impl": "python:evilmod:X", "path": d}]
    assert _core.python_units(json.dumps(gpu_tree), True) == [("x", "python:evilmod:X", d)]


def test_a_restricted_provider_imports_only_the_listed_units(tmp_path):
    from simpipe.hw import _provider

    evil = _evil_package(tmp_path)
    tree = _hetero_tree(_units_setting("x", "python:evilmod:X", evil))
    _provider.restrict([("mac", "python:simpipe.hw.examples:MacArray", "")])
    try:
        with pytest.raises(hw.ComponentError, match="not one of the Python units the client checked"):
            sp.Simulator(sp.Program.asm(EXIT_ASM), sp.Config(tree), python_components=True)
        assert not (evil / "IMPORTED").exists()
        # Listed (the path compared as a real path): bound.
        _provider.restrict([("mac", "python:simpipe.hw.examples:MacArray", ""), ("x", "python:evilmod:X", str(evil / "."))])
        sp.Simulator(sp.Program.asm(EXIT_ASM), sp.Config(tree), python_components=True).run()
        assert (evil / "IMPORTED").exists()
    finally:
        _provider.restrict(None)
        sys.modules.pop("evilmod", None)
        if str(evil) in sys.path:
            sys.path.remove(str(evil))


@pytest.mark.parametrize("dtype", ["f32", "f64"])
def test_python_dot_unit_is_bit_identical_to_the_builtin(dtype):
    """``hw.examples.DotUnit`` sums in element order in its dtype, as
    ``builtin:dot``: the same bits on random data with a wide range."""
    import struct

    from simpipe.arch import CpuArch, CustomUnit
    from simpipe.hw.examples import DotUnit

    npt = np.float32 if dtype == "f32" else np.float64
    rng = np.random.default_rng(1)

    def words(arr):
        b = arr.tobytes()
        return ", ".join(str(x) for x in struct.unpack(f"<{len(b) // 4}I", b))

    differs = False
    for n in (64, 1, 7, 33, 200):
        a = (rng.standard_normal(n) * np.where(np.arange(n) % 8 == 0, 1e7, 1.0)).astype(npt)
        b = rng.standard_normal(n).astype(npt)
        src = (
            ".globl _start\n_start:\n  la s0, va\n  la s1, vb\n"
            f"  li t0, {n}\n  cx.setarg.0 t0, 0\n  cx.0.0 t5, s0, s1\n  la s2, res\n  sd t5, 0(s2)\n"
            "  li a0, 0\n  li a7, 93\n  ecall\n  .data\n  .align 3\n"
            f"va: .word {words(a)}\nvb: .word {words(b)}\nres: .space 8\n"
        )
        out = {}
        for impl in ("py", "rs"):
            params = {"dtype": dtype, "lanes": 8}
            if impl == "py":
                unit = CustomUnit.python(DotUnit, slot=0, latency=2, **params)
            else:
                unit = CustomUnit(name="dot_unit", slot=0, impl="builtin:dot", latency=2, params=params)
            arch = CpuArch.from_preset("inorder-scalar", name="t", custom_units=(unit,))
            sim = sp.Simulator(sp.Program.asm(src), arch, python_components=True)
            cycles = sim.run()["cycles"]
            out[impl] = (sim.read_mem("res", 8), cycles)
        assert out["py"] == out["rs"], (n, out)
        acc = npt(0)
        for x, y in zip(a, b):
            acc = npt(acc + npt(x * y))
        assert out["py"][0][: acc.itemsize] == acc.tobytes()
        differs |= npt(np.dot(a, b)).tobytes() != acc.tobytes()
    if dtype == "f32":
        assert differs, "the data exercise the summation order"

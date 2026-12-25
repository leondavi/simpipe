"""Multicore results in Python: per-thread and per-core tables, coherence and
interconnect summaries, core-count sweeps and the parallel suite script
(requires the extension: `maturin develop`)."""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

import simpipe as sp
from simpipe.multicore import Scaling, Summary, Table

ROOT = Path(__file__).resolve().parents[2]


def mt_run(prog, args, cores, **kw):
    cfg = sp.Config.preset("ooo-medium", cores=cores, sim__multithreaded=True, **kw)
    sim = sp.Simulator(prog, cfg, args=[prog] + [str(a) for a in args])
    return sim.run(), sim.output


@pytest.fixture(scope="module")
def matmul4():
    return mt_run("par-matmul", [4, 16], 4, mem__noc__topology="mesh")


def test_cores_and_threads_tables(matmul4):
    st, out = matmul4
    assert out.endswith(" ok\n") and "matmul threads 4 n 16 checksum" in out
    cores = st.cores_table()
    assert isinstance(cores, Table) and [r.core for r in cores] == [0, 1, 2, 3]
    assert sum(r.insts for r in cores) == st.insts
    assert abs(sum(r.share for r in cores) - 1.0) < 1e-9
    assert all(0.0 <= r.l1d_miss_rate <= 1.0 for r in cores)
    assert sum(r.coherence_misses for r in cores) == st.coherence.coherence_misses
    assert sum(sum(r.context_insts) for r in cores) == st.insts
    threads = st.threads_table()
    assert [r.tid for r in threads] == [t.tid for t in st.threading.threads]
    assert len(threads) == 5 and sum(r.insts for r in threads) == st.insts
    # Every field of the engine's record is a column.
    assert set(st.threading.threads[0]) <= set(threads.columns)
    assert threads.column("tid")[0] == 1000


def test_tables_render_as_text_and_html(matmul4):
    st, _ = matmul4
    t = st.threads_table()
    text = str(t)
    assert text.splitlines()[0] == "threads" and "dispatches" in text
    html = t._repr_html_()
    assert html.startswith("<table") and "<th" in html and "1000" in html
    assert "<script" not in Table([{"name": "<script>"}])._repr_html_()
    assert str(Table([], "empty")) == "empty\n(no rows)"


def test_frames_with_pandas(matmul4):
    pd = pytest.importorskip("pandas")
    st, _ = matmul4
    df = st.cores_table(frame=True)
    assert isinstance(df, pd.DataFrame) and list(df["core"]) == [0, 1, 2, 3]
    assert st.threads_table(frame=True)["insts"].sum() == st.insts


def test_coherence_and_noc_summaries(matmul4):
    st, _ = matmul4
    c = st.coherence_summary()
    assert isinstance(c, Summary) and c.protocol == "mesi"
    assert c.coherence_mpki == pytest.approx(1000 * c.coherence_misses / st.insts)
    assert 0.0 <= c.false_sharing_fraction <= 1.0
    assert all(set(line) == {"line", "misses"} for line in c.false_sharing_lines)
    n = st.noc_summary(top=3)
    assert n.topology == "mesh" and n.avg_hops == pytest.approx(st.noc.hops / st.noc.messages)
    assert len(n.hot_links) <= 3 and n.hot_links == sorted(n.hot_links, key=lambda r: -r.flits)
    assert n.hot_links[0].flits == max(st.noc.link_flits)
    assert 0.0 < n.max_link_utilization <= 1.0
    assert "topology: mesh" in str(n) and "<table" in n._repr_html_()
    # The region of interest: the parallel phase.
    assert 0 < st.roi.begin_cycle < st.roi.end_cycle <= st.cycles


def test_single_threaded_runs_have_no_multicore_records():
    st = sp.run(ROOT / "examples/riscv/mlp.s", "ooo-small", sim__max_insts=2000)
    assert st.coherence_summary() is None and st.noc_summary() is None
    assert len(st.threads_table()) == 0 and len(st.cores_table()) == 1
    assert "roi" not in st


def test_per_thread_time_and_cores_become_columns():
    time = {"running": 20, "ready": 5, "preempted": 0, "futex": 4, "join": 2, "sleep": 1, "os": 3}
    thread = {
        "tid": 1,
        "insts": 10,
        "time": time,
        "history": [{"ctx": 0, "start": 0, "end": 5}, {"ctx": 3, "start": 9, "end": 20}, {"ctx": 1, "start": 25, "end": 30}],
        "context_cycles": [5, 10, 0, 0, 0, 7],
    }
    st = sp.Stats(
        sp.Record.wrap(
            {
                "insts": 30,
                "cores": [{"core": 0, "insts": 10}, {"core": 1, "insts": 20}],
                "threading": {"threads": [thread]},
            }
        )
    )
    row = st.threads_table()[0]
    assert row.cores == [0, 1] and row.share == pytest.approx(1 / 3) and row.ipc == pytest.approx(0.5)
    assert (row.blocked_cycles, row.futex_cycles, row.os_cycles, row.lifetime) == (7, 4, 3, 32)
    assert "ctx=0 start=0 end=5" in str(st.threads_table())


def test_threads_table_of_a_run_with_timeouts():
    st = sp.run(ROOT / "examples/bin/riscv/mt-pthreads", sp.Config.preset("ooo-small", cores=2, sim__multithreaded=True), args=["mt-pthreads", "2"])
    rows = st.threads_table()
    main = rows[0]
    assert main.tid == 1000 and main.futex_cycles > 0 and main.sleep_cycles == 0
    assert all(r.lifetime == sum(r.time[k] for k in ("running", "ready", "preempted", "futex", "join", "sleep")) for r in rows)
    assert sum(r.sleeps for r in rows) == 3 and any(r.sleep_cycles > 0 for r in rows)
    assert all(set(r.cores) <= {0, 1} for r in rows)


def test_sweep_cores_speedup_and_efficiency():
    res = sp.sweep_cores("par-matmul", cores=[1, 2, 4], args=["{n}", "24"])
    assert isinstance(res, Scaling) and [r.cores for r in res] == [1, 2, 4]
    assert all(r.roi_cycles and r.time == r.roi_cycles for r in res)
    assert res[0].speedup == 1.0 and res[0].karp_flatt is None
    for r in res:
        assert r.speedup == pytest.approx(res[0].time / r.time)
        assert r.efficiency == pytest.approx(r.speedup / r.cores)
        assert r.exit_code == 0 and r.output.endswith(" ok\n")
    assert res[2].speedup > 1.8
    checks = {re.search(r"checksum (\w+)", r.output).group(1) for r in res}
    assert len(checks) == 1
    fit = res.amdahl()
    assert 0.0 <= fit.serial_fraction < 0.5
    assert fit.predicted[0] == pytest.approx(1.0) and len(fit.predicted) == 3
    assert 0.0 <= fit.rms_error < 0.5
    # Karp-Flatt: the serial fraction each point implies.
    r = res[2]
    assert r.karp_flatt == pytest.approx((1 / r.speedup - 1 / 4) / (1 - 1 / 4))
    # Deterministic, and independent of the number of host threads.
    again = sp.sweep_cores("par-matmul", cores=[1, 2, 4], args=["{n}", "24"], jobs=1)
    assert [r.time for r in again] == [r.time for r in res]
    whole = sp.sweep_cores("par-matmul", cores=[1, 4], args=lambda n: [str(n), "24"], region="program")
    assert whole[1].time == whole[1].cycles and "whole program" in whole.title
    assert "output" not in str(res).splitlines()[1]


def test_sweep_cores_validates_its_arguments():
    with pytest.raises(ValueError):
        sp.sweep_cores("par-matmul", cores=[0])
    with pytest.raises(ValueError):
        sp.sweep_cores("par-matmul", cores=[1], region="everything")
    # mt-psum has no region-of-interest markers.
    with pytest.raises(ValueError, match="region of interest"):
        sp.sweep_cores("mt-psum", cores=[1, 2], args=["{n}", "2000"], region="roi")
    auto = sp.sweep_cores("mt-psum", cores=[1, 2], args=["{n}", "2000"])
    assert auto[1].roi_cycles is None and auto[1].time == auto[1].cycles


def test_run_suite_script(tmp_path):
    out = tmp_path / "suite.json"
    cmd = [sys.executable, str(ROOT / "examples/multicore/run_suite.py"), "--size", "test", "--cores", "1,2",
           "--programs", "matmul,locks-atomic,firsttouch-parallel", "--json", str(out)]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr
    for title in ("Speedup", "Parallel efficiency", "Coherence misses", "Interconnect messages"):
        assert title in p.stdout
    doc = json.loads(out.read_text())
    assert set(doc["results"]) == {"matmul", "locks-atomic", "firsttouch-parallel"}
    assert all(r["exit_code"] == 0 for rows in doc["results"].values() for r in rows)

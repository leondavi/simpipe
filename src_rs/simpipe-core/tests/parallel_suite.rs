//! The parallel benchmark suite (`examples/multicore/par_*.c`): every
//! program checks itself and prints a checksum that depends only on the
//! problem size, on RISC-V and x86-64 and for every thread count; runs are
//! deterministic; the region-of-interest markers give the parallel phase's
//! cycles; and each program shows the effect it was written for.

use simpipe_core::config::{preset, SimConfig};
use simpipe_core::sim::{Program, Simulation};
use simpipe_core::stats::SimStats;

fn bin(isa: &str, name: &str) -> Program {
    let p = format!("{}/../../examples/bin/{isa}/{name}", env!("CARGO_MANIFEST_DIR"));
    Program::from_file(&p).unwrap_or_else(|e| panic!("{p}: {e}"))
}

fn mt(name: &str, cores: u32) -> SimConfig {
    let mut c = preset(name).unwrap();
    c.cores = cores;
    c.sim.multithreaded = true;
    c
}

fn run(cfg: SimConfig, prog: &Program, args: &[&str]) -> (SimStats, String) {
    let mut argv = vec!["prog".to_string()];
    argv.extend(args.iter().map(|s| s.to_string()));
    let mut sim = Simulation::new(cfg, prog, &argv).unwrap();
    let st = sim.run().unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(st.stop_reason, "program exited");
    (st, sim.output())
}

/// The checksum of a result line `... checksum <hex> ok`.
fn checksum(out: &str) -> &str {
    let rest = out.trim_end().strip_suffix(" ok").unwrap_or_else(|| panic!("not ok: {out:?}"));
    rest.rsplit_once("checksum ").unwrap_or_else(|| panic!("no checksum: {out:?}")).1
}

fn roi(st: &SimStats) -> u64 {
    let r = st.roi.as_ref().expect("region of interest");
    assert!(r.begin_cycle < r.end_cycle && r.end_cycle <= st.cycles, "{r:?} in {} cycles", st.cycles);
    assert_eq!(r.cycles, r.end_cycle - r.begin_cycle);
    r.cycles
}

/// (program, arguments after the thread count, expected checksum).
const SUITE: [(&str, &[&str], &str); 12] = [
    ("par-matmul", &["16"], "c85bafdf71f79ae2"),
    ("par-histogram", &["1500", "atomic"], "f4a2f835ecc6504d"),
    ("par-histogram", &["1500", "private"], "f4a2f835ecc6504d"),
    ("par-stencil", &["16", "3"], "08d5a5e6480a36d9"),
    ("par-locks", &["300", "mutex"], "8007b7aaa41a4b4e"),
    ("par-locks", &["300", "spin"], "8007b7aaa41a4b4e"),
    ("par-locks", &["300", "atomic"], "8007b7aaa41a4b4e"),
    ("par-rwlock", &["200", "80"], "d0afa7eb863c8cca"),
    ("par-workqueue", &["40"], "8ba9d63f4741d5f6"),
    ("par-stream", &["2048", "1"], "ca001018108ac9be"),
    ("par-firsttouch", &["1024", "serial", "1"], "8d7ecf015d9c4e68"),
    ("par-firsttouch", &["1024", "parallel", "1"], "8d7ecf015d9c4e68"),
];

/// Every program prints `ok` and the same checksum on 1, 2 and 3 cores of
/// out-of-order and in-order models and on x86-64, with a region of
/// interest inside the run, and a second run repeats every count.
#[test]
fn suite_checksums_do_not_depend_on_threads_or_isa() {
    for (name, rest, want) in SUITE {
        for (isa, cfg, threads) in [
            ("riscv", mt("ooo-medium", 1), 1),
            ("riscv", mt("ooo-small", 2), 2),
            ("riscv", mt("inorder-dual", 3), 3),
            ("x86", mt("ooo-medium", 3), 3),
        ] {
            let t = threads.to_string();
            let mut args = vec![t.as_str()];
            args.extend_from_slice(rest);
            let label = format!("{name} {args:?} on {isa} {} x{}", cfg.name, cfg.cores);
            let prog = bin(isa, name);
            let (a, out) = run(cfg.clone(), &prog, &args);
            assert_eq!(a.exit_code, Some(0), "{label}: {out}");
            assert_eq!(checksum(&out), want, "{label}: {out}");
            roi(&a);
            if isa == "riscv" && threads == 2 {
                let (b, out2) = run(cfg, &prog, &args);
                assert_eq!(out, out2, "{label}");
                let strip = |s: &SimStats| {
                    let mut s = s.clone();
                    s.host_seconds = 0.0;
                    s.kips = 0.0;
                    s.to_json()
                };
                assert_eq!(strip(&a), strip(&b), "{label}: a second run differs");
            }
        }
    }
}

/// Wrong-path execution changes timing only: the programs print the same
/// checksums, on one context with time slices and on four cores.
#[test]
fn wrong_path_execution_keeps_the_results() {
    for (name, rest, want) in [SUITE[0], SUITE[7], SUITE[8]] {
        let prog = bin("riscv", name);
        for (cores, quantum) in [(1u32, 3000u64), (4, 0)] {
            let mut cfg = mt("ooo-medium", cores);
            cfg.ooo.wrong_path = true;
            cfg.sim.thread_quantum = quantum;
            let mut args = vec!["3"];
            args.extend_from_slice(rest);
            let (st, out) = run(cfg, &prog, &args);
            assert_eq!(checksum(&out), want, "{name} on {cores} cores: {out}");
            assert!(st.cores.iter().any(|c| c.wrong_path.episodes > 0), "{name}: no wrong-path episodes");
            roi(&st);
        }
    }
}

/// Row-partitioned matrix multiply: the parallel region speeds up nearly
/// linearly (B is shared read-only), more than the whole run does.
#[test]
fn matmul_region_scales_with_cores() {
    let prog = bin("riscv", "par-matmul");
    let runs: Vec<SimStats> =
        [1u32, 2, 4].iter().map(|&n| run(mt("ooo-medium", n), &prog, &[&n.to_string(), "32"]).0).collect();
    let r: Vec<u64> = runs.iter().map(roi).collect();
    let s2 = r[0] as f64 / r[1] as f64;
    let s4 = r[0] as f64 / r[2] as f64;
    assert!(s2 > 1.7 && s4 > 3.0, "region speedups {s2:.2} {s4:.2}: {r:?}");
    let whole4 = runs[0].cycles as f64 / runs[2].cycles as f64;
    assert!(whole4 < s4, "the serial set-up limits the whole run: {whole4:.2} vs {s4:.2}");
}

/// Private histograms merged once beat atomic adds on shared bins, whose
/// lines move between the cores on almost every update.
#[test]
fn private_histograms_beat_shared_atomics() {
    let prog = bin("riscv", "par-histogram");
    let (atomic, _) = run(mt("ooo-medium", 4), &prog, &["4", "4000", "atomic"]);
    let (private, _) = run(mt("ooo-medium", 4), &prog, &["4", "4000", "private"]);
    assert!(roi(&atomic) > 2 * roi(&private), "atomic {} vs private {}", roi(&atomic), roi(&private));
    let (ca, cp) = (atomic.coherence.as_ref().unwrap(), private.coherence.as_ref().unwrap());
    assert!(ca.coherence_misses > 10 * cp.coherence_misses.max(1), "{ca:?}\n{cp:?}");
}

/// One shared counter: an atomic add is cheaper than a lock around a
/// plain add, and the counts are exact.
#[test]
fn atomic_counter_beats_locks() {
    let prog = bin("riscv", "par-locks");
    let cycles: Vec<u64> = ["mutex", "spin", "atomic"]
        .iter()
        .map(|m| {
            let (st, out) = run(mt("ooo-medium", 4), &prog, &["4", "1000", m]);
            assert!(out.contains("counter 1000 checksum"), "{out}");
            roi(&st)
        })
        .collect();
    assert!(cycles[2] < cycles[0] && cycles[2] < cycles[1], "mutex, spin, atomic: {cycles:?}");
}

/// Data initialized by one thread is dirty in its core: the other cores'
/// first reads are cache-to-cache transfers. Initialized by its users, it
/// is already where it is used. An in-order core waits for every transfer;
/// an out-of-order core overlaps them until many cores pull from one owner.
#[test]
fn first_touch_decides_where_the_data_lives() {
    let prog = bin("riscv", "par-firsttouch");
    for (cfg, min_ratio) in [(mt("inorder-dual", 4), 1.4), (mt("ooo-medium", 4), 1.0)] {
        let (serial, _) = run(cfg.clone(), &prog, &["4", "8192", "serial", "1"]);
        let (parallel, _) = run(cfg.clone(), &prog, &["4", "8192", "parallel", "1"]);
        let (cs, cp) = (serial.coherence.as_ref().unwrap(), parallel.coherence.as_ref().unwrap());
        // 8192 x 8 bytes = 1024 lines, three quarters of them read by other cores.
        assert!(cs.c2c_transfers > 768, "{}: {cs:?}", cfg.name);
        assert!(cs.c2c_transfers > 3 * cp.c2c_transfers, "{}: serial {cs:?}\nparallel {cp:?}", cfg.name);
        let ratio = roi(&serial) as f64 / roi(&parallel) as f64;
        assert!(ratio > min_ratio, "{}: serial {} vs parallel {}", cfg.name, roi(&serial), roi(&parallel));
    }
}

/// The report's multicore section: the region of interest and one line
/// per core and thread; above eight cores the busiest rows and a summary,
/// unless every row is asked for.
#[test]
fn report_has_a_multicore_section() {
    let prog = bin("riscv", "par-matmul");
    let (st, _) = run(mt("ooo-medium", 4), &prog, &["4", "16"]);
    let rep = st.report();
    assert!(
        rep.contains("--- multicore: 4 cores x 1 hardware thread, 5 software threads (4 created) on 4 contexts"),
        "{rep}"
    );
    assert!(rep.contains("  region of interest: "), "{rep}");
    assert!(rep.contains("--- core 3 [ooo]"), "small runs keep the per-core blocks: {rep}");
    let (big, _) = run(mt("ooo-small", 12), &prog, &["12", "24"]);
    let rep = big.report();
    assert!(rep.contains("8 of 12 cores shown") && rep.contains("8 of 13 threads shown"), "{rep}");
    assert!(!rep.contains("--- core 11 [") && rep.contains("l1d x12"), "{rep}");
    let full = big.report_with(true);
    assert!(full.contains("--- core 11 [") && !full.contains("shown"), "{full}");
}

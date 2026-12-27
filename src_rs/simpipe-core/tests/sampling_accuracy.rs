//! SMARTS sampling against the full detailed run of the same program: the
//! kernel suite (`examples/riscv/kernels.c`, 35 million instructions, built
//! into `tests/data/kernels.riscv64` by `tests/data/build_elf.sh`), sampled
//! as in the guide (`--sample 10000:200000` on `ooo-medium`). The guide and
//! the README claim an IPC error within 0.2% for it; the full run's CPI must
//! also lie inside the confidence interval the sampled run reports.

use simpipe_core::config::preset;
use simpipe_core::sim::{Program, Simulation};

#[test]
fn smarts_sampling_of_the_kernel_suite_matches_the_full_run() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/kernels.riscv64");
    let prog = Program::from_file(path).unwrap();
    let argv = ["kernels".to_string()];
    let cfg = preset("ooo-medium").unwrap();
    let (full, sampled) = std::thread::scope(|s| {
        let full = s.spawn(|| Simulation::new(cfg.clone(), &prog, &argv).unwrap().run().unwrap());
        let mut c = cfg.clone();
        c.sim.sampling.unit_insts = 10_000;
        c.sim.sampling.interval_insts = 200_000;
        let sampled = Simulation::new(c, &prog, &argv).unwrap().run_sampled().unwrap();
        (full.join().unwrap(), sampled)
    });
    assert_eq!(full.exit_code, Some(0));
    assert_eq!(sampled.total_insts, full.insts, "the sampled run covers the whole program");
    assert!(sampled.units >= 150, "{} units", sampled.units);
    let ipc = sampled.ipc_estimate.expect("an estimate from enough units");
    let err = ipc / full.ipc - 1.0;
    assert!(
        err.abs() < 0.002,
        "sampled IPC {ipc:.4} vs full {:.4}: {:+.3}% (claimed within 0.2%)",
        full.ipc,
        err * 100.0
    );
    let full_cpi = full.cycles as f64 / full.insts as f64;
    let (cpi, ci) = (sampled.cpi_mean.unwrap(), sampled.cpi_ci95.unwrap());
    assert!((full_cpi - cpi).abs() <= ci, "full CPI {full_cpi:.4} outside the reported interval {cpi:.4} +- {ci:.4}");
}

/// Every planned unit is measured, whole, and the estimate holds the full
/// run's CPI within its confidence interval, for units shorter than one
/// simulation step (100 instructions) up to 10,000, with several detailed
/// warm-ups. The warm-up and the unit end at the exact cycle their last
/// instruction is counted: before, the unit started at the next 64-cycle
/// step and lost what committed in between (short units fell below half a
/// unit and were dropped: 7 of 39 kept with `100:5100` over 200,000
/// instructions of CoreMark on `ooo-medium`),
/// and it ended after the pipeline drained (in-order CPI 3% high with
/// 100-instruction units).
#[test]
fn every_unit_is_measured_whole_and_the_estimate_holds_the_full_run() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/bin/riscv/coremark");
    let prog = Program::from_file(path).unwrap();
    let argv = ["coremark".to_string()];
    const INSTS: u64 = 2_000_000;
    // (unit, detailed warm-up, interval).
    let plans: &[(u64, u64, u64)] =
        &[(100, 2000, 10_000), (100, 5000, 5_000), (1000, 5000, 20_000), (10_000, 5000, 100_000)];
    for name in ["ooo-medium", "ooo-large", "inorder-scalar"] {
        let mut cfg = preset(name).unwrap();
        cfg.sim.max_insts = INSTS;
        let full = Simulation::new(cfg.clone(), &prog, &argv).unwrap().run().unwrap();
        let cpi = full.cycles as f64 / full.insts as f64;
        // In-order cores without detailed warm-up are unbiased too.
        let no_warmup: &[(u64, u64, u64)] =
            if name == "inorder-scalar" { &[(100, 0, 1000), (1000, 0, 10_000)] } else { &[] };
        for &(unit, wu, interval) in plans.iter().chain(no_warmup) {
            let mut c = cfg.clone();
            c.sim.sampling.unit_insts = unit;
            c.sim.sampling.detail_warmup_insts = wu;
            c.sim.sampling.interval_insts = interval;
            let s = Simulation::new(c, &prog, &argv).unwrap().run_sampled().unwrap();
            let label = format!("{name} {unit}:{interval} warm-up {wu}");
            // 100:5000 runs as 100:5100 (the unit plus the warm-up), and
            // says so.
            let used = interval.max(unit + wu);
            assert_eq!((s.requested_interval_insts, s.interval_insts), (interval, used), "{label}");
            assert_eq!(s.adjustment().is_some(), used != interval, "{label}");
            // One unit per whole interval (the last 800 instructions with
            // 100:5100 are shorter than the warm-up and measure nothing).
            assert_eq!(s.units, INSTS / used, "{label}");
            let width = 2 * u64::from(cfg.ooo.commit_width.max(cfg.inorder.issue_width));
            for &(insts, cycles) in &s.unit_samples {
                assert!(insts <= unit && insts + width >= unit, "{label}: a unit measured {insts} instructions");
                assert!(cycles > 0, "{label}");
            }
            let (mean, ci) = (s.cpi_mean.unwrap(), s.cpi_ci95.unwrap());
            assert!(
                (mean - cpi).abs() <= ci,
                "{label}: estimated CPI {mean:.4} +- {ci:.4}, full run {cpi:.4} ({:+.2}%)",
                100.0 * (mean / cpi - 1.0)
            );
        }
    }
}

/// A unit or interval below its minimum is raised to it, and the statistics
/// and the report say so.
#[test]
fn a_raised_unit_or_interval_is_reported() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/bin/riscv/coremark");
    let prog = Program::from_file(path).unwrap();
    let mut c = preset("inorder-scalar").unwrap();
    c.sim.max_insts = 100_000;
    c.sim.sampling.unit_insts = 50;
    c.sim.sampling.interval_insts = 1000;
    let s = Simulation::new(c.clone(), &prog, &["coremark".to_string()]).unwrap().run_sampled().unwrap();
    assert_eq!((s.unit_insts, s.interval_insts), (100, 5100));
    assert_eq!((s.requested_unit_insts, s.requested_interval_insts), (50, 1000));
    let w = s.adjustment().expect("a warning");
    assert!(w.contains("unit 50 raised to 100") && w.contains("interval 1000 raised to 5100"), "{w}");
    assert!(s.report().contains(&w));
    let json: serde_json::Value = serde_json::from_str(&s.to_json()).unwrap();
    assert_eq!(json["requested_interval_insts"], 1000);
    // As given: no warning.
    c.sim.sampling.unit_insts = 1000;
    c.sim.sampling.interval_insts = 10_000;
    let s = Simulation::new(c, &prog, &["coremark".to_string()]).unwrap().run_sampled().unwrap();
    assert!(s.adjustment().is_none());
}

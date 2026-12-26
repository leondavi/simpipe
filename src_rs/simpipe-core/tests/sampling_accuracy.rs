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

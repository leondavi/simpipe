//! The bundled memory and loop-kernel benchmarks (`examples/benchmarks`,
//! built into `examples/bin/{riscv,x86}`). For each one, the small input
//! passes the program's own self-check on both ISAs and prints the same
//! checksum line on both, and on RISC-V `sim.roi_only` times only the kernel
//! between its region-of-interest markers while the program still runs to
//! its end.

use simpipe_core::config::preset;
use simpipe_core::sim::{Program, Simulation};
use simpipe_core::stats::SimStats;

const BIN: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/bin");

/// Simulates `isa/name args...` on `ooo-medium` (the CLI default) with the
/// given overrides: (statistics, program output).
fn run(isa: &str, name: &str, args: &[&str], set: &[(&str, &str)]) -> (SimStats, String) {
    let path = format!("{BIN}/{isa}/{name}");
    let prog = Program::from_file(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut cfg = preset("ooo-medium").unwrap();
    for (k, v) in set {
        cfg.set(k, v).unwrap();
    }
    let argv: Vec<String> = std::iter::once(name).chain(args.iter().copied()).map(String::from).collect();
    let mut sim = Simulation::new(cfg, &prog, &argv).unwrap();
    let st = sim.run().unwrap_or_else(|e| panic!("{path}: {e}"));
    (st, sim.output())
}

/// The full run on both ISAs and the region-of-interest run on RISC-V all
/// exit with 0 and print exactly `line`; the region is a proper part of the
/// program. Returns (full RISC-V run, RISC-V region of interest).
fn check(name: &str, line: &str) -> (SimStats, SimStats) {
    let want = format!("{line}\n");
    let (rv, out) = run("riscv", name, &[], &[]);
    assert_eq!(out, want, "riscv/{name} output");
    assert_eq!(rv.exit_code, Some(0), "riscv/{name} failed its self-check");
    let (x86, out) = run("x86", name, &[], &[]);
    assert_eq!(out, want, "x86/{name} output");
    assert_eq!(x86.exit_code, Some(0), "x86/{name} failed its self-check");
    let (roi, out) = run("riscv", name, &[], &[("sim.roi_only", "true")]);
    assert_eq!(out, want, "riscv/{name} output with sim.roi_only");
    assert_eq!(roi.exit_code, Some(0), "riscv/{name} with sim.roi_only");
    assert!(roi.insts > 0 && roi.insts < rv.insts, "riscv/{name}: {} timed of {}", roi.insts, rv.insts);
    (rv, roi)
}

#[test]
fn mem_stream() {
    check("mem-stream", "mem-stream small n=4096 reps=4 checksum=8e36dca700032667");
}

#[test]
fn mem_chase() {
    let (_, roi) = check("mem-chase", "mem-chase small footprint=256KiB nodes=4096 laps=4 checksum=73b12f0a82af82b1");
    // The region is 4 laps of 4096 dependent loads: a load, a decrement and
    // a branch per step on RV64GC.
    let steps = 4 * 4096;
    assert!(roi.insts >= 2 * steps && roi.insts <= 4 * steps + 100, "{} instructions for {steps} steps", roi.insts);
}

/// The time per step of the chase follows the footprint: a few cycles when
/// it fits in the L1 data cache, the memory latency far beyond the caches.
#[test]
fn mem_chase_latency_follows_the_footprint() {
    let roi = [("sim.roi_only", "true")];
    let (l1, out) = run("riscv", "mem-chase", &["8", "64"], &roi);
    assert_eq!(out, "mem-chase custom footprint=8KiB nodes=128 laps=64 checksum=7bb6e1d9241fea57\n");
    let (far, _) = run("riscv", "mem-chase", &["4096", "1"], &roi);
    assert_eq!((l1.exit_code, far.exit_code), (Some(0), Some(0)));
    let per_step = |st: &SimStats, steps: u64| st.cycles as f64 / steps as f64;
    let (near, distant) = (per_step(&l1, 64 * 128), per_step(&far, 65536));
    assert!(near < 10.0, "{near:.1} cycles per step at 8 KiB");
    assert!(distant > 10.0 * near, "{distant:.1} cycles per step at 4 MiB, {near:.1} at 8 KiB");
}

#[test]
fn mem_spmv() {
    check("mem-spmv", "mem-spmv small rows=2048 nnz=16645 iters=4 checksum=5d3295511ed26847");
}

#[test]
fn mem_bfs() {
    check("mem-bfs", "mem-bfs small vertices=4096 edges=16384 sources=2 reached=4096 checksum=929be34dc23e979b");
}

#[test]
fn loop_matmul() {
    check("loop-matmul", "loop-matmul small n=48 checksum=c548c5a326d9de16");
}

#[test]
fn loop_stencil2d() {
    check("loop-stencil2d", "loop-stencil2d small n=64 steps=5 checksum=afc3d1d8ddc1f67b");
}

#[test]
fn loop_lu() {
    check("loop-lu", "loop-lu small n=48 checksum=bb1d64b95ea9379f");
}

#[test]
fn loop_trisolv() {
    check("loop-trisolv", "loop-trisolv small n=128 rhs=8 checksum=e5362e5f37d0c34d");
}

/// An explicit `small` is the default; an unknown size is a usage error
/// (exit code 2, the usage on standard error) reported before any work.
#[test]
fn size_argument() {
    let (st, out) = run("x86", "loop-lu", &["small"], &[]);
    assert_eq!((st.exit_code, out.as_str()), (Some(0), "loop-lu small n=48 checksum=bb1d64b95ea9379f\n"));
    let (st, out) = run("riscv", "mem-spmv", &["large"], &[]);
    assert_eq!((st.exit_code, out.as_str()), (Some(2), "usage: mem-spmv [small|medium]\n"));
    assert!(st.insts < 20_000, "{} instructions for a usage error", st.insts);
}

//! The bundled self-checking benchmarks built into `examples/bin/{riscv,x86}`:
//! the memory and loop kernels (`examples/benchmarks`) and the Benchmarks
//! Game and MachSuite programs (`examples/third_party`). For each one, the
//! small input passes the program's own self-check on both ISAs and prints
//! the same checksum line on both (the line a native build prints too), and
//! on both ISAs `sim.roi_only` times only the kernel between its
//! region-of-interest markers while the program still runs to its end. Every
//! other bundled program with markers (Embench, Dhrystone) runs with
//! `sim.roi_only` on both ISAs too.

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

/// The full runs and the region-of-interest runs on both ISAs all exit with
/// 0 and print exactly `line`; the region is a proper part of the program.
/// Returns (full RISC-V run, RISC-V region of interest).
fn check(name: &str, line: &str) -> (SimStats, SimStats) {
    let want = format!("{line}\n");
    let mut rv_runs = None;
    for isa in ["riscv", "x86"] {
        let (full, out) = run(isa, name, &[], &[]);
        assert_eq!(out, want, "{isa}/{name} output");
        assert_eq!(full.exit_code, Some(0), "{isa}/{name} failed its self-check");
        let (roi, out) = run(isa, name, &[], &[("sim.roi_only", "true")]);
        assert_eq!(out, want, "{isa}/{name} output with sim.roi_only");
        assert_eq!(roi.exit_code, Some(0), "{isa}/{name} with sim.roi_only");
        assert!(roi.insts > 0 && roi.insts < full.insts, "{isa}/{name}: {} timed of {}", roi.insts, full.insts);
        rv_runs.get_or_insert((full, roi));
    }
    rv_runs.unwrap()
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

// The Benchmarks Game programs (examples/third_party/benchmarksgame).

#[test]
fn bg_nbody() {
    check("bg-nbody", "bg-nbody small steps=1000 energy=-0.169075164,-0.169087605 checksum=df710cce7594f4f5");
}

#[test]
fn bg_spectralnorm() {
    check("bg-spectralnorm", "bg-spectralnorm small n=64 norm=1.274209131 checksum=de95008baea206e2");
}

#[test]
fn bg_fannkuch() {
    check("bg-fannkuch", "bg-fannkuch small n=7 perms=5040 flips=16 sum=228 checksum=56e3dfcabd336181");
}

#[test]
fn bg_binarytrees() {
    check("bg-binarytrees", "bg-binarytrees small depth=7 nodes=8798 checksum=58a7a78a14dc9f31");
}

#[test]
fn bg_fasta() {
    check("bg-fasta", "bg-fasta small n=1000 bytes=10245 checksum=02f01b9e4cc650b8");
}

#[test]
fn bg_mandelbrot() {
    check("bg-mandelbrot", "bg-mandelbrot small size=64 workers=1 inside=1626 checksum=c95b0cf324adee20");
}

/// With `sim.multithreaded` the worker count defaults to the cores: four
/// workers on four cores paint the same image, and the parallel phase (the
/// region of interest) takes well under half the cycles it takes on one.
#[test]
fn bg_mandelbrot_threads() {
    let mt = [("sim.multithreaded", "true")];
    let (one, out) = run("riscv", "bg-mandelbrot", &[], &mt);
    assert_eq!(out, "bg-mandelbrot small size=64 workers=1 inside=1626 checksum=c95b0cf324adee20\n");
    let (four, out) = run("riscv", "bg-mandelbrot", &[], &[("sim.multithreaded", "true"), ("cores", "4")]);
    assert_eq!(out, "bg-mandelbrot small size=64 workers=4 inside=1626 checksum=c95b0cf324adee20\n");
    let (x86, out) = run("x86", "bg-mandelbrot", &["small", "3"], &[("sim.multithreaded", "true"), ("cores", "3")]);
    assert_eq!(out, "bg-mandelbrot small size=64 workers=3 inside=1626 checksum=c95b0cf324adee20\n");
    assert_eq!((one.exit_code, four.exit_code, x86.exit_code), (Some(0), Some(0), Some(0)));
    let roi = |st: &SimStats| st.roi.as_ref().expect("region of interest").cycles;
    assert!(roi(&four) * 2 < roi(&one), "{} cycles on 4 cores, {} on 1", roi(&four), roi(&one));
}

// The MachSuite kernels (examples/third_party/machsuite).

#[test]
fn mach_nw() {
    check("mach-nw", "mach-nw small length=256 score=183 aligned=271 matches=227 gaps=30 checksum=3a5b53603948683c");
}

#[test]
fn mach_kmp() {
    check("mach-kmp", "mach-kmp small text=65536 pattern=abaababa matches=95 checksum=ad99cc2a831fe049");
}

#[test]
fn mach_viterbi() {
    check("mach-viterbi", "mach-viterbi small states=64 observations=32 cost=2029/64 checksum=33283a5ac3c8714b");
}

#[test]
fn mach_radix() {
    check("mach-radix", "mach-radix small keys=2048 min=383556 max=2145815884 checksum=e4246c8dd67bb087");
}

#[test]
fn mach_knn() {
    check("mach-knn", "mach-knn small atoms=2744 neighbours=16 checksum=3b10b41a6237d647");
}

// Every bundled program with region-of-interest markers.

const EMBENCH: [&str; 17] = [
    "aha-mont64",
    "crc32",
    "edn",
    "huffbench",
    "matmult-int",
    "md5sum",
    "nettle-aes",
    "nettle-sha256",
    "nsichneu",
    "picojpeg",
    "qrduino",
    "sglib-combined",
    "slre",
    "statemate",
    "tarfind",
    "ud",
    "wikisort",
];

/// The Embench programs and Dhrystone carry markers on both ISAs: with
/// `sim.roi_only` each one reaches its region (a run that never does stops
/// with an error) and passes its self-check. The `mem-*`, `loop-*`, `bg-*` and
/// `mach-*` programs are checked the same way above, and every bundled
/// executable is in one of these groups or among the programs without
/// markers (CoreMark) or that run only multithreaded (`mt-*`, `par-*`,
/// `hetero_demo`), so a new one must be placed here.
#[test]
fn every_marked_program_runs_roi_only_on_both_isas() {
    let checked_above = |n: &str| ["mem-", "loop-", "bg-", "mach-"].iter().any(|p| n.starts_with(p));
    let unmarked = |n: &str| n == "coremark" || n == "hetero_demo" || n.starts_with("mt-") || n.starts_with("par-");
    let marked: Vec<String> =
        EMBENCH.iter().map(|b| format!("embench-{b}")).chain(std::iter::once("dhrystone".into())).collect();
    for isa in ["riscv", "x86"] {
        let mut names: Vec<String> = std::fs::read_dir(format!("{BIN}/{isa}"))
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        for name in &names {
            assert!(
                marked.contains(name) || checked_above(name) || unmarked(name),
                "{isa}/{name}: say whether it has region-of-interest markers"
            );
        }
        for name in &marked {
            assert!(names.contains(name), "{isa}/{name} is missing");
            let (roi, out) = run(isa, name, &[], &[("sim.roi_only", "true")]);
            assert_eq!(roi.exit_code, Some(0), "{isa}/{name} with sim.roi_only: {out}");
            assert_eq!(roi.stop_reason, "program exited", "{isa}/{name}");
            assert!(roi.insts > 0, "{isa}/{name}: nothing timed");
        }
    }
}

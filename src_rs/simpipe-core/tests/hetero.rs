//! Heterogeneous mode: a RISC-V program drives the GPU in one simulation
//! (examples/hetero/hetero_demo.c, prebuilt in examples/bin/riscv).

use simpipe_core::config::preset;
use simpipe_core::sim::{Program, Simulation};
use simpipe_core::stats::SimStats;

const DEMO: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/bin/riscv/hetero_demo");

fn run(gpu: &str, args: &[&str]) -> (SimStats, String) {
    let mut cfg = preset("ooo-small").unwrap();
    cfg.gpu.preset = gpu.into();
    let prog = Program::from_file(DEMO).unwrap();
    let args: Vec<String> = std::iter::once("hetero_demo").chain(args.iter().copied()).map(String::from).collect();
    let mut sim = Simulation::new(cfg, &prog, &args).unwrap();
    let st = sim.run().unwrap();
    (st, sim.output())
}

/// The `N cycles` value of an output line starting with `prefix`.
fn cycles(out: &str, prefix: &str) -> u64 {
    let l = out.lines().find(|l| l.starts_with(prefix)).unwrap_or_else(|| panic!("no `{prefix}` in:\n{out}"));
    l[prefix.len()..].trim().trim_end_matches(" cycles").parse().unwrap()
}

#[test]
fn gpu_results_are_correct_and_deterministic() {
    let (st, out) = run("edu-small", &[]);
    assert!(out.contains("all results correct"), "{out}");
    assert_eq!(st.exit_code, Some(0));
    let g = st.gpu.as_ref().expect("GPU statistics");
    assert_eq!(g.gpu, "edu-small");
    let names: Vec<&str> = g.kernels.iter().map(|k| k.kernel.as_str()).collect();
    assert_eq!(names.len(), 3);
    for k in ["vector_add", "reduce_shared", "stream_sum"] {
        assert!(names.contains(&k), "{names:?}");
    }
    assert_eq!(g.link.uploads, 4);
    assert_eq!(g.link.downloads, 3);
    // Every command ran after it was queued, and the run ended after them.
    for c in &g.commands {
        assert!(c.submit <= c.start && c.start <= c.end, "{c:?}");
        assert!(c.end <= st.cycles);
    }
    // Statistics survive a JSON round trip (floats may differ in the last digit).
    let back: SimStats = serde_json::from_str(&st.to_json()).unwrap();
    let bg = back.gpu.as_ref().unwrap();
    assert_eq!(bg.commands, g.commands);
    assert_eq!(
        bg.kernels.iter().map(|k| k.cycles).collect::<Vec<_>>(),
        g.kernels.iter().map(|k| k.cycles).collect::<Vec<_>>()
    );
    // The same run again: identical cycles and statistics.
    let (st2, out2) = run("edu-small", &[]);
    assert_eq!(out, out2);
    assert_eq!(st.cycles, st2.cycles);
    assert_eq!(st.gpu, st2.gpu);
    assert_eq!(st.dram, st2.dram);
}

#[test]
fn without_a_gpu_the_calls_fail_cleanly() {
    let (st, out) = run("", &[]);
    assert!(out.contains("no GPU attached"), "{out}");
    assert_eq!(st.exit_code, Some(0));
    assert!(st.gpu.is_none());
}

#[test]
fn cpu_and_gpu_contend_for_dram() {
    let (st, out) = run("edu-small", &["contend"]);
    assert!(out.contains("gpu result ok"), "{out}");
    assert!(out.contains("gpu still running after the loop: yes"), "{out}");
    let alone = cycles(&out, "cpu loop alone:");
    let shared = cycles(&out, "cpu loop with gpu:");
    assert!(shared as f64 > 1.1 * alone as f64, "the CPU loop slows down while the GPU streams: {alone} -> {shared}");
    // The GPU kernel's misses went to the CPU's DRAM.
    let k = &st.gpu.as_ref().unwrap().kernels[0];
    assert!(k.dram.reads > 0 && k.dram.reads <= st.dram.reads);
    // Its roofline uses that DRAM, not the GPU preset's.
    let cfg = preset("ooo-small").unwrap();
    let d = cfg.mem.dram.at_clock(cfg.freq_ghz);
    let peak = d.bytes_per_cycle * d.channels as f64;
    assert!(
        (k.roofline.peak_dram_bytes_per_cycle - peak).abs() < 1e-9,
        "{} vs {peak}",
        k.roofline.peak_dram_bytes_per_cycle
    );
    // A kernel on a DRAM shared with the CPU writes its lines back without
    // draining the CPU's queued writes.
    assert_eq!(k.l2_flush_cycles, 0);
}

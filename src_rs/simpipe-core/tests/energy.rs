//! The energy model on whole runs: totals add up, components follow the
//! work done, and configurations compare as first principles say they must.

use simpipe_core::config::{preset, SimConfig};
use simpipe_core::energy::{cpu_table, EnergyReport};
use simpipe_core::gpu::{self, Gpu};
use simpipe_core::sim::{Program, Simulation};
use simpipe_core::stats::SimStats;

fn looped(body: &str, iters: u32) -> String {
    format!(
        ".text\n_start:\n  li t6, {iters}\nloop:\n{body}\n  addi t6, t6, -1\n  bnez t6, loop\n  li a0, 0\n  li a7, 93\n  ecall\n"
    )
}

/// Independent integer operations: as much instruction-level parallelism as
/// any core can use.
fn ilp(iters: u32) -> String {
    let body: String = (0..12).map(|k| format!("  addi x{}, x{}, 1\n", 5 + k % 6, 5 + k % 6)).collect();
    looped(&body, iters)
}

fn run(cfg: SimConfig, src: &str) -> SimStats {
    let mut sim = Simulation::new(cfg, &Program::RiscvAsm(src.to_string()), &[]).unwrap();
    let st = sim.run().unwrap();
    assert_eq!(st.exit_code, Some(0), "{}", st.stop_reason);
    st
}

fn check_totals(e: &EnergyReport, insts: u64) {
    let d: f64 = e.components.iter().map(|c| c.dynamic_j).sum();
    let s: f64 = e.components.iter().map(|c| c.static_j).sum();
    assert!((e.dynamic_j - d).abs() <= 1e-12 * d && (e.static_j - s).abs() <= 1e-12 * s);
    assert!((e.total_j - d - s).abs() <= 1e-12 * e.total_j);
    assert!((e.avg_power_w * e.seconds - e.total_j).abs() <= 1e-9 * e.total_j);
    assert!((e.energy_per_inst_nj * insts as f64 * 1e-9 - e.total_j).abs() <= 1e-9 * e.total_j);
    assert!((e.edp_js - e.total_j * e.seconds).abs() <= 1e-12 * e.edp_js.max(1e-30));
    assert!(e.components.iter().all(|c| c.dynamic_j >= 0.0 && c.static_j >= 0.0));
    assert!(e.note.is_empty(), "{}", e.note);
}

#[test]
fn reports_add_up_on_every_preset() {
    let src = ilp(500);
    for (p, _) in simpipe_core::config::PRESETS {
        let st = run(preset(p).unwrap(), &src);
        check_totals(&st.energy, st.insts);
        assert!(st.energy.total_j > 0.0, "{p}");
        assert!((st.energy.seconds - st.sim_seconds).abs() < 1e-15, "{p}");
    }
}

/// An in-order core without branch prediction has no predictor: no
/// predictor energy, dynamic or static, and nothing else changes.
#[test]
fn no_predictor_energy_without_branch_prediction() {
    let src = looped("  addi a1, a1, 1\n  beqz a1, 1f\n1:\n", 300);
    let on = preset("inorder-scalar").unwrap();
    assert!(on.inorder.branch_prediction);
    let mut off = on.clone();
    off.inorder.branch_prediction = false;
    let (a, b) = (run(on, &src), run(off, &src));
    assert!(a.energy.of("bpred") > 0.0);
    assert!(b.energy.components.iter().all(|c| c.name != "bpred"), "no bpred component");
    check_totals(&b.energy, b.insts);
    let fetch = b.cores[0].activity.fetched as f64;
    assert!(fetch > 0.0 && b.energy.of("fetch") > 0.0);
}

/// Twice the iterations of a loop: about twice the dynamic energy of the
/// structures the loop exercises, and the same per-event costs.
#[test]
fn energy_follows_the_work_done() {
    let cfg = preset("ooo-medium").unwrap();
    let (a, b) = (run(cfg.clone(), &ilp(2000)), run(cfg, &ilp(4000)));
    for part in ["fetch", "decode", "rename", "rob", "iq", "regfile", "fu.alu"] {
        let r = b.energy.of(part) / a.energy.of(part);
        assert!((1.9..2.1).contains(&r), "{part}: x{r:.3}");
    }
    let epi = b.energy.energy_per_inst_nj / a.energy.energy_per_inst_nj;
    assert!((0.95..1.05).contains(&epi), "energy per instruction x{epi:.3}");
}

/// A core twice as wide, with a window twice as large, runs the same
/// program (CoreMark) a little faster but spends more energy per
/// instruction: every access to its larger, more ported structures costs
/// more, its clock tree is larger and it leaks more, and the program's
/// limited parallelism does not return that in time. Same memory hierarchy.
#[test]
fn a_wider_core_uses_more_energy_per_instruction() {
    let mut base = preset("ooo-medium").unwrap();
    base.sim.max_insts = 1_000_000;
    let mut wide = base.clone();
    let o = &mut wide.ooo;
    (o.fetch_width, o.rename_width, o.issue_width, o.commit_width) = (8, 8, 12, 8);
    (o.fetch_buffer, o.rob_size, o.iq_size, o.lq_size, o.sq_size) = (64, 384, 192, 128, 96);
    (o.int_phys_regs, o.fp_phys_regs, o.max_taken_per_cycle, o.fetch_block_bytes) = (360, 320, 2, 64);
    for p in o.fus.iter_mut().filter(|p| p.name == "alu") {
        p.count = 8;
    }
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/bin/riscv/coremark");
    let prog = Program::from_file(path).unwrap();
    let run = |cfg: SimConfig| Simulation::new(cfg, &prog, &["coremark".into()]).unwrap().run().unwrap();
    let (n, w) = (run(base), run(wide));
    assert_eq!(n.insts, w.insts);
    assert!(w.cycles < n.cycles, "the wide core is not faster: {} vs {}", w.cycles, n.cycles);
    let (en, ew) = (n.energy.energy_per_inst_nj, w.energy.energy_per_inst_nj);
    assert!(ew > en * 1.05, "energy per instruction {ew:.4} nJ (wide) vs {en:.4} nJ");
    // Higher power too: more energy in less time.
    assert!(w.energy.avg_power_w > n.energy.avg_power_w);
}

/// With every per-event energy zero, a run costs exactly its static power
/// times its time, whatever it did.
#[test]
fn without_dynamic_energy_a_run_costs_static_power_times_time() {
    let mut cfg = preset("ooo-medium").unwrap();
    cfg.energy.dynamic_scale = 0.0;
    let st = run(cfg.clone(), &ilp(1000));
    assert_eq!(st.energy.dynamic_j, 0.0);
    let t: std::collections::BTreeMap<String, f64> = cpu_table(&cfg).into_iter().map(|p| (p.name, p.value)).collect();
    let mw = t["core.static_mw"]
        + t["l1i.static_mw"]
        + t["l1d.static_mw"]
        + t["l2.static_mw"]
        + t["l3.static_mw"]
        + t["dram.static_mw"] * cfg.mem.dram.channels as f64;
    let want = mw * 1e-3 * st.sim_seconds;
    assert!((st.energy.static_j - want).abs() <= 1e-9 * want, "{} vs {want}", st.energy.static_j);
}

/// Configuration errors in the energy section are reported with their path.
#[test]
fn energy_settings_are_validated() {
    let mut cfg = preset("ooo-medium").unwrap();
    cfg.set("energy.overrides", r#"{"l2.acces_pj": 3}"#).unwrap();
    cfg.set("energy.static_scale", "-1").unwrap();
    let e = cfg.validate().unwrap_err().to_string();
    assert!(e.contains("unknown energy parameter `l2.acces_pj`, did you mean `l2.access_pj`?"), "{e}");
    assert!(e.contains("energy.static_scale must be"), "{e}");
    // The GPU clock (`clock_ghz`) is the one that turns its cycles into
    // seconds; there is no separate energy clock.
    let mut gcfg = gpu::preset("edu-small").unwrap();
    gcfg.clock_ghz = 0.0;
    assert!(gcfg.validate().unwrap_err().to_string().contains("clock_ghz"));
}

/// A GPU launch: totals add up, the ALU dominates a compute loop, and more
/// work costs more.
#[test]
fn gpu_launch_energy() {
    let k = Gpu::assemble(
        ".kernel spin\n    mov r1, 0\nLOOP:\n    add r1, r1, 1\n    mad.lo.u32 r2, r1, r1, r1\n    setp.lt.u32 p0, r1, 200\n    @p0 bra LOOP\n    exit\n",
    )
    .unwrap();
    let run = |grid: u32| {
        let mut dev = Gpu::from_preset("edu-small").unwrap();
        dev.launch(&k, [grid, 1, 1], [128, 1, 1], &[]).unwrap()
    };
    let (a, b) = (run(2), run(8));
    check_totals(&a.energy, a.warp_insts);
    assert!(a.energy.of("cu.alu") > a.energy.of("cu.sfu"));
    assert!(b.energy.dynamic_j > 3.0 * a.energy.dynamic_j);
}

/// Functional-unit energy of squashed work counts the micro-ops that
/// issued and were then squashed. Committed no-ops issue nowhere, so
/// `issued - committed` would hide one squashed micro-op per no-op: with
/// as many no-ops as squashed micro-ops it would charge nothing at all.
#[test]
fn squashed_micro_ops_that_issued_are_counted_exactly() {
    // An unpredictable branch (a linear congruential generator's bit)
    // around a block of no-ops (`pause`: `nop` itself is an `addi`).
    let nops: String = (0..6).map(|_| "  pause\n").collect();
    let body = format!(
        "  mul s2, s2, s3\n  addi s2, s2, 13\n  srli t0, s2, 33\n  andi t0, t0, 1\n  beqz t0, 1f\n  addi s4, s4, 3\n\
         {nops}1:\n  addi s6, s6, 1\n{nops}"
    );
    let src = looped(&body, 3000).replace("_start:\n", "_start:\n  li s2, 12345\n  li s3, 6364136223846793005\n");
    let mut cfg = preset("ooo-medium").unwrap();
    cfg.ooo.wrong_path = true;
    let st = run(cfg.clone(), &src);
    let c = &st.cores[0];
    let a = &c.activity;
    let nop = c.op_mix.get("nop").copied().unwrap_or(0);
    assert!(nop > 10_000, "{nop} no-ops");
    assert!(c.wrong_path.executed > 1000, "{:?}", c.wrong_path);
    // Every issue is a committed micro-op other than a no-op, or one that
    // was squashed after it issued.
    assert_eq!(a.issued, c.uops - nop + a.squashed_issued);
    assert!(a.squashed_issued >= c.wrong_path.executed);
    assert!(a.squashed_issued > a.issued.saturating_sub(c.uops));
    // The report charges them: more functional-unit energy than the
    // committed operations alone.
    let e = simpipe_core::energy::cpu_report(&cfg, &st);
    let mut none = st.clone();
    none.cores[0].activity.squashed_issued = 0;
    let e0 = simpipe_core::energy::cpu_report(&cfg, &none);
    assert!(e.of("fu") > e0.of("fu"), "{}", e.report());
}

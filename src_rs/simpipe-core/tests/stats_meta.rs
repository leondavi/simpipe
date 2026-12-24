//! Definitions of reported statistics and the self-describing `meta` block.

use simpipe_core::config::preset;
use simpipe_core::meta::{config_sha256, sha256_hex};
use simpipe_core::sim::{Program, Simulation};

fn example(rel: &str) -> String {
    let path = format!("{}/../../examples/{rel}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
}

/// A loop of `iters` iterations, each with one load striding by 64 bytes
/// through a buffer at 0x10000000 (L1D misses every iteration).
fn strided(iters: u32) -> String {
    format!(
        ".text\n_start:\n  li s0, 0x10000000\n  li t6, {iters}\nloop:\n  ld t0, 0(s0)\n  addi s0, s0, 64\n  \
         addi t6, t6, -1\n  bnez t6, loop\n  li a0, 0\n  li a7, 93\n  ecall\n"
    )
}

#[test]
fn meta_describes_the_run_and_is_deterministic() {
    let src = example("riscv/mlp.s");
    let mut cfg = preset("ooo-small").unwrap();
    cfg.sim.max_insts = 20_000;
    let run = || Simulation::new(cfg.clone(), &Program::RiscvAsm(src.clone()), &[]).unwrap().run().unwrap();
    let st = run();
    let m = &st.meta;
    assert_eq!(m.simpipe_version, simpipe_core::VERSION);
    assert_eq!(m.config, cfg);
    assert_eq!(m.config_sha256, config_sha256(&cfg));
    assert_eq!(m.config_sha256.len(), 64);
    assert_eq!(m.programs.len(), 1);
    assert_eq!(m.programs[0].kind, "riscv-asm");
    assert_eq!(m.programs[0].sha256, sha256_hex(src.as_bytes()));
    // Nothing host- or time-dependent: a second run has identical metadata.
    assert_eq!(run().meta, st.meta);
    // The JSON carries it; the flat key/value view (sweeps) does not.
    let v: serde_json::Value = serde_json::from_str(&st.to_json()).unwrap();
    assert_eq!(v["meta"]["config"]["name"], "ooo-small");
    assert!(st.flat().iter().all(|(k, _)| !k.starts_with("meta")));
    // A different configuration has a different digest.
    let mut other = cfg.clone();
    other.ooo.rob_size += 1;
    assert_ne!(config_sha256(&other), m.config_sha256);
}

#[test]
fn private_cache_mpki_is_per_instruction_of_its_own_core() {
    // Two cores running programs of very different lengths: MPKI of a
    // private cache must use its own core's instructions, not all cores'.
    let mut cfg = preset("ooo-medium").unwrap();
    cfg.cores = 2;
    let progs = [Program::RiscvAsm(strided(4000)), Program::RiscvAsm(strided(500))];
    let st = Simulation::new_multi(cfg, &progs, &[]).unwrap().run().unwrap();
    assert_ne!(st.cores[0].insts, st.cores[1].insts);
    for c in &st.caches {
        let own = match c.name.rsplit_once('.') {
            Some((_, k)) => st.cores[k.parse::<usize>().unwrap()].insts,
            None => st.insts, // shared
        };
        let want = c.stats.misses as f64 * 1000.0 / own as f64;
        assert!((c.mpki - want).abs() < 1e-9, "{}: mpki {} want {}", c.name, c.mpki, want);
    }
    // The level miss rate covers every core's L1D.
    let (acc, miss) = st
        .caches
        .iter()
        .filter(|c| c.name.starts_with("l1d."))
        .fold((0, 0), |a, c| (a.0 + c.stats.accesses, a.1 + c.stats.misses));
    assert_eq!(st.level_miss_rate("l1d"), Some(miss as f64 / acc as f64));
    assert_eq!(st.level_miss_rate("l4"), None);
    let mp: u64 = st.cores.iter().map(|c| c.bpred.mispredicts).sum();
    assert!((st.branch_mpki() - mp as f64 * 1000.0 / st.insts as f64).abs() < 1e-9);
}

#[test]
fn topdown_retiring_counts_only_committed_uops_at_a_cycle_limit() {
    let src = example("riscv/mlp.s");
    for model in ["ooo-medium", "inorder-dual"] {
        let mut cfg = preset(model).unwrap();
        cfg.sim.max_cycles = 20_011;
        let st = Simulation::new(cfg, &Program::RiscvAsm(src.clone()), &[]).unwrap().run().unwrap();
        assert_eq!(st.stop_reason, "max_cycles reached");
        let c = &st.cores[0];
        let td = &c.topdown;
        assert!(td.retiring <= c.uops, "{model}: retiring {} > committed uops {}", td.retiring, c.uops);
        assert_eq!(
            td.retiring + td.bad_speculation + td.frontend_bound + td.backend_memory + td.backend_core,
            td.slots,
            "{model}: top-down categories must add up to the slots"
        );
    }
}

#[test]
fn sampled_results_report_their_detailed_warmup() {
    let src = example("riscv/mlp.s");
    let mut cfg = preset("inorder-scalar").unwrap();
    assert_eq!(cfg.sim.sampling.detail_warmup_insts, 5000);
    cfg.sim.sampling.unit_insts = 1000;
    cfg.sim.sampling.detail_warmup_insts = 0;
    cfg.sim.sampling.interval_insts = 20_000;
    let st = Simulation::new(cfg, &Program::RiscvAsm(src), &[]).unwrap().run_sampled().unwrap();
    assert_eq!(st.detail_warmup_insts, 0);
    assert!(st.report().contains("warning"), "a sampled run without detailed warm-up must warn about its bias");
}

#[test]
fn all_cores_combines_every_core_consistently() {
    let mut cfg = preset("ooo-medium").unwrap();
    cfg.cores = 3;
    let progs = [Program::RiscvAsm(strided(3000)), Program::RiscvAsm(strided(700)), Program::RiscvAsm(strided(1500))];
    let st = Simulation::new_multi(cfg, &progs, &[]).unwrap().run().unwrap();
    let all = st.all_cores();
    let sum = |f: &dyn Fn(&simpipe_core::stats::CoreStats) -> u64| st.cores.iter().map(f).sum::<u64>();
    assert_eq!(all.insts, st.insts);
    assert_eq!(all.cycles, sum(&|c| c.cycles));
    assert_eq!(all.bpred.branches, sum(&|c| c.bpred.branches));
    assert_eq!(all.topdown.slots, sum(&|c| c.topdown.slots));
    assert_eq!(all.stalls.fetch_empty, sum(&|c| c.stalls.fetch_empty));
    assert_eq!(all.loads, sum(&|c| c.loads));
    assert_eq!(all.threads.len(), 3);
    assert_eq!(all.ipc, st.ipc);
    assert!((all.cpi - st.cycles as f64 / st.insts as f64).abs() < 1e-12);
    assert!((all.branch_mpki - st.branch_mpki()).abs() < 1e-12);
    let lat: f64 = st.cores.iter().map(|c| c.avg_load_latency * c.loads as f64).sum::<f64>() / all.loads as f64;
    assert!((all.avg_load_latency - lat).abs() < 1e-9);
    // One core: the core itself.
    let one = Simulation::new(preset("ooo-small").unwrap(), &progs[1], &[]).unwrap().run().unwrap();
    assert_eq!(one.all_cores(), one.cores[0]);
}

#[test]
fn roi_only_requires_a_region_of_interest_marker() {
    let mut cfg = preset("ooo-small").unwrap();
    cfg.sim.roi_only = true;
    // No marker: an error instead of a silent empty result.
    let err = Simulation::new(cfg.clone(), &Program::RiscvAsm(strided(100)), &[]).err().expect("must fail");
    assert!(err.to_string().contains("region-of-interest"), "{err}");
    // A marked region of 50 iterations (4 instructions each) inside 300.
    let src = ".text\n_start:\n  li s0, 0x10000000\n  li t6, 300\nloop:\n  li t5, 250\n  bne t6, t5, 1f\n  \
               li a0, 1\n  li a7, 0x5150\n  ecall\n1:\n  li t5, 200\n  bne t6, t5, 2f\n  li a0, 0\n  li a7, 0x5150\n  \
               ecall\n2:\n  ld t0, 0(s0)\n  addi s0, s0, 64\n  addi t6, t6, -1\n  bnez t6, loop\n  li a0, 0\n  \
               li a7, 93\n  ecall\n";
    let st = Simulation::new(cfg, &Program::RiscvAsm(src.into()), &[]).unwrap().run().unwrap();
    assert!(st.insts > 50 * 4 && st.insts < 50 * 10, "only the region is timed: {} instructions", st.insts);
}

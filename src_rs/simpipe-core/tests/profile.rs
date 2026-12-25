//! Per-PC profiles and top-down level 2: closed-form counts on small
//! programs, and conservation laws (the per-PC counters add up to the core
//! totals) on the bundled benchmarks.

use simpipe_core::config::{preset, SimConfig};
use simpipe_core::mem::Prefetcher;
use simpipe_core::sim::{Program, Simulation};
use simpipe_core::stats::{PcProfile, SimStats};

fn run(cfg: SimConfig, prog: &Program) -> SimStats {
    Simulation::new(cfg, prog, &["prog".to_string()]).unwrap().run().unwrap()
}

fn profiled(model: &str) -> SimConfig {
    let mut cfg = preset(model).unwrap();
    cfg.sim.profile = true;
    cfg
}

fn no_prefetch(cfg: &mut SimConfig) {
    cfg.mem.l1d.prefetcher = Prefetcher::None;
    for c in [cfg.mem.l2.as_mut(), cfg.mem.l3.as_mut()].into_iter().flatten() {
        c.prefetcher = Prefetcher::None;
    }
}

/// 2000 independent loads, each to a new 4 KiB page: with no prefetcher,
/// every one misses in every cache level, and nothing else touches the L1D.
const STRIDED_LOADS: &str = "
    .text
_start:
    li   s0, 0x40000000
    li   s1, 4096
    li   t6, 2000
loop:
    ld   t0, 0(s0)
    add  s0, s0, s1
    addi t6, t6, -1
    bnez t6, loop
    li   a0, 0
    li   a7, 93
    ecall
";

fn entry(st: &SimStats, pc: u64) -> &PcProfile {
    st.profile.iter().find(|p| p.pc == pc).unwrap_or_else(|| panic!("no profile entry for {pc:#x}"))
}

#[test]
fn every_load_miss_is_charged_to_its_pc() {
    let prog = Program::RiscvAsm(STRIDED_LOADS.into());
    for model in ["ooo-medium", "inorder-dual"] {
        let mut cfg = profiled(model);
        no_prefetch(&mut cfg);
        let st = run(cfg, &prog);
        // `li s0, 0x40000000` is one lui; `li s1, 4096` and `li t6, 2000` one
        // instruction each: the load is the fourth instruction.
        let ld = entry(&st, 0x1000c);
        assert_eq!((ld.count, ld.loads), (2000, 2000), "{model}");
        let l3 = if preset(model).unwrap().mem.l3.is_some() { 2000 } else { 0 };
        assert_eq!((ld.l1d_misses, ld.l2_misses, ld.l3_misses), (2000, 2000, l3), "{model}");
        let l1d = st.caches.iter().find(|c| c.name == "l1d").unwrap();
        assert_eq!(l1d.stats.misses, 2000, "{model}: the only L1D misses");
        let dram_lat = st.cores[0].avg_load_latency;
        assert!((ld.avg_load_latency - dram_lat).abs() < 1e-9, "{model}: the only load");
        assert!(ld.avg_load_latency > 50.0, "{model}: {}", ld.avg_load_latency);
        let bnez = entry(&st, 0x10018);
        assert_eq!(bnez.mispredicts, st.cores[0].bpred.mispredicts, "{model}");
        if model == "ooo-medium" {
            // Its head-of-window stalls, and the memory-bound slots, are
            // waits for memory.
            assert!(ld.stall_dram * 10 > ld.stall_cycles * 9, "{ld:?}");
            let td = &st.cores[0].topdown;
            assert!(td.memory_dram * 10 > td.backend_memory * 9, "{td:?}");
        }
    }
}

/// The per-PC counters add up to the core's totals.
fn check_conservation(st: &SimStats, what: &str, ooo: bool) {
    let c = &st.cores[0];
    let sum = |f: &dyn Fn(&PcProfile) -> u64| st.profile.iter().map(f).sum::<u64>();
    assert_eq!(sum(&|p| p.count), st.insts, "{what}: commits");
    assert_eq!(sum(&|p| p.loads), c.loads, "{what}: loads");
    assert_eq!(sum(&|p| p.mispredicts), c.bpred.mispredicts, "{what}: mispredictions");
    for p in &st.profile {
        assert!(p.l1d_misses >= p.l2_misses && p.l2_misses >= p.l3_misses, "{what}: {p:?}");
        let parts = p.stall_l1 + p.stall_l2 + p.stall_l3 + p.stall_dram + p.stall_store + p.stall_core;
        assert_eq!(parts, p.stall_cycles, "{what}: {p:?}");
    }
    if !ooo {
        // At most one head per thread is charged per cycle, and a cycle is
        // either a stall or bad speculation for it.
        let threads = c.threads.len().max(1) as u64;
        let charged = sum(&|p| p.stall_cycles + p.bad_spec_cycles);
        assert!(charged <= st.cycles * threads, "{what}: {charged} > {} x {threads}", st.cycles);
    }
    let td = &c.topdown;
    assert_eq!(
        td.memory_l1 + td.memory_l2 + td.memory_l3 + td.memory_dram + td.memory_store,
        td.backend_memory,
        "{what}"
    );
    assert_eq!(td.frontend_latency + td.frontend_bandwidth, td.frontend_bound, "{what}");
    if ooo {
        // Recovery cycles are charged to the instruction that caused them.
        assert_eq!(sum(&|p| p.bad_spec_cycles), c.stalls.mispredict_recovery, "{what}: bad speculation");
        // L1D misses of committed loads and stores never exceed the cache's.
        let l1d: u64 = st.caches.iter().filter(|x| x.name == "l1d").map(|x| x.stats.misses).sum();
        assert!(sum(&|p| p.l1d_misses) <= l1d, "{what}");
    }
}

#[test]
fn profiles_add_up_to_the_core_totals() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples");
    for prog in ["bin/riscv/dhrystone", "bin/x86/dhrystone", "riscv/branchy.s", "riscv/store_forward.s"] {
        let path = format!("{root}/{prog}");
        let p = Program::from_file(&path).unwrap();
        for wrong_path in [false, true] {
            let mut cfg = profiled("ooo-medium");
            cfg.ooo.wrong_path = wrong_path;
            check_conservation(&run(cfg, &p), &format!("{prog} wrong_path={wrong_path}"), true);
        }
        check_conservation(&run(profiled("inorder-dual"), &p), &format!("{prog} in-order"), false);
    }
}

#[test]
fn profiling_does_not_change_timing() {
    let p = Program::from_file(concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/bin/riscv/dhrystone")).unwrap();
    for model in ["ooo-medium", "inorder-dual"] {
        let a = run(preset(model).unwrap(), &p);
        let b = run(profiled(model), &p);
        assert_eq!((a.cycles, &a.cores[0].topdown), (b.cycles, &b.cores[0].topdown), "{model}");
    }
}

#[test]
fn profile_sorts_by_any_column() {
    let mut cfg = profiled("ooo-medium");
    no_prefetch(&mut cfg);
    let mut prof = run(cfg, &Program::RiscvAsm(STRIDED_LOADS.into())).profile;
    for key in PcProfile::SORT_KEYS {
        PcProfile::sort_by(&mut prof, key).unwrap();
        let k: Vec<f64> = prof.iter().map(|p| p.sort_key(key).unwrap()).collect();
        assert!(k.windows(2).all(|w| w[0] >= w[1]), "{key}");
    }
    PcProfile::sort_by(&mut prof, "misses").unwrap();
    assert_eq!(prof[0].pc, 0x1000c);
    PcProfile::sort_by(&mut prof, "mispredicts").unwrap();
    assert_eq!(prof[0].pc, 0x10018);
    let e = PcProfile::sort_by(&mut prof, "nope").unwrap_err();
    assert!(e.contains("misses") && e.contains("nope"), "{e}");
}

/// With coherent caches and an L3 sliced over a ring, a miss is served by
/// the line's home slice, not by a fixed next level: every strided load
/// still counts as an L1D, L2 and L3 miss, and the memory-bound slots are
/// still charged to DRAM.
#[test]
fn misses_are_attributed_through_l3_slices() {
    let mut cfg = profiled("ooo-medium");
    no_prefetch(&mut cfg);
    cfg.cores = 2;
    cfg.sim.multithreaded = true;
    cfg.mem.noc.topology = simpipe_core::mem::noc::Topology::Ring;
    let st = run(cfg, &Program::RiscvAsm(STRIDED_LOADS.into()));
    let slices = st.caches.iter().filter(|c| c.name.starts_with("l3.")).count();
    assert!(slices >= 2, "{:?}", st.caches.iter().map(|c| &c.name).collect::<Vec<_>>());
    let ld = entry(&st, 0x1000c);
    assert_eq!((ld.loads, ld.l1d_misses, ld.l2_misses, ld.l3_misses), (2000, 2000, 2000, 2000));
    let td = &st.cores[0].topdown;
    assert!(td.memory_dram * 10 > td.backend_memory * 9, "{td:?}");
}

/// In-order cores charge a cycle to the head of a thread's queue only when
/// it is fetched and cannot issue, by cause: the consumer of a load that
/// misses everywhere waits for memory, not for its place in the queue.
#[test]
fn inorder_stalls_are_charged_to_the_waiting_head() {
    let src = "
    .text
_start:
    li   s0, 0x40000000
    li   s1, 4096
    li   t6, 2000
loop:
    ld   t0, 0(s0)
    add  t1, t1, t0
    add  s0, s0, s1
    addi t6, t6, -1
    bnez t6, loop
    li   a0, 0
    li   a7, 93
    ecall
";
    for model in ["inorder-scalar", "inorder-dual"] {
        let mut cfg = profiled(model);
        no_prefetch(&mut cfg);
        let st = run(cfg, &Program::RiscvAsm(src.into()));
        let add = entry(&st, 0x10010);
        let total: u64 = st.profile.iter().map(|p| p.stall_cycles).sum();
        assert!(total <= st.cycles, "{model}: {total} > {}", st.cycles);
        assert!(add.stall_dram * 10 > add.stall_cycles * 9, "{model}: {add:?}");
        // Nearly every cycle is the consumer's wait for memory.
        assert!(add.stall_cycles * 10 > st.cycles * 8, "{model}: {add:?} of {}", st.cycles);
        // The loop branch is predicted after warm-up; its few recoveries are
        // charged to it.
        let bnez = entry(&st, 0x1001c);
        assert_eq!(st.profile.iter().map(|p| p.bad_spec_cycles).sum::<u64>(), bnez.bad_spec_cycles, "{model}");
        assert!(bnez.bad_spec_cycles > 0, "{model}");
    }
}

/// Threads of one program on several cores run the same code: the profile
/// has one entry per PC (it listed one per core, and a view keyed by PC
/// kept only one of them), with every counter summed over the cores and
/// the mean load latency weighted by each core's loads.
#[test]
fn multicore_profiles_have_one_entry_per_pc() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/bin/riscv/mt-psum");
    let p = Program::from_file(path).unwrap();
    for model in ["ooo-small", "inorder-dual"] {
        let mut cfg = profiled(model);
        cfg.cores = 4;
        cfg.sim.multithreaded = true;
        let argv: Vec<String> = ["mt-psum", "4", "4000"].iter().map(|s| s.to_string()).collect();
        let mut sim = Simulation::new(cfg, &p, &argv).unwrap();
        let st = sim.run().unwrap();
        assert!(sim.output().ends_with("ok\n"), "{}", sim.output());
        let mut pcs: Vec<u64> = st.profile.iter().map(|e| e.pc).collect();
        let n = pcs.len();
        pcs.sort_unstable();
        pcs.dedup();
        assert_eq!(pcs.len(), n, "{model}: duplicate PCs");
        // Totals over the cores: every committed instruction and load.
        assert_eq!(st.profile.iter().map(|e| e.count).sum::<u64>(), st.insts, "{model}");
        let loads: u64 = st.cores.iter().map(|c| c.loads).sum();
        assert_eq!(st.profile.iter().map(|e| e.loads).sum::<u64>(), loads, "{model}");
        // Several cores ran the summing loop.
        assert!(st.cores.iter().filter(|c| c.insts > 10_000).count() >= 3, "{model}");
        for e in &st.profile {
            let parts = e.stall_l1 + e.stall_l2 + e.stall_l3 + e.stall_dram + e.stall_store + e.stall_core;
            assert_eq!(parts, e.stall_cycles, "{model}: {e:?}");
            assert!(e.loads > 0 || e.avg_load_latency == 0.0, "{model}: {e:?}");
        }
    }
}

#[test]
fn merging_profiles_weights_the_load_latency_by_loads() {
    let e = |pc, count, loads, lat: f64, store| PcProfile {
        pc,
        count,
        loads,
        avg_load_latency: lat,
        stall_cycles: store,
        stall_store: store,
        ..PcProfile::default()
    };
    let m = PcProfile::merge_by_pc(vec![e(0x20, 5, 0, 0.0, 0), e(0x10, 10, 10, 4.0, 3), e(0x10, 30, 30, 8.0, 1)]);
    assert_eq!(m.len(), 2);
    assert_eq!((m[0].pc, m[0].count, m[0].loads, m[0].avg_load_latency), (0x10, 40, 40, 7.0));
    assert_eq!((m[0].stall_cycles, m[0].stall_store), (4, 4));
    assert_eq!(m[1], e(0x20, 5, 0, 0.0, 0));
}

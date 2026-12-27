//! Structure activity counters (`CoreStats::activity`, cache MSHR occupancy,
//! per-SM GPU activity): consistency with the existing statistics and
//! analytic expectations on microbenchmarks whose utilization is known.

use simpipe_core::config::{preset, SimConfig};
use simpipe_core::gpu::{self, Gpu};
use simpipe_core::sim::{Program, Simulation};
use simpipe_core::stats::{CoreStats, SimStats};

fn looped(body: &str, iters: u32) -> String {
    format!(
        ".text\n_start:\n  li t6, {iters}\nloop:\n{body}\n  addi t6, t6, -1\n  bnez t6, loop\n  li a0, 0\n  li a7, 93\n  ecall\n"
    )
}

fn repeat(lines: &[&str], n: usize) -> String {
    (0..n).flat_map(|_| lines.iter().map(|l| format!("  {l}\n"))).collect()
}

fn run(cfg: SimConfig, src: &str) -> SimStats {
    let mut sim = Simulation::new(cfg, &Program::RiscvAsm(src.to_string()), &[]).unwrap();
    let st = sim.run().unwrap();
    assert_eq!(st.exit_code, Some(0), "{}", st.stop_reason);
    st
}

fn pools<'a>(cfg: &'a SimConfig, c: &CoreStats) -> &'a [simpipe_core::config::FuPool] {
    if c.model == "ooo" {
        &cfg.ooo.fus
    } else {
        &cfg.inorder.fus
    }
}

/// Busy fraction of all units of pool `name`.
fn pool_util(cfg: &SimConfig, c: &CoreStats, name: &str) -> f64 {
    let fus = pools(cfg, c);
    let i = fus.iter().position(|p| p.name == name).unwrap();
    let busy: u64 = c.activity.fu_unit_busy[i].iter().sum();
    busy as f64 / (c.cycles as f64 * fus[i].count as f64)
}

/// Invariants every run satisfies, whatever the program and core.
fn check_invariants(cfg: &SimConfig, st: &SimStats) {
    for c in &st.cores {
        let a = &c.activity;
        // Every simulated cycle (skipped idle ones included) lands in exactly
        // one bucket of each histogram.
        for (name, h) in [("fetch", &a.fetch_hist), ("issue", &a.issue_hist)] {
            assert_eq!(h.iter().sum::<u64>(), c.cycles, "{name} histogram of core {}", c.core);
        }
        let weighted = |h: &[u64]| h.iter().enumerate().map(|(i, n)| i as u64 * n).sum::<u64>();
        if c.model == "ooo" {
            assert_eq!(a.rename_hist.iter().sum::<u64>(), c.cycles);
            assert_eq!(a.commit_hist.iter().sum::<u64>(), c.cycles);
            // Weighted by lane count, the histograms give the totals.
            assert_eq!(weighted(&a.issue_hist), a.issued);
            assert_eq!(weighted(&a.commit_hist), c.uops);
            assert!(a.renamed + a.fused >= c.uops && a.issued >= c.uops && a.fetched >= c.uops);
            // The existing mean occupancies are the same sums over cycles.
            let mean = a.rob_occ as f64 / c.cycles as f64;
            assert!((mean - c.avg_rob_occupancy).abs() < 1e-9);
            assert!(a.rob_occ <= c.cycles * cfg.ooo.rob_size as u64);
            assert!(a.lq_occ <= c.cycles * cfg.ooo.lq_size as u64);
            assert!(a.sq_occ <= c.cycles * cfg.ooo.sq_size as u64);
            assert!(a.store_buffer_occ <= c.cycles * cfg.ooo.store_buffer as u64);
            let fb = cfg.ooo.fetch_buffer as u64 * cfg.ooo.threads.max(1) as u64;
            assert!(a.fetch_queue_occ <= c.cycles * fb, "fetch buffer over capacity");
        } else {
            assert_eq!(a.issued, c.uops, "in-order cores issue each micro-op once");
            assert_eq!(weighted(&a.issue_hist), a.issued);
        }
        // Per-unit busy cycles add up to the pool busy cycles already reported.
        let fus = pools(cfg, c);
        assert_eq!(a.fu_unit_busy.len(), fus.len());
        for (p, units) in fus.iter().zip(&a.fu_unit_busy) {
            assert_eq!(units.len(), p.count.max(1) as usize);
            assert_eq!(units.iter().sum::<u64>(), c.fu_busy[&p.name], "pool {}", p.name);
            // A blocking unit may still be busy past the last cycle by at
            // most one operation.
            assert!(units.iter().all(|&u| u <= c.cycles + 64), "pool {}: a unit busier than the run", p.name);
        }
    }
}

#[test]
fn an_alu_bound_loop_saturates_the_alu_pool() {
    // Independent adds over 8 registers: the 4 ALUs of ooo-medium are the
    // bottleneck (rename is 4 wide too, and the loop branch also needs an ALU).
    let regs = ["a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7"];
    let body: Vec<String> = regs.iter().map(|r| format!("addi {r}, {r}, 1")).collect();
    let body: Vec<&str> = body.iter().map(|s| s.as_str()).collect();
    let mut cfg = preset("ooo-medium").unwrap();
    cfg.mem.perfect = true;
    let st = run(cfg.clone(), &looped(&repeat(&body, 8), 3000));
    check_invariants(&cfg, &st);
    let c = &st.cores[0];
    let alu = pool_util(&cfg, c, "alu");
    assert!(alu > 0.9, "ALU pool utilization {alu}");
    assert!(pool_util(&cfg, c, "mul") == 0.0 && pool_util(&cfg, c, "load") < 0.01);
    // The rename lanes are full most cycles.
    let a = &c.activity;
    let full = *a.rename_hist.last().unwrap() as f64 / c.cycles as f64;
    assert!(full > 0.85, "rename full {full}");
    // Units are picked lowest first, so the first ALU is the busiest.
    let i = cfg.ooo.fus.iter().position(|p| p.name == "alu").unwrap();
    let u = &a.fu_unit_busy[i];
    assert!(u.windows(2).all(|w| w[0] >= w[1]), "{u:?}");
}

#[test]
fn a_memory_bound_phase_leaves_the_alus_idle_and_holds_an_mshr() {
    // A chain of dependent loads that all miss to DRAM.
    let src = r#"
.text
_start:
    li s0, 0x40000000
    li s1, 0x3ffffc0
    li s2, 6364136223846793005
    li s3, 1442695040888963407
    li a0, 12345
    li t6, 400
1:  mul a0, a0, s2
    add a0, a0, s3
    srli t0, a0, 20
    and t0, t0, s1
    add t0, t0, s0
    ld t1, 0(t0)
    add a0, a0, t1
    addi t6, t6, -1
    bnez t6, 1b
    li a0, 0
    li a7, 93
    ecall
"#;
    for p in ["ooo-medium", "inorder-dual"] {
        let cfg = preset(p).unwrap();
        let st = run(cfg.clone(), src);
        check_invariants(&cfg, &st);
        let c = &st.cores[0];
        let alu = pool_util(&cfg, c, "alu");
        assert!(alu < 0.05, "{p}: ALU utilization {alu} while waiting on DRAM");
        let l1d = st.caches.iter().find(|c| c.name == "l1d").unwrap();
        // About one miss in flight at a time: an MSHR is held for most of the
        // run, but only one of them.
        let held = l1d.stats.mshr_busy_cycles as f64 / st.cycles as f64;
        assert!(held > 0.5 && held < 2.5, "{p}: mean MSHRs held {held}");
        assert!(st.dram.bus_busy_cycles > 0);
    }
}

#[test]
fn invariants_hold_across_presets_and_multicore() {
    let src = looped(&repeat(&["ld a1, 0(sp)", "sd a1, 8(sp)", "mul a2, a2, a1", "addi a3, a3, 1"], 4), 500);
    for p in ["ooo-small", "ooo-medium", "ooo-large", "inorder-scalar", "inorder-dual", "simpipe-mt"] {
        let cfg = preset(p).unwrap();
        check_invariants(&cfg, &run(cfg.clone(), &src));
    }
    let mut cfg = preset("ooo-small").unwrap();
    cfg.cores = 3;
    let st = run(cfg.clone(), &src);
    check_invariants(&cfg, &st);
    // The chip-wide record merges the activity element-wise.
    let all = st.all_cores();
    let fetched: u64 = st.cores.iter().map(|c| c.activity.fetched).sum();
    assert_eq!(all.activity.fetched, fetched);
    assert_eq!(all.activity.fetch_hist.len(), st.cores[0].activity.fetch_hist.len());
    assert_eq!(all.activity.fetch_hist.iter().sum::<u64>(), st.cores.iter().map(|c| c.cycles).sum::<u64>());
}

#[test]
fn the_store_buffer_fills_with_a_store_stream() {
    let src = looped(&repeat(&["sd a1, 0(sp)", "sd a1, 64(sp)", "sd a1, 128(sp)"], 4), 500);
    for p in ["ooo-medium", "inorder-dual"] {
        let cfg = preset(p).unwrap();
        let st = run(cfg.clone(), &src);
        check_invariants(&cfg, &st);
        let a = &st.cores[0].activity;
        let cap = if p == "inorder-dual" { cfg.inorder.store_buffer } else { cfg.ooo.store_buffer };
        let occ = a.store_buffer_occ as f64 / (st.cycles as f64 * cap as f64);
        assert!(occ > 0.05, "{p}: store buffer occupancy {occ}");
    }
}

#[test]
fn old_json_without_activity_still_loads() {
    let cfg = preset("ooo-small").unwrap();
    let st = run(cfg, &looped("  addi a0, a0, 1\n", 10));
    let mut v = serde_json::to_value(&st).unwrap();
    for c in v["cores"].as_array_mut().unwrap() {
        c.as_object_mut().unwrap().remove("activity");
    }
    for c in v["caches"].as_array_mut().unwrap() {
        c.as_object_mut().unwrap().remove("mshr_busy_cycles");
    }
    let back: SimStats = serde_json::from_value(v).unwrap();
    assert_eq!(back.cores[0].activity, Default::default());
    assert_eq!(back.cycles, st.cycles);
}

#[test]
fn gpu_activity_is_consistent_with_the_timeline() {
    let src =
        std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/gpu/reduce_shared.simt")).unwrap();
    for model in [gpu::ExecModel::Simt, gpu::ExecModel::Mimd] {
        let mut cfg = gpu::preset("edu-small").unwrap();
        cfg.exec_model = model;
        cfg.timeline_interval = 37;
        let mut g = Gpu::new(cfg.clone()).unwrap();
        let k = Gpu::assemble(&src).unwrap();
        let n = 2048u32;
        let a = g.alloc(4 * n as u64);
        g.write_u32s(a, &(0..n).collect::<Vec<_>>());
        let out = g.alloc(64);
        let st = g.launch(&k, [8, 1, 1], [256, 1, 1], &[a as u32, out as u32, n]).unwrap();
        assert_eq!(g.read_u32s(out, 1)[0], (0..n).sum::<u32>());
        assert_eq!(st.sm_activity.len(), cfg.num_sms as usize);
        let eff_units = |p: &gpu::PipeConfig| match model {
            gpu::ExecModel::Mimd => p.units * p.lanes,
            _ => p.units,
        } as usize;
        for (i, a) in st.sm_activity.iter().enumerate() {
            assert_eq!(a.alu_busy.len(), eff_units(&cfg.alu));
            assert_eq!(a.ldst_busy.len(), eff_units(&cfg.ldst));
            let tl: Vec<_> = st.timeline.iter().filter(|t| t.sm as usize == i).collect();
            let sum = |k: usize| tl.iter().map(|t| t.pipe_busy[k]).sum::<u64>();
            assert_eq!(sum(0), a.alu_busy.iter().sum::<u64>(), "{model:?} SM {i}");
            assert_eq!(sum(1), a.sfu_busy.iter().sum::<u64>(), "{model:?} SM {i}");
            assert_eq!(sum(2), a.ldst_busy.iter().sum::<u64>(), "{model:?} SM {i}");
            assert_eq!(tl.iter().map(|t| t.smem_busy).sum::<u64>(), a.smem_busy);
            assert_eq!(tl.iter().map(|t| t.mem_requests).sum::<u64>(), a.mem_requests);
            assert!(a.alu_busy.iter().all(|&b| b <= st.cycles));
            assert!(a.smem_busy > 0, "the reduction uses shared memory");
        }
        let l1: u64 = st.sm_activity.iter().map(|a| a.l1_accesses).sum();
        assert_eq!(l1, st.l1.accesses);
        let last = st.mem_timeline.last().unwrap();
        assert_eq!(last.cycle, st.cycles);
        assert_eq!(last.l2_accesses, st.l2.accesses + st.l2.prefetch_requests);
        assert_eq!(last.dram_bus_busy, st.dram.bus_busy_cycles);
        assert!(st.mem_timeline.windows(2).all(|w| w[0].cycle < w[1].cycle && w[0].l2_accesses <= w[1].l2_accesses));
    }
}

/// The fetch buffer holds at most `ooo.fetch_buffer` micro-ops: when rename
/// stalls, the front end's latches fill behind it and fetch stops, so the
/// buffer's occupancy (activity, energy, heat map) never exceeds its
/// capacity, with a deep front end and with none.
#[test]
fn fetch_buffer_occupancy_stays_within_capacity() {
    let body: String = std::iter::once("  div a0, a0, a1\n".to_string())
        .chain((0..40).map(|i| format!("  add x{r}, a0, x{r}\n", r = 12 + i % 4)))
        .collect();
    let src = looped(&body, 300).replace("_start:\n", "_start:\n  li a0, 1000000\n  li a1, 1\n");
    for (name, latency) in [("ooo-large", None), ("ooo-medium", None), ("ooo-small", None), ("ooo-medium", Some(0))] {
        let mut cfg = preset(name).unwrap();
        if let Some(l) = latency {
            cfg.ooo.frontend_latency = l;
        }
        let st = run(cfg.clone(), &src);
        let c = &st.cores[0];
        let mean = c.activity.fetch_queue_occ as f64 / c.cycles as f64;
        let cap = cfg.ooo.fetch_buffer as f64;
        assert!(mean <= cap, "{name} latency {latency:?}: mean occupancy {mean:.1} > capacity {cap}");
        // Rename is blocked most of the time, so the buffer is mostly full.
        assert!(mean > 0.6 * cap, "{name} latency {latency:?}: mean occupancy {mean:.1} of {cap}");
        check_invariants(&cfg, &st);
    }
}

/// x86 macro-fusion: a fused `dec` + `jnz` pair takes one rename slot
/// (`renamed`), and its branch keeps its own ROB and issue-queue entry
/// (`fused`). Every micro-op that entered the window is counted once, and
/// the energy model charges the ROB and the issue queue per entry.
#[test]
fn macro_fused_branches_count_as_window_entries() {
    // 12 `inc` over 6 registers, then `dec ecx; jnz` (fused), 2000 times.
    let code = "b9d007000048ffc048ffc248ffc348ffc648ffc748ffc548ffc048ffc248ffc348ffc648ffc748ffc5ffc975d831c0c3";
    let code: Vec<u8> = (0..code.len()).step_by(2).map(|i| u8::from_str_radix(&code[i..i + 2], 16).unwrap()).collect();
    for fusion in [true, false] {
        // Rename-bound, so every `jnz` is in the fetch buffer when its
        // `dec` renames and fuses with it.
        let mut cfg = preset("ooo-large").unwrap();
        cfg.mem.perfect = true;
        cfg.ooo.rename_width = 4;
        cfg.ooo.fus[0].count = 8;
        cfg.ooo.macro_fusion = fusion;
        let st = Simulation::new(cfg.clone(), &Program::X86Code(code.clone()), &[]).unwrap().run().unwrap();
        check_invariants(&cfg, &st);
        let c = &st.cores[0];
        let a = &c.activity;
        if fusion {
            assert!((1998..=2001).contains(&a.fused), "fused branches {}", a.fused);
        } else {
            assert_eq!(a.fused, 0);
        }
        assert_eq!(a.renamed + a.fused, c.uops + c.squashed_uops + c.wrong_path.renamed, "fusion {fusion}");
        // Energy: rename per slot, the ROB per entry written and read.
        let t: std::collections::BTreeMap<String, f64> =
            simpipe_core::energy::cpu_table(&cfg).into_iter().map(|p| (p.name, p.value)).collect();
        let dynamic = |n: &str| st.energy.components.iter().find(|c| c.name == n).unwrap().dynamic_j;
        let ratio = (dynamic("rob") / t["rob_pj"]) / (dynamic("rename") / t["rename_pj"]);
        let want = (a.renamed + a.fused + c.uops) as f64 / a.renamed as f64;
        assert!((ratio / want - 1.0).abs() < 1e-9, "fusion {fusion}: ROB/rename events {ratio}, expected {want}");
    }
}

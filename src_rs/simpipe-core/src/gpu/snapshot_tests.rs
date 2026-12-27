//! The compute-unit snapshot of a stepped launch (`gpu::snapshot`).

use super::snapshot::PC_TRAIL;
use super::*;

fn tiny(model: ExecModel) -> GpuConfig {
    let mut c = config::preset("edu-tiny").unwrap();
    c.exec_model = model;
    c
}

/// Step `run` one cycle at a time until `f` holds for its snapshot (or the
/// launch ends); returns that snapshot.
fn step_until(run: &mut LaunchRun, f: impl Fn(&GpuCoresSnapshot) -> bool) -> GpuCoresSnapshot {
    loop {
        let s = run.cores_snapshot();
        if f(&s) {
            return s;
        }
        assert!(run.step(1).unwrap(), "the launch ended before the condition held");
    }
}

fn all_sgs(s: &GpuCoresSnapshot) -> Vec<&SgSnapshot> {
    s.cus.iter().flat_map(|c| c.schedulers.iter().flat_map(|sc| sc.sgs.iter())).collect()
}

/// Straight-line code: `n` independent instructions, so PC i is the i-th
/// instruction an SG issues.
fn straight(n: usize) -> Kernel {
    let mut s = String::from(".kernel straight\n");
    for i in 0..n {
        s.push_str(&format!("mov r{}, {i}\n", i % 8));
    }
    assemble(&s).unwrap()
}

#[test]
fn occupancy_registers_and_local_memory_of_resident_wgs() {
    let cfg = tiny(ExecModel::Simt);
    let mut gpu = Gpu::new(cfg.clone()).unwrap();
    let k =
        assemble(".kernel k\n.local 512\nmov r0, 0\nL: add r0, r0, 1\ncmp.lt.u32 p0, r0, 200\n@p0 bra L\n").unwrap();
    let mut run = gpu.begin_launch(&k, [3, 1, 1], [16, 1, 1], &[]).unwrap();
    let s0 = run.cores_snapshot();
    assert_eq!((s0.cycle, s0.wgs_dispatched, s0.cus[0].resident_wgs), (0, 0, 0));
    assert_eq!(s0.cus[0].states.total(), 0);
    let s = step_until(&mut run, |s| s.cus[0].resident_wgs == 3);
    let cu = &s.cus[0];
    // Three WGs of two 8-lane SGs; registers in steps of the allocation
    // granularity (8), per lane.
    let regs = k.regs_used.div_ceil(cfg.reg_alloc_granularity) * cfg.reg_alloc_granularity;
    assert_eq!(s.regs_per_thread, regs);
    assert_eq!(cu.live_sgs, 6);
    assert_eq!(cu.regs_used, 3 * 2 * 8 * regs);
    assert_eq!(cu.local_mem_used, 3 * 512);
    assert_eq!(cu.occupancy, 6.0 / cfg.max_warps_per_sm as f64);
    assert_eq!(cu.states.total(), 6);
    assert_eq!((s.sgs_per_wg, s.threads_per_wg, s.wgs_total), (2, 16, 3));
    assert_eq!(cu.wgs.len(), 3);
    let ids: Vec<u32> = cu.wgs.iter().map(|w| w.id).collect();
    assert_eq!(ids, [0, 1, 2]);
    assert_eq!(cu.wgs[2].pos, [2, 0, 0]);
    assert!(cu.wgs.iter().all(|w| w.sgs == 2 && w.live_sgs == 2 && w.barriers.is_empty()));
    assert_eq!(cu.pipes.iter().map(|p| p.units).collect::<Vec<_>>(), [1, 1, 1, 1]);
    assert_eq!(cu.schedulers.len(), 1);
    assert_eq!(cu.schedulers[0].resident, 6);
    for sg in all_sgs(&s) {
        assert_eq!(sg.live_mask, 0xff);
        assert_eq!(sg.active_lanes, 8);
        assert!(sg.pc.is_some());
    }
}

#[test]
fn pc_trail_follows_the_issued_instructions() {
    let k = straight(40);
    for model in [ExecModel::Simt, ExecModel::Its] {
        let mut gpu = Gpu::new(tiny(model)).unwrap();
        let mut run = gpu.begin_launch(&k, [1, 1, 1], [8, 1, 1], &[]).unwrap();
        let mut seen_issue = false;
        let mut last_issued = 0;
        while run.step(1).unwrap() {
            let s = run.cores_snapshot();
            let Some(sg) = all_sgs(&s).first().map(|g| (*g).clone()) else { continue };
            let n = sg.issued as u32;
            // Straight-line code: the next PC is the instruction count, the
            // trail the last (up to eight) PCs.
            assert_eq!(sg.pc, Some(n), "{model:?}");
            let from = n.saturating_sub(PC_TRAIL as u32);
            assert_eq!(sg.recent_pcs, (from..n).collect::<Vec<_>>(), "{model:?}");
            if n > last_issued {
                // Issued in the last simulated cycle.
                assert_eq!(sg.state, SgState::Issued, "{model:?}");
                assert_eq!(sg.last_issue, Some(s.cycle - 1));
                seen_issue = true;
            } else {
                assert_ne!(sg.state, SgState::Issued, "{model:?}");
            }
            last_issued = n;
            // The assembler ends the kernel with an exit.
            let want = if n < 40 { "mov" } else { "exit" };
            assert!(s.instr(n).is_some_and(|t| t.starts_with(want)), "{:?}", s.instr(n));
        }
        assert!(seen_issue);
    }
}

/// SG 1 of the WG spins for a while before the barrier, SG 0 arrives at once.
const LATE_BARRIER: &str = "
.kernel late
    mov r1, %lid.x
    shr r1, r1, 3           // SG index (8 lanes)
    mov r2, 0
    cmp.eq.u32 p0, r1, 0
    @p0 bra SYNC
SPIN:
    add r2, r2, 1
    cmp.lt.u32 p1, r2, 30
    @p1 bra SPIN
SYNC:
    barrier.wait 0
    add r3, r2, 1
";

#[test]
fn barrier_arrival_is_reported_per_wg_and_sg() {
    for model in [ExecModel::Simt, ExecModel::Its] {
        let k = assemble(LATE_BARRIER).unwrap();
        let bar_pc = k.instrs.iter().position(|i| i.op == isa::Opcode::Bar).unwrap() as u32;
        let mut gpu = Gpu::new(tiny(model)).unwrap();
        let mut run = gpu.begin_launch(&k, [1, 1, 1], [16, 1, 1], &[]).unwrap();
        let s = step_until(&mut run, |s| s.cus[0].states.barrier == 1);
        let cu = &s.cus[0];
        let b = cu.wgs[0].barriers[0];
        assert_eq!((b.id, b.arrived, b.expected, b.waiting), (0, 1, 2, 1), "{model:?}");
        let sgs = all_sgs(&s);
        let waiting = sgs.iter().find(|g| g.state == SgState::Barrier).unwrap();
        assert_eq!(waiting.index_in_wg, 0);
        assert_eq!((waiting.barrier, waiting.stall, waiting.pc), (Some(0), Some(SgStall::Barrier), Some(bar_pc)));
        let spinning = sgs.iter().find(|g| g.index_in_wg == 1).unwrap();
        assert_ne!(spinning.state, SgState::Barrier);
        assert_eq!(spinning.barrier, None);
        // Once the second SG arrives the barrier releases and is gone.
        let s = step_until(&mut run, |s| s.cus[0].wgs.first().is_some_and(|w| w.barriers.is_empty()));
        assert_eq!(s.cus[0].states.barrier, 0, "{model:?}");
    }
}

#[test]
fn done_sgs_of_a_running_wg_are_counted() {
    let src = "
.kernel early_exit
    mov r1, %lid.x
    shr r1, r1, 3
    cmp.eq.u32 p0, r1, 0
    @p0 exit
    mov r2, 0
L:  add r2, r2, 1
    cmp.lt.u32 p1, r2, 50
    @p1 bra L
";
    let k = assemble(src).unwrap();
    let mut gpu = Gpu::new(tiny(ExecModel::Simt)).unwrap();
    let mut run = gpu.begin_launch(&k, [1, 1, 1], [16, 1, 1], &[]).unwrap();
    let s = step_until(&mut run, |s| s.cus[0].states.done == 1);
    let cu = &s.cus[0];
    assert_eq!((cu.live_sgs, cu.resident_wgs, cu.wgs[0].live_sgs), (1, 1, 1));
    let done: Vec<_> = all_sgs(&s).into_iter().filter(|g| g.state == SgState::Done).collect();
    assert_eq!(done.len(), 1);
    assert_eq!((done[0].pc, done[0].index_in_wg, done[0].active_lanes), (None, 0, 0));
    // It keeps the trail of what it ran, ending with the exit (pc 3).
    assert_eq!(done[0].recent_pcs, [0, 1, 2, 3]);
}

const EVEN_ODD: &str = "
.kernel even_odd
    mov r1, %lane
    and r2, r1, 1
    cmp.eq.u32 p0, r2, 0
    mov r3, 0
    @p0 bra EVEN
    add r3, r3, 1
    add r3, r3, 1
    add r3, r3, 1
    bra JOIN
EVEN:
    add r3, r3, 2
    add r3, r3, 2
    add r3, r3, 2
JOIN:
    add r4, r3, 1
";

#[test]
fn simt_divergence_shows_the_reconvergence_stack() {
    let k = assemble(EVEN_ODD).unwrap();
    let join = k.labels.iter().find(|l| l.0 == "JOIN").unwrap().1;
    let mut gpu = Gpu::new(tiny(ExecModel::Simt)).unwrap();
    let mut run = gpu.begin_launch(&k, [1, 1, 1], [8, 1, 1], &[]).unwrap();
    let s = step_until(&mut run, |s| all_sgs(s).first().is_some_and(|g| !g.paths.is_empty()));
    let sg = all_sgs(&s)[0];
    // Top first: the path being executed, the other path, then the entry
    // that resumes all lanes at the reconvergence point.
    assert_eq!(sg.paths.len(), 3);
    let masks: Vec<u64> = sg.paths.iter().map(|p| p.mask).collect();
    assert_eq!(masks[2], 0xff);
    assert_eq!(masks[0] | masks[1], 0xff);
    assert_eq!(masks[0] & masks[1], 0);
    assert_eq!(sg.paths[2].pc, join);
    assert_eq!(sg.paths[0].reconverge_pc, Some(join));
    assert_eq!(sg.active_mask, masks[0]);
    assert_eq!(sg.active_lanes, 4);
    assert_eq!(sg.live_mask, 0xff);
    assert!(s.instr(join).is_some());
    // Reconverged: a single entry again.
    let s = step_until(&mut run, |s| all_sgs(s).first().is_some_and(|g| g.pc == Some(join + 1)));
    assert!(all_sgs(&s)[0].paths.is_empty());
}

#[test]
fn its_divergence_shows_lane_groups_and_convergence_barriers() {
    let k = assemble(EVEN_ODD).unwrap();
    let join = k.labels.iter().find(|l| l.0 == "JOIN").unwrap().1;
    let mut gpu = Gpu::new(tiny(ExecModel::Its)).unwrap();
    let mut run = gpu.begin_launch(&k, [1, 1, 1], [8, 1, 1], &[]).unwrap();
    let s = step_until(&mut run, |s| all_sgs(s).first().is_some_and(|g| g.paths.len() == 2));
    let sg = all_sgs(&s)[0];
    let mut masks: Vec<u64> = sg.paths.iter().map(|p| p.mask).collect();
    masks.sort();
    assert_eq!(masks, [0x55, 0xaa]);
    assert_eq!(sg.active_mask, sg.paths[0].mask);
    assert_eq!(sg.pc, Some(sg.paths[0].pc));
    assert_eq!(sg.convergence.len(), 1);
    assert_eq!((sg.convergence[0].pc, sg.convergence[0].lanes), (join, 0xff));
    // The lanes that reach JOIN first wait there for the others.
    let s = step_until(&mut run, |s| all_sgs(s).first().is_some_and(|g| g.convergence.iter().any(|c| c.arrived != 0)));
    let c = all_sgs(&s)[0].convergence[0];
    assert!(c.arrived == 0x55 || c.arrived == 0xaa, "{:#x}", c.arrived);
}

#[test]
fn mimd_threads_are_core_contexts() {
    let k = straight(30);
    let cfg = tiny(ExecModel::Mimd);
    let eff = cfg.effective().into_owned();
    let mut gpu = Gpu::new(cfg).unwrap();
    let mut run = gpu.begin_launch(&k, [1, 1, 1], [16, 1, 1], &[]).unwrap();
    let s = step_until(&mut run, |s| s.cus[0].live_sgs == 16);
    assert_eq!(s.exec_model, "mimd");
    assert_eq!((s.sg_lanes, s.logical_sg_size), (1, 8));
    assert_eq!(s.schedulers_per_cu, eff.schedulers_per_sm);
    let cu = &s.cus[0];
    assert_eq!(cu.schedulers.len(), eff.schedulers_per_sm as usize);
    assert_eq!(cu.schedulers.iter().map(|c| c.resident).sum::<u32>(), 16);
    for sg in all_sgs(&s) {
        assert_eq!((sg.active_lanes, sg.live_mask), (1, 1));
        assert_eq!(sg.scheduler, sg.slot % eff.schedulers_per_sm);
    }
}

#[test]
fn mimd_collective_waits_are_reported() {
    // Thread 0 is late; the others wait at the shuffle for it.
    let src = "
.kernel late_shfl
    mov r1, %lid.x
    mov r2, 0
    cmp.ne.u32 p0, r1, 0
    @p0 bra SH
L:  add r2, r2, 1
    cmp.lt.u32 p1, r2, 40
    @p1 bra L
SH:
    sgshuffle.idx.b32 r3, r1, 0
";
    let k = assemble(src).unwrap();
    let mut gpu = Gpu::new(tiny(ExecModel::Mimd)).unwrap();
    let mut run = gpu.begin_launch(&k, [1, 1, 1], [8, 1, 1], &[]).unwrap();
    let s = step_until(&mut run, |s| s.cus[0].states.collective == 7);
    let waits = all_sgs(&s).into_iter().filter(|g| g.stall == Some(SgStall::Collective)).count();
    assert_eq!(waits, 7);
}

#[test]
fn detail_is_limited_to_the_selected_cus() {
    let mut cfg = config::preset("edu-small").unwrap();
    cfg.num_sms = 4;
    let k = assemble(".kernel k\nmov r0, 0\nL: add r0, r0, 1\ncmp.lt.u32 p0, r0, 100\n@p0 bra L\n").unwrap();
    let mut gpu = Gpu::new(cfg).unwrap();
    let mut run = gpu.begin_launch(&k, [8, 1, 1], [64, 1, 1], &[]).unwrap();
    run.step(400).unwrap();
    let full = run.cores_snapshot();
    let part = run.cores_snapshot_for(&[2]);
    for (a, b) in full.cus.iter().zip(&part.cus) {
        assert_eq!((a.states, a.live_sgs, a.insts, a.resident_wgs), (b.states, b.live_sgs, b.insts, b.resident_wgs));
        assert_eq!(b.detailed, b.id == 2);
        assert_eq!(b.wgs.is_empty(), b.id != 2);
        assert_eq!(b.schedulers.iter().all(|s| s.sgs.is_empty()), b.id != 2);
        assert!(a.detailed);
    }
    assert_eq!(full.cus[2], part.cus[2]);
}

/// Snapshots after every step change nothing: the final statistics are
/// those of an uninspected launch, for every execution model.
#[test]
fn snapshots_do_not_change_the_launch() {
    let src = include_str!("../../../../examples/gpu/reduce_shared.simt");
    let k = assemble(src).unwrap();
    for model in [ExecModel::Simt, ExecModel::Its, ExecModel::Mimd] {
        let mut cfg = config::preset("edu-small").unwrap();
        cfg.exec_model = model;
        cfg.timeline_interval = 50;
        let n = 1024u32;
        let setup = |gpu: &mut Gpu| {
            let a = gpu.alloc(4 * n as u64);
            gpu.write_u32s(a, &(0..n).collect::<Vec<_>>());
            let out = gpu.alloc(4);
            (a, out)
        };
        let mut g1 = Gpu::new(cfg.clone()).unwrap();
        let (a, out) = setup(&mut g1);
        let want = g1.launch(&k, [4, 1, 1], [256, 1, 1], &[a as u32, out as u32, n]).unwrap();
        let mut g2 = Gpu::new(cfg).unwrap();
        let (a, out) = setup(&mut g2);
        let params = [a as u32, out as u32, n];
        let mut run = g2.begin_launch(&k, [4, 1, 1], [256, 1, 1], &params).unwrap();
        let mut barrier_seen = false;
        loop {
            let s = run.cores_snapshot();
            barrier_seen |= s.states().barrier > 0;
            // Totals agree with the live statistics.
            let st = run.stats();
            assert_eq!(s.cus.iter().map(|c| c.insts).sum::<u64>(), st.warp_insts);
            assert_eq!(s.cycle, st.cycles);
            let slots: u64 = s.cus.iter().flat_map(|c| &c.schedulers).map(|sc| sc.total.total()).sum();
            assert_eq!(slots, st.stalls.total(), "{model:?}");
            if !run.step(37).unwrap() {
                break;
            }
        }
        let fin = run.cores_snapshot();
        assert!(fin.done);
        assert_eq!(fin.wgs_done, 4);
        assert_eq!(fin.wgs_dispatched, 4);
        assert!(fin.cus.iter().all(|c| c.resident_wgs == 0 && c.states.total() == 0 && c.wgs.is_empty()));
        assert!(barrier_seen, "{model:?}");
        let got = run.finish().unwrap();
        assert_eq!(got.to_json(), want.to_json(), "{model:?}");
        assert_eq!(g2.read_u32s(out, 1), [n * (n - 1) / 2]);
    }
}

#[test]
fn snapshot_round_trips_through_json() {
    let k = assemble(EVEN_ODD).unwrap();
    let mut gpu = Gpu::new(tiny(ExecModel::Its)).unwrap();
    let mut run = gpu.begin_launch(&k, [2, 1, 1], [16, 1, 1], &[]).unwrap();
    run.step(240).unwrap();
    let s = run.cores_snapshot();
    let back: GpuCoresSnapshot = serde_json::from_str(&s.to_json()).unwrap();
    assert_eq!(back, s);
    // Older JSON without the newer fields still loads.
    let min: GpuCoresSnapshot = serde_json::from_str(r#"{"cycle": 5, "cus": [{"id": 0}]}"#).unwrap();
    assert_eq!((min.cycle, min.cus[0].id, min.cus[0].states.total()), (5, 0, 0));
}

/// Host speed of a stepped launch with and without snapshots polled about
/// 30 times a second (run with `--ignored --nocapture`).
#[test]
#[ignore]
fn bench_snapshot_polling() {
    use std::time::{Duration, Instant};
    let k = assemble(include_str!("../../../../examples/gpu/matmul_tiled.simt")).unwrap();
    let n = 256u32;
    for (model, detail) in [(ExecModel::Simt, None), (ExecModel::Mimd, Some(0u32))] {
        let mut cfg = config::preset("research-medium").unwrap();
        cfg.exec_model = model;
        let (grid, block) =
            if model == ExecModel::Mimd { ([4, 4, 1], [16, 16, 1]) } else { ([16, 16, 1], [16, 16, 1]) };
        let nn = if model == ExecModel::Mimd { 64 } else { n };
        // poll: None = never, Some(d) = at most every d.
        let run = |poll: Option<Duration>| -> (f64, u64, f64, u64) {
            let mut gpu = Gpu::new(cfg.clone()).unwrap();
            let words = (nn * nn) as u64;
            let a = gpu.alloc(4 * words);
            let b = gpu.alloc(4 * words);
            let c = gpu.alloc(4 * words);
            gpu.write_f32s(a, &vec![1.0; words as usize]);
            gpu.write_f32s(b, &vec![2.0; words as usize]);
            let params = [a as u32, b as u32, c as u32, nn];
            let t0 = Instant::now();
            let mut r = gpu.begin_launch(&k, grid, block, &params).unwrap();
            let mut last = Instant::now();
            let (mut snaps, mut snap_secs) = (0u64, 0.0f64);
            while r.step(1000).unwrap() {
                if let Some(d) = poll {
                    if last.elapsed() >= d {
                        let s0 = Instant::now();
                        let s = match detail {
                            Some(cu) => r.cores_snapshot_for(&[cu]),
                            None => r.cores_snapshot(),
                        };
                        std::hint::black_box(&s);
                        snap_secs += s0.elapsed().as_secs_f64();
                        snaps += 1;
                        last = Instant::now();
                    }
                }
            }
            let st = r.finish().unwrap();
            (t0.elapsed().as_secs_f64(), st.cycles, snap_secs, snaps)
        };
        let best = |poll: Option<Duration>| (0..3).map(|_| run(poll)).min_by(|x, y| x.0.total_cmp(&y.0)).unwrap();
        let base = best(None);
        let hz30 = best(Some(Duration::from_millis(33)));
        let every = best(Some(Duration::ZERO));
        println!(
            "{model:?}: {} cycles; no polling {:.3}s; 30 Hz polling {:.3}s ({} snapshots, {:+.1}%); every step {:.3}s \
             ({} snapshots, {:.1} us each)",
            base.1,
            base.0,
            hz30.0,
            hz30.3,
            (hz30.0 / base.0 - 1.0) * 100.0,
            every.0,
            every.3,
            every.2 / every.3.max(1) as f64 * 1e6
        );
    }
}

/// SG 1 of the WG spins before the synchronization point `sync`; SG 0
/// arrives at once and waits there.
fn late_at(sync: &str) -> Kernel {
    assemble(&LATE_BARRIER.replace("barrier.wait 0", sync)).unwrap()
}

#[test]
fn wg_collective_and_grid_waits_are_told_apart() {
    for (sync, kind, stall, coop) in [
        ("wgreduce.add.u32 r4, r1", SyncKind::Collective, SgStall::WgCollective, false),
        ("grid.sync", SyncKind::Grid, SgStall::Grid, true),
    ] {
        let k = late_at(sync);
        let mut gpu = Gpu::new(tiny(ExecModel::Simt)).unwrap();
        let mut run = if coop {
            gpu.begin_launch_cooperative(&k, [1, 1, 1], [16, 1, 1], &[]).unwrap()
        } else {
            gpu.begin_launch(&k, [1, 1, 1], [16, 1, 1], &[]).unwrap()
        };
        let s = step_until(&mut run, |s| s.cus[0].states.barrier == 1);
        let sg = all_sgs(&s).into_iter().find(|g| g.state == SgState::Barrier).unwrap().clone();
        assert_eq!(sg.stall, Some(stall), "{sync}");
        assert_eq!(sg.barrier, None, "{sync}");
        let w = sg.wait.unwrap();
        assert_eq!((w.kind, w.id, w.arrived, w.expected), (kind, None, 1, 2), "{sync}");
        let b = s.cus[0].wgs[0].barriers.iter().find(|b| b.kind == kind).copied().unwrap();
        assert_eq!((b.arrived, b.expected, b.waiting), (1, 2, 1), "{sync}");
        assert!(run.finish().is_ok());
    }
    // A named barrier carries its id.
    let k = late_at("barrier.wait 3");
    let mut gpu = Gpu::new(tiny(ExecModel::Simt)).unwrap();
    let mut run = gpu.begin_launch(&k, [1, 1, 1], [16, 1, 1], &[]).unwrap();
    let s = step_until(&mut run, |s| s.cus[0].states.barrier == 1);
    let sg = all_sgs(&s).into_iter().find(|g| g.state == SgState::Barrier).unwrap().clone();
    assert_eq!((sg.barrier, sg.wait.map(|w| (w.kind, w.id))), (Some(3), Some((SyncKind::Barrier, Some(3)))));
    assert_eq!(s.cus[0].wgs[0].barriers[0].id, 3);
}

/// Snapshots change nothing when cores share scalar units (MIMD on
/// edu-small: 8 scalar SFU units for 32 cores), whose issue checks cache
/// the scan of the units per cycle.
#[test]
fn snapshots_do_not_change_a_launch_on_shared_units() {
    let mut src = String::from(".kernel k\nld.param r0, [0]\nmov r1, %tid.x\ncvt.f32.u32 r2, r1\n");
    for i in 0..24 {
        src.push_str(&format!("sin.f32 r{}, r2\nadd.f32 r2, r2, r{}\n", 3 + i % 4, 3 + i % 4));
    }
    src.push_str("shl r1, r1, 2\nadd r1, r1, r0\nst.global.u32 [r1], r2\n");
    let k = assemble(&src).unwrap();
    let mut cfg = config::preset("edu-small").unwrap();
    cfg.exec_model = ExecModel::Mimd;
    let mut g1 = Gpu::new(cfg.clone()).unwrap();
    let o1 = g1.alloc(4 * 512);
    let want = g1.launch(&k, [2, 1, 1], [256, 1, 1], &[o1 as u32]).unwrap();
    let mut g2 = Gpu::new(cfg).unwrap();
    let o2 = g2.alloc(4 * 512);
    let params = [o2 as u32];
    let mut run = g2.begin_launch(&k, [2, 1, 1], [256, 1, 1], &params).unwrap();
    loop {
        let _ = run.cores_snapshot();
        if !run.step(3).unwrap() {
            break;
        }
    }
    let got = run.finish().unwrap();
    assert_eq!(got.to_json(), want.to_json());
    assert_eq!(g1.read_u32s(o1, 512), g2.read_u32s(o2, 512));
}

/// With fewer units than schedulers, every SG that could issue on a free
/// unit shows Ready: the issue checks of a snapshot do not take the units
/// for the SGs checked after them. Taking snapshots changes nothing.
#[test]
fn shared_units_do_not_make_later_sgs_look_stalled() {
    let mut cfg = config::preset("edu-small").unwrap();
    cfg.num_sms = 1;
    cfg.schedulers_per_sm = 4;
    cfg.alu.units = 1;
    let k = straight(64);
    let reference = {
        let mut gpu = Gpu::new(cfg.clone()).unwrap();
        gpu.launch(&k, [1, 1, 1], [512, 1, 1], &[]).unwrap().to_json()
    };
    let mut gpu = Gpu::new(cfg.clone()).unwrap();
    let mut run = gpu.begin_launch(&k, [1, 1, 1], [512, 1, 1], &[]).unwrap();
    let mut most_ready = 0;
    loop {
        let s = run.cores_snapshot();
        let ready = all_sgs(&s).iter().filter(|g| g.state == SgState::Ready).count();
        most_ready = most_ready.max(ready);
        // A pipeline stall always says when the unit frees.
        for g in all_sgs(&s) {
            if g.stall == Some(SgStall::Pipeline) {
                assert!(g.ready_in.is_some(), "cycle {}: SG {} stalled on a free pipeline", s.cycle, g.slot);
            }
        }
        if !run.step(1).unwrap() {
            break;
        }
    }
    assert!(most_ready > cfg.alu.units as usize, "{most_ready} SGs ready at most, on one ALU");
    assert_eq!(run.finish().unwrap().to_json(), reference, "snapshots change nothing");
}

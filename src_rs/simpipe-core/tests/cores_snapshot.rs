//! `Simulation::cores_snapshot`: the live view of cores and threads.

use simpipe_core::config::{preset, SimConfig};
use simpipe_core::cores::{CoresSnapshot, InstState, MemLevel, StallKind, ThreadState};
use simpipe_core::sim::{Program, Simulation};
use simpipe_core::stats::SimStats;

fn bin(name: &str) -> Program {
    let p = format!("{}/../../examples/bin/riscv/{name}", env!("CARGO_MANIFEST_DIR"));
    Program::from_file(&p).unwrap_or_else(|e| panic!("{p}: {e}"))
}

/// A loop running `body` `iters` times (t6 is the loop counter).
fn looped(body: &str, iters: u32, setup: &str) -> Program {
    Program::RiscvAsm(format!(
        ".text\n_start:\n{setup}\n  li t6, {iters}\nloop:\n{body}\n  addi t6, t6, -1\n  bnez t6, loop\n  li a0, 0\n  li a7, 93\n  ecall\n"
    ))
}

fn repeat(line: &str, n: usize) -> String {
    (0..n).map(|_| format!("  {line}\n")).collect()
}

/// Everything but host time and speed.
fn timing(st: &SimStats) -> String {
    let mut st = st.clone();
    st.host_seconds = 0.0;
    st.kips = 0.0;
    st.to_json()
}

/// Step `sim` `chunk` cycles at a time to the end, taking a snapshot after
/// each step.
fn snapshots(sim: &mut Simulation, chunk: u64) -> Vec<CoresSnapshot> {
    let mut out = Vec::new();
    while sim.step(chunk).unwrap() {
        out.push(sim.cores_snapshot());
    }
    out.push(sim.cores_snapshot());
    out
}

/// Taking snapshots never changes a result: the same statistics and output
/// with and without polling, for both core models and a multithreaded run.
#[test]
fn snapshots_do_not_change_results() {
    let mut mt = preset("ooo-small").unwrap();
    mt.cores = 4;
    mt.sim.multithreaded = true;
    let mut io = preset("simpipe-mt").unwrap();
    io.sim.pipeview_capacity = 512;
    let cases: Vec<(SimConfig, Program, Vec<String>)> = vec![
        (preset("ooo-medium").unwrap(), looped(&repeat("addi a0, a0, 1", 8), 3000, ""), vec![]),
        (io, looped("  mul a1, a1, a2\n  add a3, a3, a1", 2000, "  li a2, 3"), vec![]),
        (mt, bin("mt-psum"), vec!["mt-psum".into(), "4".into(), "4000".into()]),
    ];
    for (cfg, prog, args) in cases {
        let mut a = Simulation::new(cfg.clone(), &prog, &args).unwrap();
        let sa = a.run().unwrap();
        let mut b = Simulation::new(cfg.clone(), &prog, &args).unwrap();
        let snaps = snapshots(&mut b, 1777);
        assert!(snaps.len() > 3, "{}: the run is long enough to poll", cfg.name);
        let sb = b.stats();
        assert_eq!(timing(&sa), timing(&sb), "{}: polling changed the results", cfg.name);
        assert_eq!(a.output(), b.output());
    }
}

/// Per-core counts agree with the statistics, and the window lists the
/// oldest instructions in program order.
#[test]
fn counts_agree_with_the_statistics() {
    let mut cfg = preset("ooo-medium").unwrap();
    cfg.cores = 2;
    cfg.sim.pipeview_capacity = 256;
    let rob = cfg.ooo.rob_size;
    let mut sim = Simulation::new(cfg, &looped(&repeat("addi a0, a0, 1", 6), 5000, ""), &[]).unwrap();
    sim.step(4000).unwrap();
    let s = sim.cores_snapshot();
    let st = sim.stats();
    assert_eq!(s.cores.len(), 2);
    assert_eq!(s.model, "ooo");
    for (c, cs) in s.cores.iter().zip(&st.cores) {
        assert_eq!(c.insts, cs.insts);
        assert_eq!(c.uops, cs.uops);
        assert!((c.ipc - c.insts as f64 / s.cycle as f64).abs() < 1e-12);
        assert_eq!(c.contexts.len(), 1);
        let h = &c.contexts[0];
        assert_eq!(h.context, c.core, "one hardware thread per core: context k is core k");
        assert_eq!(h.insts, c.insts);
        assert_eq!(h.state, ThreadState::Running);
        assert!(c.window.len() <= 8);
        assert_eq!(h.commit_pc, c.window.first().map(|w| w.pc));
        // Private caches: the core's own L1I and L1D (and L2).
        assert!(c.caches.iter().any(|x| x.name.starts_with("l1i")));
        assert!(c.caches.iter().all(|x| x.name.ends_with(&format!(".{}", c.core))), "{:?}", c.caches);
        // The trail: committed PCs of a loop of 8 instructions, in order.
        assert_eq!(h.recent_pcs.len(), 16);
        for w in h.recent_pcs.windows(2) {
            assert!(w[1] == w[0] + 4 || w[1] < w[0], "trail out of order: {:#x} then {:#x}", w[0], w[1]);
        }
        let occ = c.occ("rob").unwrap();
        assert_eq!(occ.capacity, rob);
        assert!(!h.disasm.is_empty());
    }
    let shared: Vec<&str> = s.shared_caches.iter().map(|c| c.name.as_str()).collect();
    assert!(shared.iter().all(|n| n.starts_with("l3")), "{shared:?}");
}

/// A chain of dependent divisions: the oldest instruction is a division
/// in its functional unit (or the next one waiting for it), the core is
/// core bound, and the recent IPC is one instruction per division latency.
#[test]
fn a_division_chain_is_core_bound() {
    let mut cfg = preset("ooo-medium").unwrap();
    cfg.mem.perfect = true;
    cfg.sim.sample_interval = 1000;
    let lat = cfg.ooo.fus.iter().flat_map(|p| p.ops.iter()).find(|o| o.class.name() == "int_div").unwrap().latency;
    let prog = looped(&repeat("div a1, a1, a2", 16), 400, "  li a1, 1000000007\n  li a2, 1");
    let mut sim = Simulation::new(cfg, &prog, &[]).unwrap();
    sim.step(20_000).unwrap();
    let s = sim.cores_snapshot();
    let c = &s.cores[0];
    assert_eq!(c.stall.kind, StallKind::Core, "{:?}", c.stall);
    let head = &c.window[0];
    assert!(head.disasm.starts_with("div"), "{head:?}");
    assert!(matches!(head.state, InstState::Executing | InstState::WaitingOperands | InstState::ReadyToCommit));
    let next = &c.window[1];
    assert_eq!(next.state, InstState::WaitingOperands, "{next:?}");
    let ipc = c.ipc_recent.unwrap();
    // 16 divisions plus 2 loop instructions per 16 division latencies.
    let want = 18.0 / (16.0 * lat as f64);
    assert!((ipc - want).abs() < 0.1 * want, "recent IPC {ipc}, expected about {want}");
    // History: one sample per interval (cycles 1000 .. 19000 of 0 .. 19999).
    assert_eq!(c.history.len(), 19);
    let last = c.history.last().unwrap();
    assert_eq!(last.cycle, 19_000);
}

/// Independent loads to a new page each: the window fills with loads that
/// miss to DRAM, and the snapshot says so.
#[test]
fn loads_missing_to_dram_are_memory_bound() {
    let cfg = preset("ooo-medium").unwrap();
    let prog = looped("  ld t0, 0(a1)\n  add a1, a1, s0", 3000, "  li a1, 0x20000000\n  li s0, 4160");
    let mut sim = Simulation::new(cfg, &prog, &[]).unwrap();
    sim.step(2000).unwrap();
    let mut memory = 0;
    let mut dram_head = 0;
    let n = 40;
    for _ in 0..n {
        sim.step(97).unwrap();
        let s = sim.cores_snapshot();
        let c = &s.cores[0];
        if c.stall.kind == StallKind::Memory {
            memory += 1;
            assert!(c.stall.detail.contains("waits on"), "{:?}", c.stall);
        }
        if let Some(h) = c.window.first() {
            if h.state == InstState::WaitingMemory && h.level == Some(MemLevel::Dram) {
                dram_head += 1;
                assert!(h.until.unwrap() > s.cycle);
            }
        }
        let l1d = c.cache("l1d").unwrap();
        assert!(l1d.miss_rate > 0.5, "{l1d:?}");
    }
    assert!(memory * 4 >= n * 3, "memory bound in {memory} of {n} snapshots");
    assert!(dram_head * 2 >= n, "oldest load waits on DRAM in {dram_head} of {n} snapshots");
}

/// A barrel in-order core lists each hardware thread; their instructions
/// add up to the core's, and context numbers follow the threads module.
#[test]
fn in_order_hardware_threads() {
    let mut cfg = preset("simpipe-mt").unwrap();
    cfg.cores = 2;
    cfg.sim.pipeview_capacity = 1024;
    let threads = cfg.inorder.threads;
    let mut sim = Simulation::new(cfg, &looped(&repeat("addi a0, a0, 1", 4), 3000, ""), &[]).unwrap();
    sim.step(3000).unwrap();
    let s = sim.cores_snapshot();
    assert_eq!(s.model, "inorder");
    for c in &s.cores {
        assert_eq!(c.contexts.len() as u32, threads);
        assert_eq!(c.contexts.iter().map(|h| h.insts).sum::<u64>(), c.insts);
        for h in &c.contexts {
            assert_eq!(h.context, h.hw_thread * 2 + c.core);
            assert_eq!(h.state, ThreadState::Running);
            assert!(h.insts > 0);
            assert!(!h.recent_pcs.is_empty());
        }
        assert!(c.window.iter().all(|w| (w.context as usize) < c.contexts.len()));
        assert!(c.occ("fetch").is_some());
    }
    sim.run().unwrap();
    let s = sim.cores_snapshot();
    assert!(s.done);
    for c in &s.cores {
        assert_eq!(c.stall.kind, StallKind::Done);
        assert!(c.contexts.iter().all(|h| h.state == ThreadState::Exited));
    }
}

/// A pthreads program on four cores: every running thread is on the
/// context its core shows, blocked threads name their futex, and at the
/// end every thread has exited.
#[test]
fn multithreaded_process_threads_and_placement() {
    let mut cfg = preset("ooo-small").unwrap();
    cfg.cores = 4;
    cfg.sim.multithreaded = true;
    let args: Vec<String> = ["mt-prodcons", "2", "2", "200"].iter().map(|s| s.to_string()).collect();
    let mut sim = Simulation::new(cfg, &bin("mt-prodcons"), &args).unwrap();
    let snaps = snapshots(&mut sim, 3000);
    let mut saw_threads = 0;
    let mut saw_blocked = false;
    for s in &snaps[..snaps.len() - 1] {
        let p = s.process.as_ref().expect("process");
        assert_eq!(p.contexts, 4);
        saw_threads = saw_threads.max(p.threads.len());
        for t in &p.threads {
            match t.state {
                ThreadState::Running => {
                    let k = t.context.unwrap();
                    assert_eq!(t.core, Some(k % 4));
                    let (_, h) = s.contexts().find(|(_, h)| h.context == k).unwrap();
                    assert_eq!(h.guest_tid, Some(t.tid), "context {k} runs tid {}", t.tid);
                    assert!(t.sp.is_some() && t.tls.is_some());
                }
                ThreadState::Blocked => {
                    saw_blocked = true;
                    assert!(t.futex.is_some());
                }
                _ => assert!(t.context.is_none()),
            }
        }
        for (_, h) in s.contexts() {
            if h.guest_tid.is_none() {
                assert!(matches!(h.state, ThreadState::Idle | ThreadState::Running | ThreadState::Exited));
            }
        }
    }
    assert_eq!(saw_threads, 5, "the main thread, two producers and two consumers");
    assert!(saw_blocked, "consumers wait for producers");
    let end = snaps.last().unwrap();
    let p = end.process.as_ref().unwrap();
    assert_eq!(p.exit_code, Some(0));
    assert!(p.threads.iter().all(|t| t.state == ThreadState::Exited));
    assert!(p.coherence.as_ref().is_some_and(|c| c.coherence_misses > 0));
    assert!(end.report().contains("tid"));
}

/// A single-threaded program on a two-core multithreaded machine leaves
/// the second core's context idle.
#[test]
fn an_unused_context_is_idle() {
    let mut cfg = preset("ooo-small").unwrap();
    cfg.cores = 2;
    cfg.sim.multithreaded = true;
    let mut sim = Simulation::new(cfg, &looped(&repeat("addi a0, a0, 1", 4), 2000, ""), &[]).unwrap();
    sim.step(2000).unwrap();
    let s = sim.cores_snapshot();
    assert_eq!(s.cores[0].contexts[0].state, ThreadState::Running);
    assert!(s.cores[0].contexts[0].guest_tid.is_some());
    let idle = &s.cores[1];
    assert_eq!(idle.contexts[0].state, ThreadState::Idle);
    assert_eq!(idle.contexts[0].guest_tid, None);
    assert_eq!(idle.stall.kind, StallKind::Idle);
    assert_eq!(idle.insts, 0);
}

/// The energy of the cores, the shared caches and the DRAM adds up to the
/// run's total.
#[test]
fn core_energy_adds_up() {
    let mut cfg = preset("ooo-small").unwrap();
    cfg.cores = 2;
    let mut sim =
        Simulation::new(cfg, &looped("  ld t0, 0(a1)\n  addi a1, a1, 64", 2000, "  li a1, 0x20000000"), &[]).unwrap();
    let st = sim.run().unwrap();
    let mut s = sim.cores_snapshot();
    s.attach_energy(&st.energy);
    let cores: f64 = s.cores.iter().map(|c| c.energy_j.unwrap()).sum();
    let shared: f64 = s.shared_caches.iter().map(|c| st.energy.of(&c.name)).sum::<f64>() + st.energy.of("dram");
    let total = st.energy.total_j;
    assert!(s.cores.iter().all(|c| c.energy_j.unwrap() > 0.0));
    assert!((cores + shared - total).abs() < 1e-9 * total.max(1e-12), "{cores} + {shared} != {total}");
}

/// The recent-window history: each sample's IPC times its interval adds
/// up to the instructions committed by the last sample.
#[test]
fn history_ipc_adds_up() {
    let mut cfg = preset("ooo-medium").unwrap();
    cfg.sim.sample_interval = 500;
    let mut sim = Simulation::new(cfg, &looped(&repeat("addi a0, a0, 1", 4), 4000, ""), &[]).unwrap();
    sim.step(10_000).unwrap();
    let s = sim.cores_snapshot();
    let h = &s.cores[0].history;
    assert_eq!(h.len(), 19);
    let mut prev = 0;
    let mut sum = 0.0;
    for x in h {
        sum += x.ipc * (x.cycle - prev) as f64;
        prev = x.cycle;
        assert!((0.0..=1.0).contains(&x.window));
    }
    assert!((sum - h.last().unwrap().insts as f64).abs() < 1e-6, "{sum}");
    let ser = serde_json::to_string(&s).unwrap();
    let back: CoresSnapshot = serde_json::from_str(&ser).unwrap();
    assert_eq!(back.cores[0].history.len(), h.len());
    assert_eq!(back.cores[0].window, s.cores[0].window);
    assert_eq!(back.cores[0].contexts, s.cores[0].contexts);
}

/// Host speed of CoreMark on ooo-medium stepped in chunks, with and without
/// a GUI-style poll (a snapshot every 33 ms of host time), interleaved and
/// repeated. A measurement, not a check:
/// `cargo test --release -p simpipe-core --test cores_snapshot -- --ignored --nocapture poll_cost`.
#[test]
#[ignore]
fn poll_cost() {
    use std::time::{Duration, Instant};
    let cfg = preset("ooo-medium").unwrap();
    let prog = bin("coremark");
    let run = |poll: bool| -> (f64, u64) {
        let mut sim = Simulation::new(cfg.clone(), &prog, &["coremark".to_string()]).unwrap();
        let t0 = Instant::now();
        let mut last = t0;
        let mut polls = 0;
        while sim.step(20_000).unwrap() {
            if poll && last.elapsed() >= Duration::from_millis(33) {
                std::hint::black_box(sim.cores_snapshot());
                last = Instant::now();
                polls += 1;
            }
        }
        (sim.committed_insts() as f64 / t0.elapsed().as_secs_f64() / 1e6, polls)
    };
    let reps: usize = std::env::var("POLL_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
    let (mut a, mut b) = (Vec::new(), Vec::new());
    for _ in 0..reps {
        a.push(run(false).0);
        let (m, polls) = run(true);
        b.push(m);
        eprintln!("polls per run: {polls}");
    }
    let med = |v: &mut Vec<f64>| {
        v.sort_by(|x, y| x.partial_cmp(y).unwrap());
        v[v.len() / 2]
    };
    eprintln!("MIPS not polled {:?}, polled at 30 Hz {:?}", a, b);
    eprintln!("median: not polled {:.3}, polled {:.3}", med(&mut a), med(&mut b));
}

/// No structure is ever reported fuller than its capacity: in particular
/// out-of-order fetch occupancy counts the frontend pipeline's latches as
/// well as the fetch buffer (it used to report more than `fetch_buffer`).
#[test]
fn occupancy_never_exceeds_capacity() {
    for (name, threads) in [("ooo-small", 1), ("ooo-medium", 2), ("inorder-dual", 1)] {
        let mut cfg = preset(name).unwrap();
        cfg.cores = 2;
        cfg.sim.multithreaded = true;
        if threads > 1 {
            cfg.ooo.threads = threads;
        }
        let args: Vec<String> = ["mt-prodcons", "2", "2", "200"].iter().map(|s| s.to_string()).collect();
        let mut sim = Simulation::new(cfg, &bin("mt-prodcons"), &args).unwrap();
        for s in snapshots(&mut sim, 997) {
            for c in &s.cores {
                // (An in-order core's `inflight` compares the operations
                // waiting to commit with what full throughput keeps in
                // flight; operations behind a slow load exceed it.)
                for o in c.occupancy.iter().filter(|o| o.name != "inflight") {
                    assert!(o.used <= o.capacity, "{name} core {}: {} {}/{}", c.core, o.name, o.used, o.capacity);
                }
            }
            for (c, h) in s.contexts() {
                for o in &h.occupancy {
                    assert!(o.used <= o.capacity, "{name} core {}: thread {} {o:?}", c.core, h.context);
                }
            }
        }
    }
}

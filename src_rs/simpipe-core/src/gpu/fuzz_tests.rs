//! Randomized tests of the GPU model: random structured kernels under every
//! execution model and scheduler, compared with a scalar interpreter (or,
//! with warp collectives, with each other), and random configurations. The
//! results and statistics must not depend on the host threads or on event
//! skipping. The `#[ignore]`d variants run longer campaigns
//! (`FUZZ_SEEDS=N FUZZ_START=S cargo test --lib fuzz -- --ignored`).

use super::tests::{lcg, scalar_run};
use super::*;

/// Generator of random structured kernels (as `tests::CfGen`, plus warp
/// collectives). Every thread stores its data registers r0..r5 and a site
/// marker to its own 32-byte record at each exit.
struct G {
    seed: u64,
    out: String,
    labels: u32,
    sites: u32,
    /// Emit warp collectives. Early exits are then only emitted at the top
    /// level and break/continue not at all: both make the reconvergence
    /// point of an enclosing branch the kernel exit, after which SIMT runs
    /// the paths one after the other and the collectives of the paths see
    /// different lanes than under ITS or MIMD.
    coll: bool,
    /// Emit `bar.sync` (with collectives, only at the top level: a barrier
    /// that only some threads reach waits for the others to exit, which
    /// splits warps differently under each model).
    bars: bool,
    /// Collectives inside loops too (not only outside them).
    coll_loops: bool,
}

impl G {
    fn rnd(&mut self, n: u32) -> u32 {
        lcg(&mut self.seed) % n
    }
    fn line(&mut self, s: &str) {
        self.out.push_str(s);
        self.out.push('\n');
    }
    fn label(&mut self) -> u32 {
        self.labels += 1;
        self.labels
    }
    /// Store the thread's data registers r0..r5 and a site marker.
    fn store_state(&mut self, guard: &str) {
        self.sites += 1;
        for r in 0..6 {
            self.line(&format!("{guard}st.global.u32 [r9+{}], r{r}", 4 * r));
        }
        let m = self.sites;
        self.line(&format!("{guard}st.global.u32 [r9+24], {m}"));
    }
    /// A random condition into predicate `p`; returns the guard text.
    fn cond(&mut self, p: u32) -> String {
        let a = self.rnd(7);
        let mask = [1, 3, 7, 0xf, 0x10, 0xff][self.rnd(6) as usize];
        let k = self.rnd(mask + 1);
        let cmp = ["eq", "ne", "lt", "ge"][self.rnd(4) as usize];
        self.line(&format!("and r7, r{a}, {mask}"));
        self.line(&format!("setp.{cmp}.u32 p{p}, r7, {k}"));
        if self.rnd(2) == 0 {
            format!("@p{p} ")
        } else {
            format!("@!p{p} ")
        }
    }
    fn alu(&mut self, guard: &str) {
        let d = self.rnd(6);
        let a = self.rnd(7);
        let ops = ["add", "sub", "mul.lo", "xor", "and", "or", "shl", "shr", "min", "max", "mad.lo"];
        let op = ops[self.rnd(ops.len() as u32) as usize];
        let b = if self.rnd(3) == 0 {
            format!("{}", if op == "shl" || op == "shr" { self.rnd(40) } else { self.rnd(1000) })
        } else {
            format!("r{}", self.rnd(7))
        };
        if op == "mad.lo" {
            let c = self.rnd(7);
            self.line(&format!("{guard}mad.lo.u32 r{d}, r{a}, {b}, r{c}"));
        } else {
            self.line(&format!("{guard}{op}.u32 r{d}, r{a}, {b}"));
        }
    }
    /// A shuffle or vote, possibly guarded.
    fn collective(&mut self) {
        let g = if self.rnd(3) == 0 { self.cond(5) } else { String::new() };
        let d = self.rnd(6);
        let a = self.rnd(7);
        match self.rnd(6) {
            0..=3 => {
                let mode = ["idx", "up", "down", "xor"][self.rnd(4) as usize];
                let b = match self.rnd(3) {
                    0 => format!("{}", self.rnd(70)),
                    1 => {
                        let x = self.rnd(7);
                        self.line(&format!("and r7, r{x}, 63"));
                        "r7".to_string()
                    }
                    _ => {
                        self.line("mov r7, %laneid");
                        let k = self.rnd(5);
                        self.line(&format!("add r7, r7, {k}"));
                        "r7".to_string()
                    }
                };
                self.line(&format!("{g}shfl.{mode}.b32 r{d}, r{a}, {b}"));
            }
            4 => {
                self.cond(6);
                self.line(&format!("{g}vote.ballot.b32 r{d}, p6"));
            }
            _ => {
                self.cond(6);
                let mode = ["any", "all"][self.rnd(2) as usize];
                self.line(&format!("{g}vote.{mode}.pred p7, p6"));
                self.line(&format!("selp.u32 r{d}, 7, r{d}, p7"));
            }
        }
    }
    fn block(&mut self, depth: u32, loops: &[(u32, u32)], n: u32) {
        for _ in 0..n {
            self.stmt(depth, loops);
        }
    }
    fn stmt(&mut self, depth: u32, loops: &[(u32, u32)]) {
        let deep = depth >= 4;
        match self.rnd(22) {
            0..=6 => self.alu(""),
            7 => {
                let g = self.cond(0);
                self.alu(&g);
            }
            8..=10 if !deep => {
                let g = self.cond(1);
                let (le, lj) = (self.label(), self.label());
                self.line(&format!("{g}bra L{le}"));
                let n = 1 + self.rnd(3);
                self.block(depth + 1, loops, n);
                if self.rnd(2) == 0 {
                    self.line(&format!("bra L{lj}"));
                    self.line(&format!("L{le}:"));
                    let n = 1 + self.rnd(3);
                    self.block(depth + 1, loops, n);
                    self.line(&format!("L{lj}:"));
                } else {
                    self.line(&format!("L{le}:"));
                }
            }
            11 | 12 if !deep && loops.len() < 3 => {
                let ctr = 10 + loops.len() as u32;
                let (top, cont, end) = (self.label(), self.label(), self.label());
                let a = self.rnd(7);
                self.line(&format!("and r{ctr}, r{a}, 7"));
                self.line(&format!("L{top}:"));
                self.line(&format!("setp.eq.u32 p2, r{ctr}, 0"));
                self.line(&format!("@p2 bra L{end}"));
                let mut inner = loops.to_vec();
                inner.push((cont, end));
                let n = 1 + self.rnd(4);
                self.block(depth + 1, &inner, n);
                self.line(&format!("L{cont}:"));
                self.line(&format!("sub.u32 r{ctr}, r{ctr}, 1"));
                self.line(&format!("bra L{top}"));
                self.line(&format!("L{end}:"));
            }
            13 | 14 if !loops.is_empty() && !self.coll => {
                let (cont, end) = *loops.last().unwrap();
                let g = self.cond(3);
                let t = if self.rnd(2) == 0 { cont } else { end };
                self.line(&format!("{g}bra L{t}"));
            }
            15 if !self.coll || (depth == 0 && loops.is_empty()) => {
                let g = self.cond(4);
                if self.rnd(2) == 0 && !self.coll {
                    let skip = self.label();
                    let inv = if g.starts_with("@!") { g.replacen("@!", "@", 1) } else { g.replacen('@', "@!", 1) };
                    self.line(&format!("{inv}bra L{skip}"));
                    self.store_state("");
                    self.line("exit");
                    self.line(&format!("L{skip}:"));
                } else {
                    self.store_state(&g);
                    self.line(&format!("{g}exit"));
                }
            }
            16 if self.bars && (!self.coll || (depth == 0 && loops.is_empty())) => self.line("bar.sync"),
            17 | 18 if self.coll && (self.coll_loops || loops.is_empty()) => self.collective(),
            _ => self.alu(""),
        }
    }
}

fn gen_kernel(seed: u64, coll: bool, bars: bool, coll_loops: bool) -> String {
    let mut g = G {
        seed: seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1,
        out: String::new(),
        labels: 0,
        sites: 0,
        coll,
        bars,
        coll_loops,
    };
    g.line("ld.param r8, [0]\nld.param r7, [1]\nmov r6, %tid.x\nmad.lo.u32 r6, %ctaid.x, %ntid.x, r6");
    g.line("shl r9, r6, 2\nadd r7, r7, r9\nld.global.u32 r0, [r7]\nshl r9, r6, 5\nadd r9, r9, r8");
    g.line("mul.lo.u32 r1, r0, 2654435761\nxor r1, r1, r6\nshr.u32 r2, r0, 7\nadd r3, r6, 17\nmov r4, 0\nmov r5, 1");
    let n = 4 + g.rnd(8);
    g.block(0, &[], n);
    g.store_state("");
    g.out
}

/// Launch as `Gpu::launch` does (derived configuration, logical warp size),
/// with the given host threads and with or without event skipping.
#[allow(clippy::too_many_arguments)]
fn launch_ex(
    cfg: &GpuConfig,
    k: &Kernel,
    grid: [u32; 3],
    block: [u32; 3],
    input: &[u32],
    out_words: usize,
    no_skip: bool,
    threads: u32,
) -> Result<(LaunchStats, Vec<u32>), String> {
    let mut c = cfg.clone();
    c.host_threads = threads;
    let mut g = Gpu::new(c.clone()).map_err(|e| e.to_string())?;
    let out = g.alloc(4 * out_words as u64);
    let inp = g.alloc(4 * input.len() as u64);
    g.write_u32s(inp, input);
    let eff = c.effective();
    let params = [out as u32, inp as u32];
    let mut e =
        sm::Engine::new(&eff, k, &params, grid, block, &mut g.mem, &g.allocations).map_err(|e| e.to_string())?;
    e.set_logical_warp(c.warp_size);
    e.no_skip = no_skip;
    let st = e.run().map_err(|e| e.to_string())?;
    Ok((st, g.read_u32s(out, out_words)))
}

/// The top-level statistics that differ between two launches.
fn diff(a: &LaunchStats, b: &LaunchStats) -> String {
    let (va, vb) = (serde_json::to_value(a).unwrap(), serde_json::to_value(b).unwrap());
    let (oa, ob) = (va.as_object().unwrap(), vb.as_object().unwrap());
    let mut out = Vec::new();
    for (k, x) in oa {
        if Some(x) != ob.get(k) {
            let s = |v: &serde_json::Value| v.to_string().chars().take(200).collect::<String>();
            out.push(format!("{k}: {} vs {}", s(x), s(&ob[k])));
        }
    }
    out.join("; ")
}

/// Every execution model on two presets, with random scheduling, dispatch,
/// timeline and MIMD parameters (ITS never yields: yields legitimately
/// change which lanes meet at a collective).
fn configs(seed: u64) -> Vec<(String, GpuConfig)> {
    let mut s = seed ^ 0x5555;
    let mut v = Vec::new();
    for p in ["edu-tiny", "edu-small"] {
        for model in [ExecModel::Simt, ExecModel::Its, ExecModel::Mimd] {
            let mut c = preset(p).unwrap();
            c.exec_model = model;
            c.scheduler = [SchedPolicy::Lrr, SchedPolicy::Gto, SchedPolicy::TwoLevel][(lcg(&mut s) % 3) as usize];
            c.two_level_active = 1 + lcg(&mut s) % 4;
            c.issue_width = 1 + lcg(&mut s) % 2;
            c.its.yield_backedges = 1_000_000;
            c.mimd.thread_policy =
                if lcg(&mut s).is_multiple_of(2) { MimdThreadPolicy::Rr } else { MimdThreadPolicy::Gto };
            c.mimd.coalesce_window = [0, 0, 4, 32][(lcg(&mut s) % 4) as usize];
            c.cta_dispatch_per_cycle = lcg(&mut s) % 3;
            c.kernel_launch_latency = [0, 1, 200][(lcg(&mut s) % 3) as usize];
            c.block_launch_latency = lcg(&mut s) % 12;
            c.atomic_unit = if lcg(&mut s).is_multiple_of(2) { AtomicUnit::Sector } else { AtomicUnit::Address };
            c.timeline_interval = [0, 0, 7, 100][(lcg(&mut s) % 4) as usize];
            c.max_cycles = 50_000_000;
            if lcg(&mut s).is_multiple_of(4) {
                c.warp_size = [4, 16, 64][(lcg(&mut s) % 3) as usize];
            }
            v.push((format!("{p}/{model:?}/{:?}/ws{}", c.scheduler, c.warp_size), c));
        }
    }
    v
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|s| s.parse().ok()).unwrap_or(default)
}

#[test]
fn random_kernels_agree_across_models_threads_and_event_skipping() {
    cf_campaign(0, 24);
}

#[test]
#[ignore]
fn fuzz_random_kernels() {
    cf_campaign(env_u64("FUZZ_START", 0), env_u64("FUZZ_SEEDS", 2000));
}

/// Random kernels `start..start + seeds`. Odd seeds use warp collectives
/// (in structured code, where SIMT, ITS and MIMD define the same result;
/// seeds 1 mod 4 put them inside loops too, which MIMD does not define as
/// SIMT does, so MIMD is then only checked for determinism). Even seeds are
/// checked against the scalar interpreter.
fn cf_campaign(start: u64, seeds: u64) {
    let threads_list = [1u32, 2, 3, 8];
    for seed in start..start + seeds {
        let coll = seed % 2 == 1;
        let bars = seed % 3 != 0;
        let coll_loops = seed % 4 == 1;
        let src = gen_kernel(seed, coll, bars, coll_loops);
        let k = Gpu::assemble(&src).unwrap_or_else(|e| panic!("seed {seed}: {e}\n{src}"));
        let mut s = seed + 1;
        let block = [72u32, 40, 33, 96][(seed % 4) as usize];
        let grid = 1 + (seed % 3) as u32;
        let n = block * grid;
        let input: Vec<u32> = (0..n).map(|_| lcg(&mut s)).collect();
        let want: Option<Vec<u32>> = if coll {
            None
        } else {
            let (out_base, in_base) = (GLOBAL_BASE as u32, GLOBAL_BASE as u32 + (32 * n).div_ceil(256) * 256 + 256);
            let mut mem = std::collections::HashMap::new();
            for (i, v) in input.iter().enumerate() {
                mem.insert(in_base + 4 * i as u32, *v);
            }
            for t in 0..n {
                scalar_run(&k, &[out_base, in_base], t % block, block, t / block, &mut mem);
            }
            Some((0..8 * n).map(|i| *mem.get(&(out_base + 4 * i)).unwrap_or(&0)).collect())
        };
        let mut by_ws: std::collections::HashMap<u32, Vec<u32>> = Default::default();
        let mut tinsts: Option<u64> = None;
        for (name, cfg) in configs(seed) {
            let mut reference: Option<(LaunchStats, Vec<u32>)> = None;
            // Without event skipping, then with 1, 2, 3 and 8 host threads.
            let variants = std::iter::once((true, 1)).chain(threads_list.iter().map(|&t| (false, t)));
            for (no_skip, threads) in variants {
                let r = launch_ex(&cfg, &k, [grid, 1, 1], [block, 1, 1], &input, 8 * n as usize, no_skip, threads)
                    .unwrap_or_else(|e| panic!("seed {seed} {name} no_skip={no_skip} t={threads}: {e}\n{src}"));
                match &reference {
                    None => reference = Some(r),
                    Some(rf) => {
                        assert!(
                            rf.1 == r.1 && rf.0 == r.0,
                            "seed {seed} {name} no_skip={no_skip} threads={threads}: {} / data equal={}",
                            diff(&rf.0, &r.0),
                            rf.1 == r.1
                        );
                    }
                }
            }
            let (st, got) = reference.unwrap();
            if let Some(w) = &want {
                if &got != w {
                    let t = (0..n as usize).find(|&t| got[8 * t..8 * t + 8] != w[8 * t..8 * t + 8]).unwrap();
                    panic!(
                        "seed {seed} on {name}: thread {t}: got {:x?} want {:x?}\n{}",
                        &got[8 * t..8 * t + 8],
                        &w[8 * t..8 * t + 8],
                        k.disasm()
                    );
                }
                match tinsts {
                    None => tinsts = Some(st.thread_insts),
                    Some(x) => assert_eq!(x, st.thread_insts, "seed {seed} {name} thread_insts"),
                }
            } else if !(coll_loops && cfg.exec_model == ExecModel::Mimd) {
                match by_ws.get(&cfg.warp_size) {
                    None => {
                        by_ws.insert(cfg.warp_size, got);
                    }
                    Some(prev) => {
                        if prev != &got {
                            let t = (0..n as usize).find(|&t| got[8 * t..8 * t + 8] != prev[8 * t..8 * t + 8]).unwrap();
                            panic!(
                                "seed {seed} coll on {name}: thread {t}: got {:x?} want {:x?}\n{}",
                                &got[8 * t..8 * t + 8],
                                &prev[8 * t..8 * t + 8],
                                k.disasm()
                            );
                        }
                    }
                }
            }
        }
    }
}

/// Random configurations must never panic or hang: they either run or are
/// rejected with an error.
#[test]
fn random_configurations_run_or_are_rejected() {
    config_campaign(40);
}

#[test]
#[ignore]
fn fuzz_random_configurations() {
    config_campaign(env_u64("FUZZ_SEEDS", 1000));
}

fn config_campaign(seeds: u64) {
    let kernels: Vec<Kernel> = [
        include_str!("../../../../examples/gpu/reduce_shared.simt"),
        include_str!("../../../../examples/gpu/histogram_atomic.simt"),
        include_str!("../../../../examples/gpu/warp_shuffle_reduce.simt"),
        include_str!("../../../../examples/gpu/divergence_demo.simt"),
    ]
    .iter()
    .map(|s| Gpu::assemble(s).unwrap())
    .collect();
    let mut ran = 0;
    for seed in 0..seeds {
        let mut s = seed * 7 + 3;
        let mut r = |n: u32| lcg(&mut s) % n;
        let mut c = preset(PRESETS[r(4) as usize]).unwrap();
        let pick = |r: &mut dyn FnMut(u32) -> u32, v: &[u32]| v[r(v.len() as u32) as usize];
        c.num_sms = pick(&mut r, &[1, 2, 3, 5, 16]);
        c.warp_size = pick(&mut r, &[1, 2, 3, 7, 8, 32, 33, 63, 64]);
        c.max_warps_per_sm = pick(&mut r, &[1, 2, 3, 8, 64, 200]);
        c.max_blocks_per_sm = pick(&mut r, &[1, 2, 7, 32]);
        c.schedulers_per_sm = pick(&mut r, &[1, 2, 3, 4, 7]);
        c.issue_width = pick(&mut r, &[1, 2, 3]);
        c.scheduler = [SchedPolicy::Lrr, SchedPolicy::Gto, SchedPolicy::TwoLevel][r(3) as usize];
        c.two_level_active = r(5);
        c.alu.units = pick(&mut r, &[1, 2, 3, 5]);
        c.alu.lanes = pick(&mut r, &[1, 3, 8, 16, 64]);
        c.alu.latency = r(10);
        c.sfu.units = pick(&mut r, &[1, 2, 3]);
        c.sfu.lanes = pick(&mut r, &[1, 2, 4]);
        c.sfu.latency = r(30);
        c.ldst.units = pick(&mut r, &[1, 2, 3, 5]);
        c.ldst.lanes = pick(&mut r, &[1, 4, 16, 32]);
        c.ldst.latency = r(4);
        c.int_div_latency = r(50);
        c.shfl_latency = r(10);
        c.shared_latency = r(40);
        c.shared_banks = pick(&mut r, &[1, 3, 16, 32, 64]);
        c.shared_bank_bytes = pick(&mut r, &[1, 4, 8, 3]);
        c.sector_bytes = pick(&mut r, &[4, 8, 16, 32]);
        c.atomic_serialize_cycles = r(10);
        c.atomic_unit = if r(2) == 0 { AtomicUnit::Sector } else { AtomicUnit::Address };
        c.block_launch_latency = r(20);
        c.cta_dispatch_per_cycle = r(4);
        c.kernel_launch_latency = r(300);
        c.l1.mshrs = pick(&mut r, &[1, 2, 4, 64]);
        c.l1.ports = pick(&mut r, &[1, 2, 4]);
        c.l2.mshrs = pick(&mut r, &[1, 2, 64]);
        c.l2.ports = pick(&mut r, &[1, 4]);
        c.warm_caches = r(2) == 0;
        c.timeline_interval = pick(&mut r, &[0, 1, 13, 1000]) as u64;
        c.max_cycles = 20_000_000;
        c.host_threads = pick(&mut r, &[0, 1, 2, 3, 8]);
        c.exec_model = [ExecModel::Simt, ExecModel::Its, ExecModel::Mimd][r(3) as usize];
        c.its.yield_backedges = pick(&mut r, &[0, 1, 2, 64]);
        c.mimd.cores_per_sm = pick(&mut r, &[0, 1, 3, 16]);
        c.mimd.threads_per_core = pick(&mut r, &[0, 1, 2, 64]);
        c.mimd.thread_policy = if r(2) == 0 { MimdThreadPolicy::Rr } else { MimdThreadPolicy::Gto };
        c.mimd.coalesce_window = pick(&mut r, &[0, 1, 8]);
        let ki = r(kernels.len() as u32) as usize;
        let block = pick(&mut r, &[1, 7, 32, 64, 100, 256]);
        let grid = pick(&mut r, &[1, 2, 5, 17]);
        let desc = format!("seed {seed}: {}", serde_json::to_string(&c).unwrap());
        let mut g = match Gpu::new(c.clone()) {
            Ok(g) => g,
            Err(_) => continue,
        };
        let n = block * grid;
        let a = g.alloc(4 * n as u64);
        let b = g.alloc(4 * 4096);
        let d: Vec<u32> = (0..n).map(|i| i.wrapping_mul(2654435761) % 4096).collect();
        g.write_u32s(a, &d);
        let params = match ki {
            1 => vec![a as u32, b as u32, n, 64],
            _ => vec![a as u32, b as u32, n],
        };
        let k = &kernels[ki];
        for _ in 0..2 {
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                g.launch(k, [grid, 1, 1], [block, 1, 1], &params)
            }));
            match res {
                Err(_) => panic!("panicked: {desc} kernel {ki} grid {grid} block {block}"),
                Ok(Err(e)) => {
                    let m = e.to_string();
                    assert!(
                        !m.contains("max_cycles") && !m.contains("deadlock"),
                        "{m}: {desc} kernel {ki} grid {grid} block {block}"
                    );
                }
                Ok(Ok(_)) => ran += 1,
            }
        }
    }
    assert!(ran >= seeds / 4, "only {ran} launches ran");
}

/// Extreme field values are rejected or accepted, never overflow.
#[test]
fn extreme_configurations_do_not_overflow() {
    let big = [0u32, 1, 3, 1 << 16, 1 << 26, u32::MAX / 2, u32::MAX];
    let mut s = 1u64;
    let mut ok = 0;
    for i in 0..2000 {
        let mut c = preset("edu-small").unwrap();
        let mut r = || big[(lcg(&mut s) % big.len() as u32) as usize];
        match i % 10 {
            0 => c.max_warps_per_sm = r(),
            1 => (c.alu.units, c.alu.lanes) = (r(), r()),
            2 => c.mimd.cores_per_sm = r(),
            3 => c.mimd.threads_per_core = r(),
            4 => c.schedulers_per_sm = r(),
            5 => c.max_blocks_per_sm = r(),
            6 => c.regs_per_sm = r(),
            7 => c.shared_banks = r(),
            8 => c.reg_alloc_granularity = r(),
            _ => c.issue_width = r(),
        }
        c.exec_model = [ExecModel::Simt, ExecModel::Its, ExecModel::Mimd][(lcg(&mut s) % 3) as usize];
        let desc = format!("{i}: {}", serde_json::to_string(&c).unwrap());
        let res = std::panic::catch_unwind(|| {
            let g = Gpu::new(c.clone())?;
            let k = Gpu::assemble("mov r1, %tid.x\nadd r2, r1, 1\n").unwrap();
            let _ = g.occupancy(&k, [64, 1, 1]);
            Ok::<_, SimError>(())
        });
        match res {
            Err(_) => panic!("panicked: {desc}"),
            Ok(Ok(())) => ok += 1,
            Ok(Err(_)) => {}
        }
    }
    assert!(ok > 100, "{ok} accepted");
}

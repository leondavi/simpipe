//! Timing validation of the SIMT GPU model: each test compares a measured
//! quantity with an analytic expectation (latency, throughput, Little's law,
//! bank-conflict degree, atomic serialization) or checks that the fast paths
//! (event skipping, parallel SMs) do not change any statistic.

use super::*;

macro_rules! example {
    ($name:literal) => {
        include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/gpu/", $name))
    };
}

/// Launch with event skipping on or off and a given number of host threads.
fn launch_with(
    g: &mut Gpu,
    k: &Kernel,
    grid: [u32; 3],
    block: [u32; 3],
    params: &[u32],
    no_skip: bool,
    threads: u32,
) -> LaunchStats {
    let mut cfg = g.cfg.clone();
    cfg.host_threads = threads;
    // As `Gpu::launch`: MIMD simulates its derived configuration.
    let eff = cfg.effective();
    let mut e = sm::Engine::new(&eff, k, params, grid, block, &mut g.mem, &g.allocations).unwrap();
    e.set_logical_warp(cfg.warp_size);
    e.no_skip = no_skip;
    e.run().unwrap_or_else(|err| panic!("{} {:?} no_skip={no_skip} threads={threads}: {err}", cfg.name, cfg.scheduler))
}

/// The top-level statistics that differ between two launches.
fn diff(a: &LaunchStats, b: &LaunchStats) -> String {
    let (va, vb) = (serde_json::to_value(a).unwrap(), serde_json::to_value(b).unwrap());
    let (oa, ob) = (va.as_object().unwrap(), vb.as_object().unwrap());
    let mut out = Vec::new();
    for (k, x) in oa {
        if Some(x) != ob.get(k) {
            let s = |v: &serde_json::Value| v.to_string().chars().take(300).collect::<String>();
            out.push(format!("{k}: {} vs {}", s(x), s(&ob[k])));
        }
    }
    out.join("; ")
}

/// A grid-stride streaming read: every thread loads `a[i + j*T]`, j < 4, per
/// iteration (four independent loads), T = total threads.
fn stream_read() -> Kernel {
    let mut s = String::from(
        ".kernel stream_read
        ld.param r0, [0]
        ld.param r1, [1]
        mov r4, %ctaid.x
        mov r5, %ntid.x
        mov r6, %tid.x
        mad.lo.u32 r7, r4, r5, r6
        mov r8, %nctaid.x
        mul.lo.u32 r9, r8, r5
        mov r20, 0
        LOOP:
        setp.ge.u32 p0, r7, r1
        @p0 bra DONE\n",
    );
    for j in 0..4 {
        s.push_str(&format!(
            "mad.lo.u32 r10, r9, {j}, r7\nshl r11, r10, 2\nadd r11, r11, r0\nld.global.u32 r{}, [r11]\n",
            12 + j
        ));
    }
    for j in 0..4 {
        s.push_str(&format!("add r20, r20, r{}\n", 12 + j));
    }
    s.push_str(
        "mad.lo.u32 r7, r9, 4, r7\nbra LOOP\nDONE:\nshl r11, r6, 2\nadd r11, r11, r0\nst.global.u32 [r11], r20\n",
    );
    Gpu::assemble(&s).unwrap()
}

/// Every statistic (timeline and cache/DRAM counters included) is the same
/// with and without event skipping, for every scheduling policy and execution
/// model, with and without a timeline (empty SMs are then not visited), and for
/// 1, 2 and 4 host threads.
#[test]
fn event_skipping_and_host_threads_do_not_change_results() {
    let n = 4096u32;
    let data: Vec<u32> = (0..n).map(|i| i.wrapping_mul(2654435761)).collect();
    type Params = fn(u64, u64, u64) -> Vec<u32>;
    let cases: [(&str, &str, [u32; 3], Params); 5] = [
        ("histogram_atomic", example!("histogram_atomic.simt"), [n / 256, 1, 1], |d, b, _| {
            vec![d as u32, b as u32, 4096, 64]
        }),
        ("reduce_shared", example!("reduce_shared.simt"), [n / 256, 1, 1], |d, b, _| vec![d as u32, b as u32, 4096]),
        ("vector_add", example!("vector_add.simt"), [n / 256, 1, 1], |d, b, c| {
            vec![d as u32, b as u32, c as u32, 4096]
        }),
        ("divergence_demo", example!("divergence_demo.simt"), [n / 256, 1, 1], |d, b, _| {
            vec![d as u32, b as u32, 4096]
        }),
        ("matmul_tiled", example!("matmul_tiled.simt"), [2, 2, 1], |d, b, c| vec![d as u32, b as u32, c as u32, 32]),
    ];
    for (name, src, grid, params) in cases {
        let k = Gpu::assemble(src).unwrap();
        let block = if name == "matmul_tiled" { [16, 16, 1] } else { [256, 1, 1] };
        for p in ["edu-tiny", "edu-small"] {
            let models = [
                (ExecModel::Simt, SchedPolicy::Lrr),
                (ExecModel::Simt, SchedPolicy::Gto),
                (ExecModel::Simt, SchedPolicy::TwoLevel),
                (ExecModel::Its, SchedPolicy::Gto),
                (ExecModel::Mimd, SchedPolicy::Gto),
            ];
            for (model, pol) in models {
                let mut reference: Option<LaunchStats> = None;
                // Without a timeline, SMs without warps are not visited at
                // all: every other statistic must still be the same.
                let runs = [(true, 1, 64), (false, 1, 64), (false, 2, 64), (false, 4, 64), (true, 1, 0), (false, 4, 0)];
                for (no_skip, threads, tl) in runs {
                    let mut cfg = preset(p).unwrap();
                    cfg.scheduler = pol;
                    cfg.exec_model = model;
                    cfg.timeline_interval = tl;
                    let mut g = Gpu::new(cfg).unwrap();
                    let (dd, db, dc) = (g.alloc(4 * n as u64), g.alloc(4 * n as u64), g.alloc(4 * n as u64));
                    g.write_u32s(dd, &data);
                    let s = launch_with(&mut g, &k, grid, block, &params(dd, db, dc), no_skip, threads);
                    match &reference {
                        None => reference = Some(s),
                        Some(r) => {
                            let mut r = r.clone();
                            if tl == 0 {
                                r.timeline.clear();
                                r.mem_timeline.clear();
                            }
                            assert!(
                                r == s,
                                "{name} {p} {model:?} {pol:?}: no_skip={no_skip} threads={threads} timeline={tl} differs: {}",
                                diff(&r, &s)
                            )
                        }
                    }
                }
            }
        }
    }
}

/// A configuration whose memory below the L1 is a pure latency: a slow L2
/// hit, a fast and wide DRAM and enough L2 MSHRs and ports never to queue.
fn pure_latency(mshrs: u32) -> GpuConfig {
    let mut c = preset("edu-small").unwrap();
    c.num_sms = 1;
    c.l1.mshrs = mshrs;
    c.l2.hit_latency = 500;
    c.l2.mshrs = 1 << 20;
    c.l2.ports = 1 << 12;
    let d = &mut c.dram;
    (d.t_cas, d.t_rcd, d.t_rp, d.t_ras, d.t_rrd, d.t_faw, d.overhead) = (1, 1, 1, 1, 0, 0, 0);
    d.bytes_per_cycle = 4096.0;
    d.banks = 64;
    c
}

/// Little's law: with at most `M` L1 misses in flight per SM and a miss
/// latency `L`, a streaming SM moves at most `M / L` sectors per cycle, and
/// approaches it with enough warps. Before misses were bounded, requests
/// waited for an MSHR only approximately and the SM exceeded the bound.
#[test]
fn outstanding_misses_obey_littles_law() {
    // Unloaded miss latency, measured with one lane.
    let mut g = Gpu::new(pure_latency(16)).unwrap();
    let buf = g.alloc(64);
    let lat_k = Gpu::assemble(
        ".kernel lat
        ld.param r0, [0]
        mov r1, %clock
        ld.global.u32 r2, [r0]
        add r3, r2, r1
        mov r4, %clock
        sub r4, r4, r1
        st.global.u32 [r0+4], r4",
    )
    .unwrap();
    g.launch(&lat_k, [1, 1, 1], [1, 1, 1], &[buf as u32]).unwrap();
    // %clock is read after the `add` that waited for the load: L + 2 cycles.
    let lat = g.read_u32s(buf + 4, 1)[0] as f64 - 2.0;
    assert!((520.0..560.0).contains(&lat), "miss latency {lat}");

    let k = stream_read();
    let n = 1u32 << 16;
    for m in [16u32, 64] {
        let mut g = Gpu::new(pure_latency(m)).unwrap();
        let a = g.alloc(4 * n as u64);
        let s = g.launch(&k, [1, 1, 1], [1024, 1, 1], &[a as u32, n]).unwrap();
        let sectors = (s.l1.misses - s.l1.mshr_merges) as f64;
        let rate = sectors / s.cycles as f64;
        let bound = m as f64 / lat;
        assert!(rate <= bound * 1.01, "M={m}: {rate:.4} sectors/cycle exceeds M/L = {bound:.4}");
        assert!(rate >= bound * 0.9, "M={m}: {rate:.4} sectors/cycle, expected about M/L = {bound:.4}");
        assert!(s.stalls.mem_throttle > 0, "M={m}: the LD/ST unit should be throttled");
    }
}

/// The throttled path is exact under event skipping and parallel SMs.
#[test]
fn memory_throttling_is_independent_of_event_skipping_and_threads() {
    let k = stream_read();
    let n = 1u32 << 14;
    let mut reference: Option<LaunchStats> = None;
    for (no_skip, threads) in [(true, 1), (false, 1), (false, 4)] {
        let mut cfg = preset("edu-small").unwrap();
        cfg.l1.mshrs = 16;
        cfg.timeline_interval = 50;
        let mut g = Gpu::new(cfg).unwrap();
        let a = g.alloc(4 * n as u64);
        let s = launch_with(&mut g, &k, [8, 1, 1], [256, 1, 1], &[a as u32, n], no_skip, threads);
        assert!(s.stalls.mem_throttle > 0);
        match &reference {
            None => reference = Some(s),
            Some(r) => assert!(*r == s, "no_skip={no_skip} threads={threads}: {}", diff(r, &s)),
        }
    }
}

/// Global atomics: lanes on the same address serialize at
/// `atomic_serialize_cycles` each, lanes on distinct addresses of one sector
/// share a pass, and warps on the same sector are processed one after
/// another. 512 warp-level atomics hit one sector (each thread issues 8
/// independent ones).
#[test]
fn atomic_serialization_counts_lanes_per_address() {
    let src = |addr: &str| {
        let mut s = format!(".kernel k\nld.param r0, [0]\n{addr}add r2, r2, r0\n");
        for i in 0..8 {
            s.push_str(&format!("atom.global.add.u32 r{}, [r2], 1\n", 10 + i));
        }
        s
    };
    let mut cycles = vec![];
    for (addr, passes) in [
        ("mov r2, 0\n", 32u64),                              // one address
        ("mov r2, %laneid\nand r2, r2, 7\nshl r2, r2, 2\n", 4), // 8 addresses x 4 lanes
        ("mov r2, %laneid\nand r2, r2, 7\nshl r2, r2, 2\nmov r3, %laneid\nshr.u32 r3, r3, 3\nshl r3, r3, 5\nadd r2, r2, r3\n", 1), // 4 sectors x 8 addresses
    ] {
        let mut g = gpu1();
        let a = g.alloc(4096);
        let s = g.launch(&Gpu::assemble(&src(addr)).unwrap(), [64, 1, 1], [32, 1, 1], &[a as u32]).unwrap();
        assert_eq!(g.read_u32s(a, 1)[0], (512 * passes) as u32);
        let ser = g.cfg.atomic_serialize_cycles as u64;
        let expect = 512 * passes * ser;
        let launch = g.cfg.kernel_launch_latency as u64;
        let busy = s.cycles - launch;
        assert!(busy >= expect && busy <= expect + expect / 10 + 600, "{passes} passes: {busy} cycles, expected ~{expect}");
        cycles.push(busy);
    }
}

fn gpu1() -> Gpu {
    let mut c = preset("edu-small").unwrap();
    c.num_sms = 1;
    Gpu::new(c).unwrap()
}

/// Shared memory is one bank array per SM serving one wavefront per cycle:
/// a warp access with conflict degree `d` occupies it for `d` cycles,
/// whichever LD/ST unit issued it. 8 warps x 64 loads at word stride `s`
/// need 512 * gcd(s, 32) cycles (512 for s = 1: the units issue one warp
/// per cycle per SM).
#[test]
fn shared_memory_bandwidth_is_per_sm() {
    for (stride, degree) in [(1u32, 1u64), (2, 2), (4, 4), (32, 32)] {
        let mut src =
            format!(".kernel k\n.shared 8192\nmov r1, %tid.x\nand r1, r1, 31\nmul.lo.u32 r2, r1, {}\n", stride * 4);
        for i in 0..64 {
            src.push_str(&format!("ld.shared.u32 r{}, [r2]\n", 3 + i % 16));
        }
        let mut c = preset("edu-small").unwrap();
        c.kernel_launch_latency = 0;
        c.block_launch_latency = 0;
        let mut g = Gpu::new(c).unwrap();
        let s = g.launch(&Gpu::assemble(&src).unwrap(), [1, 1, 1], [256, 1, 1], &[]).unwrap();
        assert_eq!(s.shared_bank_conflicts, 8 * 64 * (degree - 1));
        let expect = 8 * 64 * degree;
        assert!(
            s.cycles >= expect && s.cycles <= expect + 64,
            "stride {stride}: {} cycles, expected ~{expect}",
            s.cycles
        );
    }
}

/// Two-level scheduling: warps waiting at a barrier leave the active set even
/// when their stall is cached by event skipping. Before, a full active set of
/// barrier-waiting warps kept the rest of the block from ever running
/// (reduce_shared deadlocked at about cycle 1280 on edu-small).
#[test]
fn two_level_scheduler_does_not_deadlock_at_barriers() {
    let k = Gpu::assemble(example!("reduce_shared.simt")).unwrap();
    let n = 16384u32;
    for active in [1, 2, 8] {
        let mut cfg = preset("edu-small").unwrap();
        cfg.scheduler = SchedPolicy::TwoLevel;
        cfg.two_level_active = active;
        let mut g = Gpu::new(cfg).unwrap();
        let (din, dout) = (g.alloc(4 * n as u64), g.alloc(4));
        g.write_u32s(din, &vec![1; n as usize]);
        let s = g.launch(&k, [n / 256, 1, 1], [256, 1, 1], &[din as u32, dout as u32, n]).unwrap();
        assert_eq!(g.read_u32s(dout, 1)[0], n, "two_level_active = {active}");
        assert!(s.barriers > 0);
    }
}

/// `atomic_unit`: block `b` adds to address `b % 8` of one sector with all
/// 32 lanes (32 passes per warp instruction), 64 blocks x 8 atomics = 512
/// warp instructions. With one queue per sector they all take turns:
/// 512 x 32 x 4 = 65536 cycles. With one queue per address the 8 addresses
/// proceed in parallel: 65536 / 8 = 8192 cycles, plus one atomic round
/// trip per wave of resident blocks (8 waves of 8 blocks; a block retires
/// once its last atomic returns), which the sector case hides.
#[test]
fn atomic_unit_sets_the_serialization_granularity() {
    let mut src =
        String::from(".kernel k\nld.param r0, [0]\nmov r2, %ctaid.x\nand r2, r2, 7\nshl r2, r2, 2\nadd r2, r2, r0\n");
    for i in 0..8 {
        src.push_str(&format!("atom.global.add.u32 r{}, [r2], 1\n", 10 + i));
    }
    let k = Gpu::assemble(&src).unwrap();
    for (unit, expect) in [(AtomicUnit::Sector, 65536u64), (AtomicUnit::Address, 8192)] {
        let mut c = preset("edu-small").unwrap();
        c.num_sms = 1;
        c.atomic_unit = unit;
        let mut g = Gpu::new(c).unwrap();
        let a = g.alloc(4096);
        let s = g.launch(&k, [64, 1, 1], [32, 1, 1], &[a as u32]).unwrap();
        assert_eq!(g.read_u32s(a, 8), vec![8 * 8 * 32; 8]);
        let busy = s.cycles - g.cfg.kernel_launch_latency as u64;
        let slack = 8 * 250;
        assert!(busy >= expect && busy <= expect + slack, "{unit:?}: {busy} cycles, expected ~{expect}");
    }
}

/// Coalescing efficiency covers loads and stores only: a histogram with
/// perfectly coalesced loads and scattered atomics reports 100%.
#[test]
fn coalescing_efficiency_excludes_atomics() {
    let k = Gpu::assemble(example!("histogram_atomic.simt")).unwrap();
    let mut g = Gpu::new(preset("edu-small").unwrap()).unwrap();
    let n = 4096u32;
    let data: Vec<u32> = (0..n).map(|i| i.wrapping_mul(2654435761)).collect();
    let (dd, db) = (g.alloc(4 * n as u64), g.alloc(4 * 256));
    g.write_u32s(dd, &data);
    let s = g.launch(&k, [n / 256, 1, 1], [256, 1, 1], &[dd as u32, db as u32, n, 256]).unwrap();
    assert!(s.global_atomic_transactions > 0);
    assert_eq!(s.global_requested_bytes, 4 * n as u64);
    assert_eq!(s.global_transferred_bytes, 4 * n as u64);
    assert!((s.coalescing_efficiency - 1.0).abs() < 1e-12);
}

/// Atomics write: the sectors an atomic (or `red`) modifies at the L2 are
/// dirty and reach the DRAM, on eviction or in the end-of-launch write-back.
/// A 256-bin histogram (32 sectors of 32 bytes) writes exactly its 32
/// sectors, also on a sliced L2. They used to be read-only at the L2, so
/// the DRAM never saw an atomic's result.
#[test]
fn atomic_results_reach_the_dram() {
    let k = Gpu::assemble(example!("histogram_atomic.simt")).unwrap();
    let red = Gpu::assemble(
        &example!("histogram_atomic.simt").replace("atom.global.add.u32 r11, [r10], 1", "red.global.add.u32 [r10], 1"),
    )
    .unwrap();
    assert!(red.instrs.iter().any(|i| matches!(i.op, isa::Opcode::Red(..))), "the example's atomic was replaced");
    for p in ["edu-small", "research-medium"] {
        for kernel in [&k, &red] {
            let mut g = Gpu::new(preset(p).unwrap()).unwrap();
            let n = 64 * 256u32;
            let data: Vec<u32> = (0..n).map(|i| i.wrapping_mul(2654435761)).collect();
            let (dd, db) = (g.alloc(4 * n as u64), g.alloc(4 * 256));
            g.write_u32s(dd, &data);
            let s = g.launch(kernel, [n / 256, 1, 1], [256, 1, 1], &[dd as u32, db as u32, n, 256]).unwrap();
            assert!(s.global_atomic_transactions > 0);
            assert_eq!(s.dram.writes, 32, "{p} {}", kernel.name);
            assert_eq!(s.l2_flush_lines, 32, "{p}");
            assert_eq!(s.l2.writebacks, 32, "{p}");
            let mut want = vec![0u32; 256];
            for d in &data {
                want[(d % 256) as usize] += 1;
            }
            assert_eq!(g.read_u32s(db, 256), want, "{p} {}", kernel.name);
        }
    }
}

/// `warm_caches`: a second launch of the same kernel hits in the caches it
/// left; by default every launch starts cold and is identical.
#[test]
fn warm_caches_keep_contents_between_launches() {
    let k = Gpu::assemble(example!("vector_add.simt")).unwrap();
    let n = 4096u32;
    let run = |warm: bool| {
        let mut c = preset("edu-small").unwrap();
        c.warm_caches = warm;
        let mut g = Gpu::new(c).unwrap();
        let (a, b, d) = (g.alloc(4 * n as u64), g.alloc(4 * n as u64), g.alloc(4 * n as u64));
        let p = [a as u32, b as u32, d as u32, n];
        let first = g.launch(&k, [n / 256, 1, 1], [256, 1, 1], &p).unwrap();
        let second = g.launch(&k, [n / 256, 1, 1], [256, 1, 1], &p).unwrap();
        (first, second)
    };
    let (c1, c2) = run(false);
    assert_eq!(c1, c2);
    let (w1, w2) = run(true);
    assert_eq!(w1, c1, "the first launch starts cold either way");
    // 2 x 16 KB of inputs fit in the 512 KB L2: no DRAM reads the second time.
    assert_eq!(c2.dram.reads, 2 * 4 * n as u64 / 32);
    assert_eq!(w2.dram.reads, 0);
    assert!(w2.l2.hits > 0 && w2.cycles < c2.cycles);
    // The end-of-launch write-back left the lines clean: the second launch
    // dirties them again and writes the output once more, as a cold one does.
    assert_eq!(w2.dram.writes, 4 * n as u64 / 32);
    assert_eq!(w2.l2_flush_lines, 4 * n as u64 / 32);
}

/// DRAM traffic equals the analytic minimum, writes included: vector_add
/// reads two arrays and writes one, all of which fit in the L2, so every
/// output sector reaches the DRAM only through the write-back at the end of
/// the launch. Before it existed the DRAM saw no write at all.
#[test]
fn dram_traffic_equals_the_analytic_minimum() {
    let k = Gpu::assemble(example!("vector_add.simt")).unwrap();
    let n = 4096u32;
    let mut g = Gpu::new(preset("edu-small").unwrap()).unwrap();
    let (a, b, d) = (g.alloc(4 * n as u64), g.alloc(4 * n as u64), g.alloc(4 * n as u64));
    let s = g.launch(&k, [n / 256, 1, 1], [256, 1, 1], &[a as u32, b as u32, d as u32, n]).unwrap();
    let sectors = 4 * n as u64 / 32;
    assert_eq!(s.dram.reads, 2 * sectors);
    assert_eq!(s.dram.writes, sectors);
    assert_eq!(s.dram.bytes, 3 * 4 * n as u64);
    assert_eq!(s.l2_flush_lines, sectors);
    assert_eq!(s.l2.writebacks, sectors);
    // 16 KB at 64 B/cycle take at least 256 cycles of bus time after the end.
    let peak = g.cfg.dram.bytes_per_cycle * g.cfg.dram.channels as f64;
    assert!(s.l2_flush_cycles as f64 >= (4 * n) as f64 / peak, "flush {} cycles", s.l2_flush_cycles);
    // A kernel that stores nothing writes nothing back.
    let k = Gpu::assemble(".kernel noop\nmov r0, 1\n").unwrap();
    let s = g.launch(&k, [4, 1, 1], [64, 1, 1], &[]).unwrap();
    assert_eq!((s.dram.writes, s.l2_flush_lines, s.l2_flush_cycles), (0, 0, 0));
}

/// Streaming DRAM bandwidth does not collapse with the problem size: four
/// strided streams 256 KiB apart (`stream_read` with 64K threads) reached
/// 17.6 B/cycle at N = 2^19 against 37 at 2^21 while DRAM banks served
/// requests in arrival order (no row-hit-first scheduling).
#[test]
fn streaming_bandwidth_is_flat_in_the_problem_size() {
    let k = stream_read();
    let cfg = preset("edu-small").unwrap();
    let peak = cfg.dram.bytes_per_cycle * cfg.dram.channels as f64;
    let bw: Vec<f64> = (19..=21)
        .map(|e| {
            let n = 1u32 << e;
            let mut g = Gpu::new(cfg.clone()).unwrap();
            let a = g.alloc(4 * n as u64);
            let s = g.launch(&k, [256, 1, 1], [256, 1, 1], &[a as u32, n]).unwrap();
            s.dram.bytes as f64 / s.cycles as f64
        })
        .collect();
    let max = bw.iter().cloned().fold(0.0, f64::max);
    assert!(bw.iter().all(|&b| b > 0.85 * max && b > 0.55 * peak), "B/cycle vs N = 2^19..2^21: {bw:?} (peak {peak})");
}

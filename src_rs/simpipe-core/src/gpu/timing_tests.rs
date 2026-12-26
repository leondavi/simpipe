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
        ld.arg r0, [0]
        ld.arg r1, [1]
        mov r4, %wgid.x
        mov r5, %wgsize.x
        mov r6, %lid.x
        mad.u32 r7, r4, r5, r6
        mov r8, %nwg.x
        mul.u32 r9, r8, r5
        mov r20, 0
        LOOP:
        cmp.ge.u32 p0, r7, r1
        @p0 bra DONE\n",
    );
    for j in 0..4 {
        s.push_str(&format!(
            "mad.u32 r10, r9, {j}, r7\nshl r11, r10, 2\nadd r11, r11, r0\nld.global.u32 r{}, [r11]\n",
            12 + j
        ));
    }
    for j in 0..4 {
        s.push_str(&format!("add r20, r20, r{}\n", 12 + j));
    }
    s.push_str("mad.u32 r7, r9, 4, r7\nbra LOOP\nDONE:\nshl r11, r6, 2\nadd r11, r11, r0\nst.global.u32 [r11], r20\n");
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
        ld.arg r0, [0]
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
        let mut s = format!(".kernel k\nld.arg r0, [0]\n{addr}add r2, r2, r0\n");
        for i in 0..8 {
            s.push_str(&format!("atom.global.add.u32 r{}, [r2], 1\n", 10 + i));
        }
        s
    };
    let mut cycles = vec![];
    for (addr, passes) in [
        ("mov r2, 0\n", 32u64),                              // one address
        ("mov r2, %lane\nand r2, r2, 7\nshl r2, r2, 2\n", 4), // 8 addresses x 4 lanes
        ("mov r2, %lane\nand r2, r2, 7\nshl r2, r2, 2\nmov r3, %lane\nshr.u32 r3, r3, 3\nshl r3, r3, 5\nadd r2, r2, r3\n", 1), // 4 sectors x 8 addresses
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

/// Shared memory is one bank array per SM serving one round of bank accesses per cycle:
/// a warp access with conflict degree `d` occupies it for `d` cycles,
/// whichever LD/ST unit issued it. 8 warps x 64 loads at word stride `s`
/// need 512 * gcd(s, 32) cycles (512 for s = 1: the units issue one warp
/// per cycle per SM).
#[test]
fn shared_memory_bandwidth_is_per_sm() {
    for (stride, degree) in [(1u32, 1u64), (2, 2), (4, 4), (32, 32)] {
        let mut src =
            format!(".kernel k\n.local 8192\nmov r1, %lid.x\nand r1, r1, 31\nmul.u32 r2, r1, {}\n", stride * 4);
        for i in 0..64 {
            src.push_str(&format!("ld.local.u32 r{}, [r2]\n", 3 + i % 16));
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
        String::from(".kernel k\nld.arg r0, [0]\nmov r2, %wgid.x\nand r2, r2, 7\nshl r2, r2, 2\nadd r2, r2, r0\n");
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

/// The atomic serialization points of a launch stay bounded: one atomic
/// per thread on 65536 distinct addresses (one queue per address) keeps
/// only the points still busy (a point that is already free delays no
/// later atomic, so dropping it changes nothing), and every result is
/// correct.
#[test]
fn atomic_serialization_points_stay_bounded() {
    let src = ".kernel k\nld.param r0, [0]\nmov r1, %ctaid.x\nmov r2, %ntid.x\nmul.lo.u32 r1, r1, r2\nmov r3, %tid.x\n\
               add r1, r1, r3\nshl r1, r1, 2\nadd r1, r1, r0\natom.global.add.u32 r4, [r1], 1\n";
    let k = Gpu::assemble(src).unwrap();
    let n = 65536u32;
    for unit in [AtomicUnit::Address, AtomicUnit::Sector] {
        let mut c = preset("edu-small").unwrap();
        c.atomic_unit = unit;
        let mut g1 = Gpu::new(c.clone()).unwrap();
        let a1 = g1.alloc(4 * n as u64);
        let want = g1.launch(&k, [n / 256, 1, 1], [256, 1, 1], &[a1 as u32]).unwrap();
        let mut g2 = Gpu::new(c).unwrap();
        let a2 = g2.alloc(4 * n as u64);
        let params = [a2 as u32];
        let mut run = g2.begin_launch(&k, [n / 256, 1, 1], [256, 1, 1], &params).unwrap();
        let mut most = 0;
        while run.step(500).unwrap() {
            most = most.max(run.atomic_points());
        }
        assert!(most > 0 && most <= 8192, "{unit:?}: {most} points kept");
        assert_eq!(run.finish().unwrap().to_json(), want.to_json(), "{unit:?}");
        assert_eq!(g2.read_u32s(a2, n as usize), vec![1; n as usize]);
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

/// Atomics write: the sectors an atomic (or `atom.noret`) modifies at the L2 are
/// dirty and reach the DRAM, on eviction or in the end-of-launch write-back.
/// A 256-bin histogram (32 sectors of 32 bytes) writes exactly its 32
/// sectors, also on a sliced L2. They used to be read-only at the L2, so
/// the DRAM never saw an atomic's result.
#[test]
fn atomic_results_reach_the_dram() {
    let k = Gpu::assemble(example!("histogram_atomic.simt")).unwrap();
    let red = Gpu::assemble(
        &example!("histogram_atomic.simt")
            .replace("atom.global.add.u32 r11, [r10], 1", "atom.noret.global.add.u32 [r10], 1"),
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

/// Write-validate keeps track of the bytes a store wrote. Every thread
/// stores one word into its own 32-byte sector, then the SG reads whole
/// sectors back: each sector read was only partly written, so the L2 must
/// fetch it from DRAM (one DRAM read per sector read). When the stores
/// write whole sectors, the loads hit and the DRAM reads nothing. The L2
/// used to report the partly written sectors as hits without a fetch.
#[test]
fn partial_stores_do_not_validate_a_whole_sector() {
    let src = |stride: u32| {
        format!(
            "
            .kernel wv
            ld.arg r0, [0]
            mov r1, %lid.x
            shl r2, r1, {stride}
            add r2, r2, r0
            st.global.u32 [r2], r1
            barrier.wait
            shl r3, r1, 2
            add r3, r3, r0
            ld.global.u32 r4, [r3]
            add r4, r4, 1
            st.global.u32 [r3], r4
            "
        )
    };
    for p in ["edu-tiny", "research-medium"] {
        // Stride 32 bytes: 256 sectors with 4 bytes written; the loads read
        // the first 32 of them. Stride 4 bytes: 32 sectors fully written.
        for (shift, reads) in [(5u32, 32u64), (2, 0)] {
            let k = Gpu::assemble(&src(shift)).unwrap();
            let mut g = Gpu::new(preset(p).unwrap()).unwrap();
            let d = g.alloc(32 * 256);
            let s = g.launch(&k, [1, 1, 1], [256, 1, 1], &[d as u32]).unwrap();
            assert_eq!(s.dram.reads, reads, "{p} stride {}", 1 << shift);
            assert_eq!(s.l2.reads, 32, "{p}");
            // Hits: the second store (32 sectors) and the loads that found
            // their sector complete.
            assert_eq!(s.l2.hits, 32 + (32 - reads), "{p}");
            // Every sector a store touched is written back once.
            assert_eq!(s.dram.writes, if shift == 5 { 256 } else { 32 }, "{p}");
            let v = g.read_u32s(d, 8);
            assert_eq!(v[0], 1, "{p}");
        }
    }
}

/// Atomic requests carry their operands over the crossbar: 32 lanes adding
/// to 32 consecutive words make 4 sector requests of 8 + 8 x 4 bytes, and
/// the old values come back (8 x 4 bytes per sector); `cas` sends two
/// operands per lane, and `atom.noret` gets an 8-byte acknowledgement.
#[test]
fn atomics_carry_their_operands_over_the_crossbar() {
    let src = |op: &str| {
        format!(
            "
            .kernel at
            ld.arg r0, [0]
            mov r1, %lid.x
            shl r2, r1, 2
            add r2, r2, r0
            {op}
            "
        )
    };
    let cases = [
        ("atom.global.add.u32 r3, [r2], 1", 8 + 32, 32),
        ("atom.global.cas.b32 r3, [r2], 0, 1", 8 + 64, 32),
        ("atom.noret.global.add.u32 [r2], 1", 8 + 32, 8),
    ];
    for (op, req, resp) in cases {
        let mut c = preset("edu-small").unwrap();
        c.l2_slices = 2;
        let k = Gpu::assemble(&src(op)).unwrap();
        let mut g = Gpu::new(c).unwrap();
        let d = g.alloc(4 * 32);
        let s = g.launch(&k, [1, 1, 1], [32, 1, 1], &[d as u32]).unwrap();
        let x = &s.xbar;
        assert_eq!((x.requests, x.responses), (4, 4), "{op}");
        assert_eq!(x.request_bytes, 4 * req, "{op}");
        assert_eq!(x.response_bytes, 4 * resp, "{op}");
        assert_eq!(g.read_u32s(d, 32), vec![1; 32], "{op}");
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

/// CUs that sleep while full (more WGs waiting to be dispatched) are not
/// visited and schedulers that issued nothing repeat their last outcome:
/// with event skipping off, in steps of a few hundred cycles and with host
/// threads the statistics are the same.
#[test]
fn sleeping_cus_and_idle_schedulers_do_not_change_results() {
    let n = 16384u32;
    let data: Vec<u32> = (0..n).map(|i| i.wrapping_mul(2654435761)).collect();
    type Params = fn(u64, u64, u64) -> Vec<u32>;
    let cases: [(&str, [u32; 3], [u32; 3], Params); 3] = [
        (example!("matmul_tiled.simt"), [8, 8, 1], [16, 16, 1], |d, b, c| vec![d as u32, b as u32, c as u32, 128]),
        (example!("reduce_shared.simt"), [64, 1, 1], [256, 1, 1], |d, b, _| vec![d as u32, b as u32, 16384]),
        (example!("histogram_atomic.simt"), [64, 1, 1], [256, 1, 1], |d, b, _| vec![d as u32, b as u32, 16384, 64]),
    ];
    for (src, grid, block, params) in cases {
        let k = Gpu::assemble(src).unwrap();
        for p in ["edu-tiny", "edu-small"] {
            for pol in [SchedPolicy::Gto, SchedPolicy::Lrr, SchedPolicy::TwoLevel] {
                let mut cfg = preset(p).unwrap();
                cfg.scheduler = pol;
                let fresh = || {
                    let mut g = Gpu::new(cfg.clone()).unwrap();
                    let bufs = (g.alloc(4 * n as u64), g.alloc(4 * n as u64), g.alloc(4 * n as u64));
                    g.write_u32s(bufs.0, &data);
                    (g, bufs)
                };
                let (mut g, (d, b, c)) = fresh();
                let reference = launch_with(&mut g, &k, grid, block, &params(d, b, c), true, 1);
                for threads in [1, 3] {
                    let (mut g, (d, b, c)) = fresh();
                    let s = launch_with(&mut g, &k, grid, block, &params(d, b, c), false, threads);
                    assert!(reference == s, "{p} {pol:?} threads={threads}: {}", diff(&reference, &s));
                }
                // Stepped: every step ends inside sleeping stretches.
                let (mut g, (d, b, c)) = fresh();
                let mut c2 = g.cfg.clone();
                c2.host_threads = 1;
                let mut e =
                    sm::Engine::new(&c2, &k, &params(d, b, c), grid, block, &mut g.mem, &g.allocations).unwrap();
                e.set_logical_warp(c2.warp_size);
                let mut run = e.start();
                let mut limit = 0;
                while !run.advance(limit, false).unwrap() {
                    // Statistics between steps see every cycle simulated.
                    assert_eq!(run.stats().cycles, run.cycle());
                    limit += 331;
                }
                let (s, _) = run.finish().unwrap();
                assert!(reference == s, "{p} {pol:?} stepped: {}", diff(&reference, &s));
            }
        }
    }
}

/// A unit narrower than the SG takes ceil(SG size / lanes) passes: a
/// dependent instruction cannot start on a second unit before the first
/// one's results are complete, even when `latency` is shorter than the
/// passes.
#[test]
fn results_wait_for_every_pass_of_a_narrow_unit() {
    let chain = |n: u32| {
        let mut src = String::from(".kernel chain\n    ld.arg r1, [0]\n    mov r0, 1\n");
        for _ in 0..n {
            src.push_str("    add.u32 r0, r0, 1\n");
        }
        src.push_str("    st.global.u32 [r1], r0\n");
        Gpu::assemble(&src).unwrap()
    };
    let run = |lanes: u32, n: u32| {
        let mut cfg = preset("edu-tiny").unwrap();
        cfg.schedulers_per_sm = 1;
        cfg.alu = config::PipeConfig { units: 2, lanes, latency: 4 };
        let mut g = Gpu::new(cfg).unwrap();
        let out = g.alloc(4);
        let st = g.launch(&chain(n), [1, 1, 1], [8, 1, 1], &[out as u32]).unwrap();
        assert_eq!(g.read_u32s(out, 1), [1 + n]);
        st.cycles
    };
    // Cycles per dependent add, from the difference of two chain lengths.
    let per = |lanes: u32| (run(lanes, 128) - run(lanes, 64)) as f64 / 64.0;
    // SG size 8. One lane: 8 passes, so 8 cycles per dependent add (the
    // second unit is free after 4, the result is not).
    assert_eq!(per(1), 8.0);
    // Eight lanes: one pass, the latency of 4 cycles.
    assert_eq!(per(8), 4.0);
}

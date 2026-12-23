//! End-to-end tests of the SIMT GPU model (functional results and timing sanity).

use super::*;

macro_rules! example {
    ($name:literal) => {
        include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/gpu/", $name))
    };
}

fn gpu(p: &str) -> Gpu {
    Gpu::from_preset(p).unwrap()
}

fn lcg(seed: &mut u64) -> u32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (*seed >> 33) as u32
}

#[test]
fn vector_add() {
    let k = Gpu::assemble(example!("vector_add.simt")).unwrap();
    for p in PRESETS {
        let mut g = gpu(p);
        let n = 1000u32;
        let a: Vec<f32> = (0..n).map(|i| i as f32 * 0.5).collect();
        let b: Vec<f32> = (0..n).map(|i| 1000.0 - i as f32).collect();
        let (da, db, dc) = (g.alloc(4 * n as u64), g.alloc(4 * n as u64), g.alloc(4 * n as u64));
        g.write_f32s(da, &a);
        g.write_f32s(db, &b);
        let s = g.launch(&k, [n.div_ceil(256), 1, 1], [256, 1, 1], &[da as u32, db as u32, dc as u32, n]).unwrap();
        let c = g.read_f32s(dc, n as usize);
        for i in 0..n as usize {
            assert_eq!(c[i], a[i] + b[i], "preset {p} element {i}");
        }
        assert!(s.coalescing_efficiency > 0.99, "{p}: {}", s.coalescing_efficiency);
        assert!(s.cycles > 0 && s.ipc > 0.0);
        assert_eq!(s.stalls.issued, s.warp_insts);
        let slots = s.cycles * (g.cfg.num_sms * g.cfg.schedulers_per_sm * g.cfg.issue_width) as u64;
        assert_eq!(s.stalls.total(), slots, "every issue slot is accounted for ({p})");
    }
}

#[test]
fn saxpy() {
    let k = Gpu::assemble(example!("saxpy.simt")).unwrap();
    let mut g = gpu("edu-small");
    let n = 4096u32;
    let x: Vec<f32> = (0..n).map(|i| (i % 97) as f32 * 0.25).collect();
    let y: Vec<f32> = (0..n).map(|i| (i % 13) as f32 - 6.0).collect();
    let (dx, dy) = (g.alloc(4 * n as u64), g.alloc(4 * n as u64));
    g.write_f32s(dx, &x);
    g.write_f32s(dy, &y);
    let a = 2.5f32;
    let s = g.launch(&k, [n / 256, 1, 1], [256, 1, 1], &[n, a.to_bits(), dx as u32, dy as u32]).unwrap();
    let out = g.read_f32s(dy, n as usize);
    for i in 0..n as usize {
        assert_eq!(out[i], a.mul_add(x[i], y[i]));
    }
    assert_eq!(s.global_load_insts, 2 * (n as u64 / 32));
    assert_eq!(s.global_store_insts, n as u64 / 32);
    // memory-bound: memory stalls dominate the non-issue slots
    assert!(s.stalls.memory > s.stalls.scoreboard, "{}", s.summary());
}

#[test]
fn reduce_shared() {
    let k = Gpu::assemble(example!("reduce_shared.simt")).unwrap();
    let mut g = gpu("edu-small");
    let n = 10_000u32;
    let mut seed = 7;
    let data: Vec<u32> = (0..n).map(|_| lcg(&mut seed) % 1000).collect();
    let (din, dout) = (g.alloc(4 * n as u64), g.alloc(4));
    g.write_u32s(din, &data);
    let s = g.launch(&k, [n.div_ceil(256), 1, 1], [256, 1, 1], &[din as u32, dout as u32, n]).unwrap();
    assert_eq!(g.read_u32s(dout, 1)[0], data.iter().sum::<u32>());
    assert_eq!(s.shared_bank_conflicts, 0, "sequential addressing is conflict free");
    assert!(s.barriers >= n.div_ceil(256) as u64 * 9);
    assert!(s.divergent_branches > 0);
    assert!(s.stalls.barrier > 0);
}

#[test]
fn bank_conflicts_stride() {
    let src = |stride: u32| {
        format!(
            ".kernel k\n.shared 16384\nmov r0, %tid.x\nmul.lo.u32 r1, r0, {}\nst.shared.u32 [r1], r0\nld.shared.u32 r2, [r1]\n",
            stride * 4
        )
    };
    let mut g = gpu("edu-small");
    let s1 = g.launch(&Gpu::assemble(&src(1)).unwrap(), [1, 1, 1], [32, 1, 1], &[]).unwrap();
    let s2 = g.launch(&Gpu::assemble(&src(2)).unwrap(), [1, 1, 1], [32, 1, 1], &[]).unwrap();
    let s32 = g.launch(&Gpu::assemble(&src(32)).unwrap(), [1, 1, 1], [32, 1, 1], &[]).unwrap();
    assert_eq!(s1.shared_bank_conflicts, 0);
    assert_eq!(s2.shared_bank_conflicts, 2, "stride 2: 2-way conflict on st and ld");
    assert_eq!(s32.shared_bank_conflicts, 2 * 31, "stride 32: 32-way conflict on st and ld");
    assert!(s32.cycles > s1.cycles + 50);
    // broadcast: all lanes read the same word -> no conflict
    let b = Gpu::assemble(".kernel k\n.shared 64\nld.shared.u32 r1, [16]\n").unwrap();
    assert_eq!(g.launch(&b, [1, 1, 1], [32, 1, 1], &[]).unwrap().shared_bank_conflicts, 0);
}

#[test]
fn divergence() {
    let k = Gpu::assemble(example!("divergence_demo.simt")).unwrap();
    let mut g = gpu("edu-small");
    let n = 256u32;
    let d = g.alloc(4 * n as u64);
    let s = g.launch(&k, [2, 1, 1], [128, 1, 1], &[d as u32]).unwrap();
    let out = g.read_u32s(d, n as usize);
    for (i, v) in out.iter().enumerate() {
        assert_eq!(*v, if i % 2 == 0 { 40 } else { 24 }, "thread {i}");
    }
    assert_eq!(s.divergent_branches, (n / 32) as u64);
    // Exact SIMD efficiency: 9 full-mask insts before the branch (incl. the
    // branch), 9 half-mask insts on the odd path (8 adds + bra), 8 half-mask
    // on the even path, then 4 full-mask insts after JOIN.
    let full = 9.0 + 4.0;
    let half = 17.0;
    let expect = (full + half * 0.5) / (full + half);
    assert!((s.simd_efficiency - expect).abs() < 1e-9, "{} vs {}", s.simd_efficiency, expect);

    // A long divergent region: efficiency approaches 0.5.
    let mut src = String::from("mov r1, %laneid\nand r2, r1, 1\nsetp.eq.u32 p0, r2, 0\n@p0 bra E\n");
    for _ in 0..200 {
        src.push_str("add r3, r3, 1\n");
    }
    src.push_str("bra J\nE:\n");
    for _ in 0..200 {
        src.push_str("add r3, r3, 2\n");
    }
    src.push_str("J:\nexit\n");
    let s = g.launch(&Gpu::assemble(&src).unwrap(), [1, 1, 1], [32, 1, 1], &[]).unwrap();
    assert!(s.simd_efficiency > 0.5 && s.simd_efficiency < 0.52, "{}", s.simd_efficiency);
}

#[test]
fn nested_divergence_and_loops() {
    // Each lane loops laneid times (data-dependent trip counts), with a
    // nested if inside; checks the reconvergence stack on loops.
    let src = "
        ld.param r0, [0]
        mov r1, %laneid
        mov r2, 0          // i
        mov r3, 0          // acc
    LOOP:
        setp.ge.u32 p0, r2, r1
        @p0 bra END
        and r4, r2, 1
        setp.eq.u32 p1, r4, 0
        @p1 bra EV
        add r3, r3, 100
        bra NEXT
    EV:
        add r3, r3, 1
    NEXT:
        add r2, r2, 1
        bra LOOP
    END:
        shl r5, r1, 2
        add r5, r5, r0
        st.global.u32 [r5], r3
    ";
    let k = Gpu::assemble(src).unwrap();
    let mut g = gpu("edu-small");
    let d = g.alloc(128);
    g.launch(&k, [1, 1, 1], [32, 1, 1], &[d as u32]).unwrap();
    let out = g.read_u32s(d, 32);
    for lane in 0..32u32 {
        let evens = lane.div_ceil(2);
        let odds = lane / 2;
        assert_eq!(out[lane as usize], evens + 100 * odds, "lane {lane}");
    }
}

fn matmul(g: &mut Gpu, k: &Kernel, n: u32) -> (Vec<f32>, LaunchStats) {
    let a: Vec<f32> = (0..n * n).map(|i| ((i * 7) % 11) as f32 - 5.0).collect();
    let b: Vec<f32> = (0..n * n).map(|i| ((i * 3) % 5) as f32 * 0.5).collect();
    let bytes = 4 * (n * n) as u64;
    g.free_all();
    let (da, db, dc) = (g.alloc(bytes), g.alloc(bytes), g.alloc(bytes));
    g.write_f32s(da, &a);
    g.write_f32s(db, &b);
    let s =
        g.launch(k, [n.div_ceil(16), n.div_ceil(16), 1], [16, 16, 1], &[da as u32, db as u32, dc as u32, n]).unwrap();
    let c = g.read_f32s(dc, (n * n) as usize);
    for r in 0..n as usize {
        for col in 0..n as usize {
            let mut acc = 0f32;
            for kk in 0..n as usize {
                acc = a[r * n as usize + kk].mul_add(b[kk * n as usize + col], acc);
            }
            assert_eq!(c[r * n as usize + col], acc, "C[{r}][{col}]");
        }
    }
    (c, s)
}

#[test]
fn matmul_naive_vs_tiled() {
    let naive = Gpu::assemble(example!("matmul_naive.simt")).unwrap();
    let tiled = Gpu::assemble(example!("matmul_tiled.simt")).unwrap();
    let mut g = gpu("edu-small");
    let n = 64;
    let (_, sn) = matmul(&mut g, &naive, n);
    let (_, st) = matmul(&mut g, &tiled, n);
    assert!(
        st.global_load_transactions * 7 < sn.global_load_transactions,
        "tiled {} vs naive {}",
        st.global_load_transactions,
        sn.global_load_transactions
    );
    assert!(st.l1.accesses < sn.l1.accesses);
    assert!(st.shared_insts > 0 && st.barriers > 0);
    assert_eq!(st.shared_bank_conflicts, 0);
    assert!(st.cycles < sn.cycles, "tiled {} naive {}", st.cycles, sn.cycles);
}

#[test]
fn warp_shuffle_reduce() {
    let k = Gpu::assemble(example!("warp_shuffle_reduce.simt")).unwrap();
    for p in ["edu-tiny", "edu-small"] {
        let mut g = gpu(p);
        let n = 3000u32;
        let data: Vec<u32> = (0..n).map(|i| i % 17).collect();
        let (din, dout) = (g.alloc(4 * n as u64), g.alloc(4));
        g.write_u32s(din, &data);
        let s = g.launch(&k, [n.div_ceil(256), 1, 1], [256, 1, 1], &[din as u32, dout as u32, n]).unwrap();
        assert_eq!(g.read_u32s(dout, 1)[0], data.iter().sum::<u32>(), "preset {p}");
        assert_eq!(s.shared_insts, 0);
    }
}

#[test]
fn histogram_atomics() {
    let k = Gpu::assemble(example!("histogram_atomic.simt")).unwrap();
    let mut g = gpu("edu-small");
    let n = 5000u32;
    let nbins = 16u32;
    let mut seed = 99;
    let data: Vec<u32> = (0..n).map(|_| lcg(&mut seed)).collect();
    let (dd, db) = (g.alloc(4 * n as u64), g.alloc(4 * nbins as u64));
    g.write_u32s(dd, &data);
    let s = g.launch(&k, [n.div_ceil(256), 1, 1], [256, 1, 1], &[dd as u32, db as u32, n, nbins]).unwrap();
    let mut expect = vec![0u32; nbins as usize];
    for v in &data {
        expect[(v % nbins) as usize] += 1;
    }
    assert_eq!(g.read_u32s(db, nbins as usize), expect);
    assert_eq!(s.atomic_insts, (n.div_ceil(32)) as u64);
    // Loads: contiguous 4-byte elements, 8 per 32-byte sector. Atomics: one
    // transaction per distinct sector of bins touched by each warp.
    assert_eq!(s.global_load_transactions, n.div_ceil(8) as u64);
    let atom_sectors: u64 = data
        .chunks(32)
        .map(|w| {
            let mut sec: Vec<u32> = w.iter().map(|v| (v % nbins) / 8).collect();
            sec.sort_unstable();
            sec.dedup();
            sec.len() as u64
        })
        .sum();
    assert_eq!(s.global_atomic_transactions, atom_sectors);
}

#[test]
fn shared_atomics_votes_and_misc_ops() {
    let src = "
        .kernel misc
        .shared 64
        ld.param r0, [0]
        mov r1, %laneid
        atom.shared.add.u32 r2, [0], 1        // count lanes
        bar.sync
        ld.shared.u32 r3, [0]
        and r4, r1, 3
        setp.eq.u32 p0, r4, 0
        vote.ballot.b32 r5, p0
        vote.any.pred p1, p0
        vote.all.pred p2, p0
        selp.u32 r6, 1, 0, p1
        selp.u32 r7, 1, 0, p2
        cvt.f32.u32 r8, r1
        sqrt.approx.f32 r9, r8
        cvt.rni.s32.f32 r10, r9
        mov.s32 r11, -7
        shr.s32 r12, r11, 1
        div.s32 r13, r11, 2
        rem.s32 r14, r11, 2
        mul.hi.u32 r15, r1, 0x80000000
        shl r20, r1, 5                        // 8 words per lane
        add r20, r20, r0
        st.global.u32 [r20], r3
        st.global.u32 [r20+4], r5
        st.global.u32 [r20+8], r6
        st.global.u32 [r20+12], r7
        st.global.u32 [r20+16], r10
        st.global.u32 [r20+20], r12
        st.global.u32 [r20+24], r13
        st.global.u32 [r20+28], r14
    ";
    let k = Gpu::assemble(src).unwrap();
    let mut g = gpu("edu-small");
    let d = g.alloc(32 * 32);
    g.launch(&k, [1, 1, 1], [32, 1, 1], &[d as u32]).unwrap();
    let out = g.read_u32s(d, 32 * 8);
    for lane in 0..32usize {
        let o = &out[lane * 8..lane * 8 + 8];
        assert_eq!(o[0], 32);
        assert_eq!(o[1], 0x1111_1111);
        assert_eq!((o[2], o[3]), (1, 0));
        assert_eq!(o[4] as i32, (lane as f32).sqrt().round_ties_even() as i32);
        assert_eq!(o[5] as i32, -4);
        assert_eq!(o[6] as i32, -3);
        assert_eq!(o[7] as i32, -1);
    }
}

#[test]
fn dependent_chain_timing() {
    // One warp, N dependent ALU ops: each waits the full ALU latency.
    let n = 200;
    let mut src = String::from("mov r1, 1\n");
    for _ in 0..n {
        src.push_str("add r1, r1, 1\n");
    }
    let k = Gpu::assemble(&src).unwrap();
    let mut g = gpu("edu-small");
    let lat = g.cfg.alu.latency as u64;
    let launch = g.cfg.kernel_launch_latency as u64;
    let s = g.launch(&k, [1, 1, 1], [32, 1, 1], &[]).unwrap();
    let expect = launch + n as u64 * lat;
    assert!(s.cycles >= expect && s.cycles <= expect + 40, "cycles {} expected ~{}", s.cycles, expect);
    assert!(s.stalls.scoreboard > s.stalls.memory);
    // Independent ops are limited by pipeline throughput instead.
    let mut src = String::new();
    for i in 0..n {
        src.push_str(&format!("add r{}, r0, 1\n", 1 + i % 32));
    }
    let k = Gpu::assemble(&src).unwrap();
    let s2 = g.launch(&k, [1, 1, 1], [32, 1, 1], &[]).unwrap();
    let ii = (g.cfg.warp_size / g.cfg.alu.lanes) as u64;
    let expect = launch + n as u64 * ii;
    assert!(s2.cycles >= expect && s2.cycles <= expect + 40, "{}", s2.cycles);
}

#[test]
fn coalesced_vs_strided() {
    let src = |stride: u32| {
        format!(
            ".kernel k\nld.param r0, [0]\nmov r1, %tid.x\nmul.lo.u32 r2, r1, {}\nadd r2, r2, r0\nld.global.u32 r3, [r2]\nadd r3, r3, 1\n",
            stride * 4
        )
    };
    let mut g = gpu("edu-small");
    let d = g.alloc(32 * 32 * 4 * 8);
    let c = g.launch(&Gpu::assemble(&src(1)).unwrap(), [1, 1, 1], [256, 1, 1], &[d as u32]).unwrap();
    let s = g.launch(&Gpu::assemble(&src(32)).unwrap(), [1, 1, 1], [256, 1, 1], &[d as u32]).unwrap();
    // 32 lanes * 4B = 128B = 4 sectors per warp coalesced; stride 128B => 32 sectors.
    assert_eq!(c.global_load_transactions, 8 * 4);
    assert_eq!(s.global_load_transactions, 8 * 32);
    assert!((c.coalescing_efficiency - 1.0).abs() < 1e-9);
    assert!((s.coalescing_efficiency - 0.125).abs() < 1e-9);
    assert!(s.cycles > c.cycles);
}

#[test]
fn occupancy_limits() {
    let mut g = gpu("edu-small");
    // 64 registers/thread * 256 threads = 16K regs -> 2 blocks of 32K regs/SM.
    let k = Gpu::assemble(".reg 64\nmov r0, 1\n").unwrap();
    let (n, lim, occ) = g.occupancy(&k, [256, 1, 1]).unwrap();
    assert_eq!((n, lim.as_str()), (2, "registers"));
    assert!((occ - 0.5).abs() < 1e-9);
    let k2 = Gpu::assemble(".shared 40000\nmov r0, 1\n").unwrap();
    assert_eq!(g.occupancy(&k2, [64, 1, 1]).unwrap().1, "shared_memory");
    let k3 = Gpu::assemble("mov r0, 1\n").unwrap();
    let s = g.launch(&k3, [64, 1, 1], [1024, 1, 1], &[]).unwrap();
    assert_eq!(s.occupancy_limiter, "warps");
    assert!(g.launch(&k3, [1, 1, 1], [4096, 1, 1], &[]).is_err());
}

#[test]
fn errors_are_reported() {
    let mut g = gpu("edu-small");
    let d = g.alloc(16);
    let k = Gpu::assemble("ld.param r0, [0]\nmov r1, %tid.x\nshl r1, r1, 2\nadd r1, r1, r0\nst.global.u32 [r1], r1\n")
        .unwrap();
    let e = g.launch(&k, [1, 1, 1], [32, 1, 1], &[d as u32]).unwrap_err().to_string();
    assert!(e.contains("out-of-bounds global access"), "{e}");
    let e = g.launch(&k, [1, 1, 1], [32, 1, 1], &[]).unwrap_err().to_string();
    assert!(e.contains("parameter"), "{e}");
    let mis = Gpu::assemble("ld.param r0, [0]\nld.global.u32 r1, [r0+2]\n").unwrap();
    let e = g.launch(&mis, [1, 1, 1], [1, 1, 1], &[d as u32]).unwrap_err().to_string();
    assert!(e.contains("misaligned"), "{e}");
}

#[test]
fn barrier_with_early_exit_does_not_deadlock() {
    // Warp 1 exits before the barrier; warp 0 must still pass it.
    let src = "
        mov r0, %tid.x
        setp.ge.u32 p0, r0, 32
        @p0 exit
        bar.sync
        add r1, r0, 1
    ";
    let mut g = gpu("edu-small");
    let s = g.launch(&Gpu::assemble(src).unwrap(), [1, 1, 1], [64, 1, 1], &[]).unwrap();
    assert!(s.cycles > 0);
}

#[test]
fn schedulers_and_timeline() {
    let k = Gpu::assemble(example!("saxpy.simt")).unwrap();
    let n = 16384u32;
    let mut cycles = vec![];
    for pol in [SchedPolicy::Lrr, SchedPolicy::Gto, SchedPolicy::TwoLevel] {
        let mut cfg = preset("edu-small").unwrap();
        cfg.scheduler = pol;
        cfg.timeline_interval = 200;
        let mut g = Gpu::new(cfg).unwrap();
        let (dx, dy) = (g.alloc(4 * n as u64), g.alloc(4 * n as u64));
        g.write_f32s(dx, &vec![1.0; n as usize]);
        g.write_f32s(dy, &vec![2.0; n as usize]);
        let s = g.launch(&k, [n / 256, 1, 1], [256, 1, 1], &[n, 3f32.to_bits(), dx as u32, dy as u32]).unwrap();
        assert!(g.read_f32s(dy, n as usize).iter().all(|&v| v == 5.0));
        assert!(!s.timeline.is_empty());
        let issued: u64 = s.timeline.iter().map(|t| t.issued).sum();
        assert_eq!(issued, s.warp_insts, "{pol:?}");
        let slots: u64 = s.timeline.iter().map(|t| t.stalls.total()).sum();
        assert_eq!(slots, s.stalls.total());
        cycles.push(s.cycles);
    }
    assert!(cycles.iter().all(|&c| c > 0));
}

#[test]
fn deterministic() {
    let k = Gpu::assemble(example!("histogram_atomic.simt")).unwrap();
    let run = || {
        let mut g = gpu("research-medium");
        let n = 20000u32;
        let data: Vec<u32> = (0..n).map(|i| i.wrapping_mul(2654435761)).collect();
        let (dd, db) = (g.alloc(4 * n as u64), g.alloc(64 * 4));
        g.write_u32s(dd, &data);
        let s = g.launch(&k, [n.div_ceil(256), 1, 1], [256, 1, 1], &[dd as u32, db as u32, n, 64]).unwrap();
        (s.cycles, s.warp_insts, s.l2.hits, s.dram.reads)
    };
    assert_eq!(run(), run());
}

#[test]
fn all_examples_assemble_and_print() {
    for src in [
        example!("vector_add.simt"),
        example!("saxpy.simt"),
        example!("reduce_shared.simt"),
        example!("matmul_naive.simt"),
        example!("matmul_tiled.simt"),
        example!("histogram_atomic.simt"),
        example!("divergence_demo.simt"),
        example!("warp_shuffle_reduce.simt"),
    ] {
        let k = Gpu::assemble(src).unwrap();
        let d = k.disasm();
        assert!(d.contains(".kernel"));
        assert!(serde_json::to_string(&k).is_ok());
    }
    let k = Gpu::assemble(example!("divergence_demo.simt")).unwrap();
    assert!(k.disasm().contains("reconverge at JOIN"), "{}", k.disasm());
}

/// Throughput check: `cargo test --release -- --ignored --nocapture perf_report`.
#[test]
#[ignore]
fn perf_report() {
    let k = Gpu::assemble(example!("saxpy.simt")).unwrap();
    let mut g = gpu("research-medium");
    let n = 1u32 << 20;
    let (dx, dy) = (g.alloc(4 * n as u64), g.alloc(4 * n as u64));
    g.write_f32s(dx, &vec![1.0; n as usize]);
    g.write_f32s(dy, &vec![2.0; n as usize]);
    let t0 = std::time::Instant::now();
    let s = g.launch(&k, [n / 256, 1, 1], [256, 1, 1], &[n, 3f32.to_bits(), dx as u32, dy as u32]).unwrap();
    let dt = t0.elapsed().as_secs_f64();
    println!("{}", s.summary());
    println!("{:?}\n{:?}\n{:?}", s.l1, s.l2, s.dram);
    println!(
        "saxpy 1M: {:.3}s  {:.2} M thread-inst/s  {:.2} M warp-inst/s",
        dt,
        s.thread_insts as f64 / dt / 1e6,
        s.warp_insts as f64 / dt / 1e6
    );
    let tiled = Gpu::assemble(example!("matmul_tiled.simt")).unwrap();
    let t0 = std::time::Instant::now();
    let (_, s) = matmul(&mut g, &tiled, 256);
    let dt = t0.elapsed().as_secs_f64();
    println!("{}", s.summary());
    println!("matmul_tiled 256 (incl. host check): {:.3}s  {:.2} M warp-inst/s", dt, s.warp_insts as f64 / dt / 1e6);
}

#[test]
fn memory_timing_uses_addresses_read_before_the_access() {
    // `ld r2, [r2]` and `atom r2, [r2], ...` overwrite their own address
    // register. Coalescing and bank conflicts must be computed from the
    // addresses, not from the values the access returned (memory is zero).
    let mut g = gpu("edu-small");
    let d = g.alloc(32 * 128);
    let lanes = "ld.param r0, [0]\nmov r1, %tid.x\nmul.lo.u32 r1, r1, 128\nadd r2, r0, r1\n";
    // 128-byte stride: one 32-byte sector per lane, 32 per warp access.
    let s = g.launch(
        &Gpu::assemble(&format!("{lanes}ld.global.u32 r2, [r2]\n")).unwrap(),
        [1, 1, 1],
        [32, 1, 1],
        &[d as u32],
    );
    assert_eq!(s.unwrap().global_load_transactions, 32);
    let s = g.launch(
        &Gpu::assemble(&format!("{lanes}atom.global.add.u32 r2, [r2], 1\n")).unwrap(),
        [1, 1, 1],
        [32, 1, 1],
        &[d as u32],
    );
    assert_eq!(s.unwrap().global_atomic_transactions, 32);
    // 32-word stride in shared memory: every lane hits bank 0 (31 extra cycles).
    let k = Gpu::assemble(".shared 4096\nmov r1, %tid.x\nmul.lo.u32 r1, r1, 128\nld.shared.u32 r1, [r1]\n").unwrap();
    assert_eq!(g.launch(&k, [1, 1, 1], [32, 1, 1], &[]).unwrap().shared_bank_conflicts, 31);
}

#[test]
fn cta_dispatch_rate_and_launch_overhead() {
    // An empty kernel of B blocks on S SMs takes at least
    // kernel_launch_latency + ceil(B / S) cycles: one block per SM per cycle.
    let k = Gpu::assemble("exit\n").unwrap();
    for p in PRESETS {
        for b in [1u32, 7, 100, 10_000] {
            let mut g = gpu(p);
            let c = g.cfg.clone();
            let s = g.launch(&k, [b, 1, 1], [32, 1, 1], &[]).unwrap();
            let lower = c.kernel_launch_latency as u64 + (b as u64).div_ceil(c.num_sms as u64);
            assert!(s.cycles >= lower, "{p} B={b}: {} cycles < {lower}", s.cycles);
            let slots = s.cycles * (c.num_sms * c.schedulers_per_sm * c.issue_width) as u64;
            assert_eq!(s.stalls.total(), slots, "{p} B={b}");
        }
    }
    // One-warp blocks on many SMs are dispatch bound: the last block is
    // dispatched at launch + ceil(B / (S * rate)) - 1, its warp issues `exit`
    // block_launch_latency cycles later and the kernel ends one cycle after.
    for (p, rate) in [("research-medium", 1u32), ("research-large", 1), ("research-large", 2)] {
        let mut cfg = preset(p).unwrap();
        cfg.cta_dispatch_per_cycle = rate;
        let (l, bl) = (cfg.kernel_launch_latency as u64, cfg.block_launch_latency as u64);
        let per_cycle = (cfg.num_sms * rate) as u64;
        let mut g = Gpu::new(cfg).unwrap();
        let s = g.launch(&k, [10_000, 1, 1], [32, 1, 1], &[]).unwrap();
        assert_eq!(s.cycles, l + 10_000u64.div_ceil(per_cycle) + bl, "{p} rate {rate}");
        assert!(s.stalls.idle >= l * (g.cfg.num_sms * g.cfg.schedulers_per_sm) as u64);
    }
    // 0 = unlimited: all free block slots fill at once.
    let mut cfg = preset("research-large").unwrap();
    cfg.cta_dispatch_per_cycle = 0;
    cfg.kernel_launch_latency = 0;
    let mut g = Gpu::new(cfg).unwrap();
    assert!(g.launch(&k, [10_000, 1, 1], [32, 1, 1], &[]).unwrap().cycles < 125);
    assert_eq!(g.launch(&k, [1, 1, 1], [32, 1, 1], &[]).unwrap().cycles, g.cfg.block_launch_latency as u64 + 1);
}

/// Run 4 warps of one block on edu-tiny (1 scheduler, 1-cycle ALU issue
/// interval); each warp times 41 independent instructions with `%clock`.
/// Returns (start, end) clock per warp.
fn issue_order(pol: SchedPolicy, active: u32) -> Vec<(u32, u32)> {
    let mut cfg = preset("edu-tiny").unwrap();
    cfg.scheduler = pol;
    cfg.two_level_active = active;
    let mut g = Gpu::new(cfg).unwrap();
    let mut s = String::from("ld.param r0, [0]\nadd r2, r0, 0\nmov r1, %clock\n");
    for i in 0..40 {
        s.push_str(&format!("add r{}, r0, {}\n", 3 + i % 20, i));
    }
    s.push_str("mov r30, %clock\nmov r31, %tid.x\nshl r31, r31, 3\nadd r31, r31, r0\n");
    s.push_str("st.global.u32 [r31], r1\nst.global.u32 [r31+4], r30\n");
    let d = g.alloc(8 * 32);
    g.launch(&Gpu::assemble(&s).unwrap(), [1, 1, 1], [32, 1, 1], &[d as u32]).unwrap();
    let o = g.read_u32s(d, 64);
    (0..4).map(|w| (o[w * 16], o[w * 16 + 1])).collect()
}

#[test]
fn scheduler_policies_issue_order() {
    // GTO: a warp keeps the scheduler until it stalls, so each warp runs its
    // 41 instructions back to back and the warps run one after the other.
    let gto = issue_order(SchedPolicy::Gto, 8);
    for w in 0..4 {
        assert_eq!(gto[w].1 - gto[w].0, 41, "gto {gto:?}");
        if w > 0 {
            assert!(gto[w].0 >= gto[w - 1].1, "gto {gto:?}");
        }
    }
    // LRR: the 4 warps interleave, one instruction each per cycle.
    let lrr = issue_order(SchedPolicy::Lrr, 8);
    assert!(lrr.iter().all(|&(s, e)| e - s == 4 * 41), "lrr {lrr:?}");
    // Two-level with an active set of 2: warps 0 and 1 interleave; warps 2
    // and 3 enter the active set once 0 and 1 wait on their stores, before
    // those stores complete at the L2.
    let l2 = preset("edu-tiny").unwrap().l2.hit_latency;
    let two = issue_order(SchedPolicy::TwoLevel, 2);
    assert!(two.iter().all(|&(s, e)| e - s == 2 * 41), "two-level {two:?}");
    assert!(two[2].0 > two[1].1 && two[2].0 < two[1].1 + l2, "two-level {two:?}");
}

#[test]
fn mad_f32_is_fused() {
    // (1 + eps) * (1 - eps) - 1 = -eps^2: an unfused mad rounds the product
    // to 1.0 and returns 0.
    let k = Gpu::assemble(
        "ld.param r0, [0]\nld.param r1, [1]\nld.param r2, [2]\nld.param r5, [3]\n\
         mad.rn.f32 r3, r0, r1, r2\nmad.f32 r4, r0, r1, r2\nst.global.f32 [r5], r3\nst.global.f32 [r5+4], r4\n",
    )
    .unwrap();
    let mut g = gpu("edu-small");
    let d = g.alloc(8);
    let (a, b, c) = (1.0f32 + f32::EPSILON, 1.0f32 - f32::EPSILON, -1.0f32);
    g.launch(&k, [1, 1, 1], [1, 1, 1], &[a.to_bits(), b.to_bits(), c.to_bits(), d as u32]).unwrap();
    let want = a.mul_add(b, c);
    assert!(want != 0.0);
    assert_eq!(g.read_f32s(d, 2), vec![want, want]);
}

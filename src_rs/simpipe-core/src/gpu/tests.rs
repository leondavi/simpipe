//! End-to-end tests of the SIMT GPU model (functional results and timing sanity).

use super::isa::{Cmp, Opcode, Operand, Space, Sreg};
use super::*;

macro_rules! example {
    ($name:literal) => {
        include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/gpu/", $name))
    };
}

fn gpu(p: &str) -> Gpu {
    Gpu::from_preset(p).unwrap()
}

pub(super) fn lcg(seed: &mut u64) -> u32 {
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
    let s = g.launch(&k, [n / 256, 1, 1], [256, 1, 1], &[dx as u32, dy as u32, n, a.to_bits()]).unwrap();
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
            ".kernel k\n.local 16384\nmov r0, %lid.x\nmul.u32 r1, r0, {}\nst.local.u32 [r1], r0\nld.local.u32 r2, [r1]\n",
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
    let b = Gpu::assemble(".kernel k\n.local 64\nld.local.u32 r1, [16]\n").unwrap();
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
    let mut src = String::from("mov r1, %lane\nand r2, r1, 1\ncmp.eq.u32 p0, r2, 0\n@p0 bra E\n");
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
        ld.arg r0, [0]
        mov r1, %lane
        mov r2, 0          // i
        mov r3, 0          // acc
    LOOP:
        cmp.ge.u32 p0, r2, r1
        @p0 bra END
        and r4, r2, 1
        cmp.eq.u32 p1, r4, 0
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
fn sg_shuffle_reduce() {
    let k = Gpu::assemble(example!("sg_shuffle_reduce.simt")).unwrap();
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
        .local 64
        ld.arg r0, [0]
        mov r1, %lane
        atom.local.add.u32 r2, [0], 1         // count lanes
        barrier.wait
        ld.local.u32 r3, [0]
        and r4, r1, 3
        cmp.eq.u32 p0, r4, 0
        sgvote.ballot.b32 r5, p0
        sgvote.any p1, p0
        sgvote.all p2, p0
        sel.u32 r6, 1, 0, p1
        sel.u32 r7, 1, 0, p2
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
            ".kernel k\nld.arg r0, [0]\nmov r1, %lid.x\nmul.u32 r2, r1, {}\nadd r2, r2, r0\nld.global.u32 r3, [r2]\nadd r3, r3, 1\n",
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
    let k2 = Gpu::assemble(".local 40000\nmov r0, 1\n").unwrap();
    assert_eq!(g.occupancy(&k2, [64, 1, 1]).unwrap().1, "local memory");
    let k3 = Gpu::assemble("mov r0, 1\n").unwrap();
    let s = g.launch(&k3, [64, 1, 1], [1024, 1, 1], &[]).unwrap();
    assert_eq!(s.occupancy_limiter, "SGs");
    assert!(g.launch(&k3, [1, 1, 1], [4096, 1, 1], &[]).is_err());
}

#[test]
fn errors_are_reported() {
    let mut g = gpu("edu-small");
    let d = g.alloc(16);
    let k = Gpu::assemble("ld.arg r0, [0]\nmov r1, %lid.x\nshl r1, r1, 2\nadd r1, r1, r0\nst.global.u32 [r1], r1\n")
        .unwrap();
    let e = g.launch(&k, [1, 1, 1], [32, 1, 1], &[d as u32]).unwrap_err().to_string();
    assert!(e.contains("out-of-bounds global access"), "{e}");
    let e = g.launch(&k, [1, 1, 1], [32, 1, 1], &[]).unwrap_err().to_string();
    assert!(e.contains("parameter"), "{e}");
    let mis = Gpu::assemble("ld.arg r0, [0]\nld.global.u32 r1, [r0+2]\n").unwrap();
    let e = g.launch(&mis, [1, 1, 1], [1, 1, 1], &[d as u32]).unwrap_err().to_string();
    assert!(e.contains("misaligned"), "{e}");
}

#[test]
fn barrier_with_early_exit_does_not_deadlock() {
    // Warp 1 exits before the barrier; warp 0 must still pass it.
    let src = "
        mov r0, %lid.x
        cmp.ge.u32 p0, r0, 32
        @p0 exit
        barrier.wait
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
        let s = g.launch(&k, [n / 256, 1, 1], [256, 1, 1], &[dx as u32, dy as u32, n, 3f32.to_bits()]).unwrap();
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
        example!("sg_shuffle_reduce.simt"),
    ] {
        let k = Gpu::assemble(src).unwrap();
        let d = k.disasm();
        assert!(d.contains(".kernel"));
        assert!(serde_json::to_string(&k).is_ok());
    }
    let k = Gpu::assemble(example!("divergence_demo.simt")).unwrap();
    assert!(k.disasm().contains("reconverge at JOIN"), "{}", k.disasm());
}

/// Nested and irregular control flow: a loop with a lane-dependent trip
/// count containing continue, an if/else, break, an early return and a
/// nested loop; then an if after the loop. See `control_flow_reference`.
const CONTROL_FLOW: &str = "
    ld.arg r0, [0]
    ld.arg r1, [1]
    mov r2, %wgid.x
    mov r7, %wgsize.x
    mov r8, %lid.x
    mad.u32 r2, r2, r7, r8
    shl r11, r2, 2
    add r7, r0, r11
    ld.global.u32 r3, [r7]
    add r11, r1, r11
    rem.u32 r4, r3, 7
    rem.u32 r7, r2, 5
    add r4, r4, r7
    mov r5, 0
    mov r6, 0
LOOP:
    cmp.ge.u32 p0, r5, r4
    @p0 bra DONE            // loop exit (lane-dependent trip count)
    rem.u32 r7, r5, 3
    cmp.eq.u32 p1, r7, 0
    @p1 bra NEXT            // continue
    shr r7, r3, r5
    and r7, r7, 1
    cmp.ne.u32 p2, r7, 0
    @p2 bra ODD             // if/else inside the loop
    xor r6, r6, r5
    cmp.gt.u32 p3, r6, 12
    @p3 bra DONE            // break
    bra INNER0
ODD:
    shl r7, r5, 1
    add r6, r6, r7
    cmp.gt.u32 p4, r6, 20
    @p4 bra EARLY           // early return of some lanes
INNER0:
    rem.u32 r10, r5, 3
    mov r9, 0
INNER:
    cmp.ge.u32 p5, r9, r10
    @p5 bra NEXT            // nested loop exit
    add r6, r6, r9
    add r6, r6, 1
    add r9, r9, 1
    bra INNER
NEXT:
    add r5, r5, 1
    bra LOOP
EARLY:
    add r7, r6, 1000
    st.global.u32 [r11], r7
    exit
DONE:
    and r7, r6, 7
    cmp.eq.u32 p6, r7, 3
    @p6 bra MARK
    st.global.u32 [r11], r6
    exit
MARK:
    mov r7, 0xdead
    st.global.u32 [r11], r7
";

fn control_flow_reference(tid: u32, x: u32) -> u32 {
    let n = x % 7 + tid % 5;
    let mut acc = 0u32;
    let mut i = 0;
    while i < n {
        if i % 3 == 0 {
            i += 1;
            continue;
        }
        if (x >> i) & 1 != 0 {
            acc += 2 * i;
            if acc > 20 {
                return acc + 1000;
            }
        } else {
            acc ^= i;
            if acc > 12 {
                break;
            }
        }
        for j in 0..i % 3 {
            acc += j + 1;
        }
        i += 1;
    }
    if acc & 7 == 3 {
        0xdead
    } else {
        acc
    }
}

#[test]
fn simt_control_flow_matches_scalar_reference() {
    let k = Gpu::assemble(CONTROL_FLOW).unwrap();
    let n = 2048u32;
    let mut seed = 5;
    let data: Vec<u32> = (0..n).map(|_| lcg(&mut seed)).collect();
    let want: Vec<u32> = (0..n).map(|i| control_flow_reference(i, data[i as usize])).collect();
    // Every path is taken by many lanes.
    assert!(want.iter().filter(|&&v| v >= 1000 && v != 0xdead).count() > 200);
    assert!(want.iter().filter(|&&v| v == 0xdead).count() > 200);
    for p in PRESETS {
        let mut g = gpu(p);
        let (dd, dout) = (g.alloc(4 * n as u64), g.alloc(4 * n as u64));
        g.write_u32s(dd, &data);
        let s = g.launch(&k, [n / 128, 1, 1], [128, 1, 1], &[dd as u32, dout as u32]).unwrap();
        assert_eq!(g.read_u32s(dout, n as usize), want, "preset {p}");
        assert!(s.divergent_branches > 0 && s.simd_efficiency < 0.5);
    }
}

#[test]
fn barrier_semantics() {
    let mut g = gpu("edu-small");
    let d = g.alloc(4 * 64);
    // Warps 2 and 3 exit before the barrier and lanes 40..63 of warp 1 too:
    // exited lanes and warps do not count, the rest exchange through shared
    // memory after the barrier.
    let src = ".local 256
        ld.arg r0, [0]
        mov r1, %lid.x
        cmp.ge.u32 p0, r1, 40
        @p0 exit
        shl r2, r1, 2
        st.local.u32 [r2], r1
        barrier.wait
        sub r3, r1, 39
        neg.s32 r3, r3          // 39 - tid
        shl r3, r3, 2
        ld.local.u32 r4, [r3]
        add r5, r0, r2
        st.global.u32 [r5], r4
    ";
    let s = g.launch(&Gpu::assemble(src).unwrap(), [1, 1, 1], [128, 1, 1], &[d as u32]).unwrap();
    assert_eq!(s.barriers, 1);
    let out = g.read_u32s(d, 40);
    assert!((0..40).all(|i| out[i] == 39 - i as u32), "{out:?}");
    // A barrier in divergent code counts warps, not threads (classic SIMT
    // semantics): the warp arrives when its first path reaches a `barrier.wait`.
    // if/else with a barrier on each side: two barrier phases, no deadlock.
    let both =
        "mov r1, %lid.x\nand r2, r1, 1\ncmp.eq.u32 p0, r2, 0\n@p0 bra E\nbarrier.wait\nbra J\nE:\nbarrier.wait\nJ:\nexit\n";
    assert_eq!(g.launch(&Gpu::assemble(both).unwrap(), [1, 1, 1], [64, 1, 1], &[]).unwrap().barriers, 2);
    // A whole warp skipping a barrier pairs it with that warp's next one.
    let skip = "mov r1, %lid.x\ncmp.ge.u32 p0, r1, 32\n@p0 bra J\nbarrier.wait\nJ:\nbarrier.wait\n";
    assert_eq!(g.launch(&Gpu::assemble(skip).unwrap(), [1, 1, 1], [64, 1, 1], &[]).unwrap().barriers, 2);
}

#[test]
fn coalescing_sector_counts() {
    let mut g = gpu("edu-small");
    let d = g.alloc(32 * 32 * 4 + 256);
    let mut tx = |ld: &str, block: u32| {
        let src = format!("ld.arg r0, [0]\nmov r1, %lid.x\n{ld}\n");
        let s = g.launch(&Gpu::assemble(&src).unwrap(), [1, 1, 1], [block, 1, 1], &[d as u32]).unwrap();
        (s.global_load_transactions, s.global_requested_bytes)
    };
    let strided =
        |stride: u32, off: u32| format!("mul.u32 r2, r1, {}\nadd r2, r2, r0\nld.global.u32 r3, [r2+{off}]", stride * 4);
    // One warp of 32 lanes reading 4-byte words; sectors are 32 bytes.
    assert_eq!(tx(&strided(1, 0), 32), (4, 128));
    assert_eq!(tx(&strided(2, 0), 32), (8, 128));
    assert_eq!(tx(&strided(32, 0), 32), (32, 128));
    // Misaligned by one word: bytes 4..131 touch 5 sectors in 2 segments.
    assert_eq!(tx(&strided(1, 4), 32), (5, 128));
    // Shifted by a whole sector: still 4.
    assert_eq!(tx(&strided(1, 32), 32), (4, 128));
    // Bytes: 32 lanes x 1 byte = one sector; all lanes on one word = one sector.
    assert_eq!(tx("add r2, r0, r1\nld.global.u8 r3, [r2]", 32), (1, 32));
    assert_eq!(tx("ld.global.u32 r3, [r0+36]", 32), (1, 128));
    // A 40-thread block: 4 sectors for warp 0, 1 for the 8 lanes of warp 1.
    assert_eq!(tx(&strided(1, 0), 40), (5, 160));
}

#[test]
fn atomics_match_scalar_reference() {
    // 32 lanes, 4 addresses (8 lanes each), every operation and both
    // spaces. Lanes of a warp apply in lane order.
    for space in ["global", "shared"] {
        for (op, ty) in [
            ("add", "u32"),
            ("min", "u32"),
            ("max", "u32"),
            ("min", "s32"),
            ("max", "s32"),
            ("and", "b32"),
            ("or", "b32"),
            ("xor", "b32"),
            ("exch", "u32"),
            ("cas", "b32"),
            ("add", "f32"),
        ] {
            let init: Vec<u32> = if ty == "f32" {
                (0..4).map(|i| (i as f32 + 0.5).to_bits()).collect()
            } else {
                vec![0x5555_5555, 100, 0xffff_fff0, 3]
            };
            let val = |lane: u32| match ty {
                "f32" => (lane as f32 * 0.25).to_bits(),
                "s32" => (lane as i32 - 16) as u32,
                _ if op == "cas" => lane / 4, // compare value: lanes 0..3 see 0, 4..7 see 1, ...
                _ => lane * 7 + 3,
            };
            let v = match ty {
                "f32" => "cvt.f32.u32 r5, r1\nmul.f32 r5, r5, 0.25",
                "s32" => "sub r5, r1, 16",
                _ if op == "cas" => "shr r5, r1, 2",
                _ => "mad.u32 r5, r1, 7, 3",
            };
            let extra = if op == "cas" { ", r1" } else { "" }; // cas stores the lane id
                                                               // The shared variant copies the 4 words to shared memory first and back after.
            let (setup, addr, finish) = if space == "global" {
                ("", "shl r3, r2, 2\nadd r3, r3, r0", "")
            } else {
                (
                    ".local 16\ncmp.lt.u32 p0, r1, 4\nshl r8, r1, 2\nadd r9, r0, r8\n\
                     @p0 ld.global.u32 r10, [r9]\n@p0 st.local.u32 [r8], r10\nbarrier.wait\n",
                    "shl r3, r2, 2",
                    "barrier.wait\n@p0 ld.local.u32 r10, [r8]\n@p0 st.global.u32 [r9], r10\n",
                )
            };
            let src = format!(
                "ld.arg r0, [0]\nmov r1, %lane\n{setup}and r2, r1, 3\n{addr}\n{v}\n\
                 atom.{space}.{op}.{ty} r6, [r3], r5{extra}\n{finish}shl r7, r1, 2\nadd r7, r7, r0\nst.global.u32 [r7+16], r6\n"
            );
            let mut g = gpu("edu-small");
            let d = g.alloc(4 * 36);
            g.write_u32s(d, &init);
            g.launch(&Gpu::assemble(&src).unwrap(), [1, 1, 1], [32, 1, 1], &[d as u32]).unwrap();
            let mut mem = init.clone();
            let mut olds = [0u32; 32];
            for lane in 0..32u32 {
                let a = (lane & 3) as usize;
                let (old, b) = (mem[a], val(lane));
                olds[lane as usize] = old;
                mem[a] = match (op, ty) {
                    ("add", "f32") => (f32::from_bits(old) + f32::from_bits(b)).to_bits(),
                    ("add", _) => old.wrapping_add(b),
                    ("min", "s32") => (old as i32).min(b as i32) as u32,
                    ("max", "s32") => (old as i32).max(b as i32) as u32,
                    ("min", _) => old.min(b),
                    ("max", _) => old.max(b),
                    ("and", _) => old & b,
                    ("or", _) => old | b,
                    ("xor", _) => old ^ b,
                    ("exch", _) => b,
                    ("cas", _) => {
                        if old == b {
                            lane
                        } else {
                            old
                        }
                    }
                    _ => unreachable!(),
                };
            }
            let out = g.read_u32s(d, 36);
            assert_eq!(out[..4], mem[..], "{space} atom.{op}.{ty}: memory");
            assert_eq!(out[4..], olds[..], "{space} atom.{op}.{ty}: returned values");
        }
    }
}

#[test]
fn occupancy_matches_analytic_minimum() {
    // Resident blocks = min(warp slots, block slots, registers, shared
    // memory); the highest warp slot any block uses confirms the limit.
    for (p, regs, shared, tpb, lim) in [
        ("edu-small", 8u32, 0u32, 256u32, "SGs"),
        ("edu-small", 64, 0, 256, "registers"),
        ("edu-small", 8, 40000, 64, "local memory"),
        ("edu-small", 8, 10000, 96, "local memory"),
        ("edu-small", 8, 0, 64, "WGs"),
        ("research-medium", 100, 20000, 192, "registers"),
        ("edu-tiny", 16, 0, 24, "WGs"),
    ] {
        let mut g = gpu(p);
        let c = g.cfg.clone();
        let wpb = tpb.div_ceil(c.warp_size);
        let r = regs.div_ceil(c.reg_alloc_granularity) * c.reg_alloc_granularity;
        let mut want = (c.max_warps_per_sm / wpb).min(c.max_blocks_per_sm).min(c.regs_per_sm / (r * wpb * c.warp_size));
        if let Some(n) = c.shared_mem_per_sm.checked_div(shared) {
            want = want.min(n);
        }
        let src = format!(
            ".reg {regs}\n.local {shared}\nld.arg r0, [0]\nmov r1, %sgid\nmov r2, %cuid\nshl r2, r2, 2\n\
             add r2, r2, r0\nmov r3, 0\nL:\nadd r3, r3, 1\ncmp.lt.u32 p0, r3, 200\n@p0 bra L\n\
             atom.global.max.u32 r4, [r2], r1\n"
        );
        let d = g.alloc(4 * c.num_sms as u64);
        let k = Gpu::assemble(&src).unwrap();
        let s = g.launch(&k, [c.num_sms * want * 3, 1, 1], [tpb, 1, 1], &[d as u32]).unwrap();
        assert_eq!((s.blocks_per_sm, s.occupancy_limiter.as_str()), (want, lim), "{p} {regs} {shared} {tpb}");
        let max_slot = g.read_u32s(d, c.num_sms as usize).into_iter().max().unwrap();
        assert_eq!(max_slot + 1, want * wpb, "{p} {regs} {shared} {tpb}");
    }
}

#[test]
fn instruction_count_definitions() {
    // 40 threads = a full warp and an 8-lane warp; 7 instructions each, two
    // of them guarded so that half of the lanes execute them.
    let k = Gpu::assemble(
        "mov r1, %lane\nand r2, r1, 1\ncmp.eq.u32 p0, r2, 0\n@p0 add r3, r1, 1\n@!p0 add r3, r1, 2\nadd r4, r3, 1\n",
    )
    .unwrap();
    let s = gpu("edu-small").launch(&k, [1, 1, 1], [40, 1, 1], &[]).unwrap();
    assert_eq!(s.warp_insts, 2 * 7);
    // thread_insts: active lanes whose guard is true.
    assert_eq!(s.thread_insts, 5 * 40 + 2 * 20);
    // simd_efficiency: active lanes (guard ignored) / (warp insts x warp size).
    assert!((s.simd_efficiency - (7.0 * 40.0) / (14.0 * 32.0)).abs() < 1e-12);
    assert!((s.ipc - s.warp_insts as f64 / s.cycles as f64).abs() < 1e-12);
}

#[test]
fn deterministic_full_stats() {
    // Every statistic, including the timeline and the cache/DRAM counters,
    // is identical across runs.
    let run = |src: &str, p: &str| {
        let mut cfg = preset(p).unwrap();
        cfg.timeline_interval = 100;
        let mut g = Gpu::new(cfg).unwrap();
        let k = Gpu::assemble(src).unwrap();
        let n = 8192u32;
        let data: Vec<u32> = (0..n).map(|i| i.wrapping_mul(2654435761)).collect();
        let (dd, db, dc) = (g.alloc(4 * n as u64), g.alloc(4 * n as u64), g.alloc(4 * n as u64));
        g.write_u32s(dd, &data);
        g.launch(&k, [n / 128, 1, 1], [128, 1, 1], &[dd as u32, db as u32, n, 64, dc as u32]).unwrap()
    };
    for (src, p) in [
        (example!("histogram_atomic.simt"), "research-medium"),
        (example!("reduce_shared.simt"), "edu-small"),
        (CONTROL_FLOW, "edu-tiny"),
    ] {
        let a = run(src, p);
        assert!(a.cycles > 0 && !a.timeline.is_empty());
        assert_eq!(a, run(src, p));
    }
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
    let s = g.launch(&k, [n / 256, 1, 1], [256, 1, 1], &[dx as u32, dy as u32, n, 3f32.to_bits()]).unwrap();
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
    let lanes = "ld.arg r0, [0]\nmov r1, %lid.x\nmul.u32 r1, r1, 128\nadd r2, r0, r1\n";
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
    let k = Gpu::assemble(".local 4096\nmov r1, %lid.x\nmul.u32 r1, r1, 128\nld.local.u32 r1, [r1]\n").unwrap();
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
    let mut s = String::from("ld.arg r0, [0]\nadd r2, r0, 0\nmov r1, %clock\n");
    for i in 0..40 {
        s.push_str(&format!("add r{}, r0, {}\n", 3 + i % 20, i));
    }
    s.push_str("mov r30, %clock\nmov r31, %lid.x\nshl r31, r31, 3\nadd r31, r31, r0\n");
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
        "ld.arg r0, [0]\nld.arg r1, [1]\nld.arg r2, [2]\nld.arg r5, [3]\n\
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

/// Run `op d, a[, b[, c]]` on every row of `inputs` (one thread per row) and
/// return the 32-bit results.
fn run_op(op: &str, nsrc: usize, inputs: &[[u32; 3]]) -> Vec<u32> {
    let n = inputs.len();
    let srcs = ["r1", "r2", "r3"][..nsrc].join(", ");
    let body = if op.starts_with("cmp") || op.starts_with("setp") {
        format!("{op} p0, {srcs}\nsel.u32 r5, 1, 0, p0")
    } else {
        format!("{op} r5, {srcs}")
    };
    let src = format!(
        "ld.arg r0, [0]\nld.arg r6, [1]\nmov r4, %lid.x\nmad.u32 r4, %wgid.x, %wgsize.x, r4\n\
         cmp.ge.u32 p1, r4, r6\n@p1 exit\nmul.u32 r4, r4, 16\nadd r4, r4, r0\n\
         ld.global.u32 r1, [r4]\nld.global.u32 r2, [r4+4]\nld.global.u32 r3, [r4+8]\n{body}\nst.global.u32 [r4+12], r5\n"
    );
    let k = Gpu::assemble(&src).unwrap_or_else(|e| panic!("{op}: {e}"));
    let mut g = gpu("edu-small");
    let d = g.alloc(16 * n as u64);
    let words: Vec<u32> = inputs.iter().flat_map(|r| [r[0], r[1], r[2], 0xdead_beef]).collect();
    g.write_u32s(d, &words);
    g.launch(&k, [(n as u32).div_ceil(64), 1, 1], [64, 1, 1], &[d as u32, n as u32]).unwrap();
    g.read_u32s(d, 4 * n).chunks(4).map(|c| c[3]).collect()
}

#[test]
fn sfu_results_are_portable_bit_patterns() {
    // sin/cos/ex2/lg2 come from a portable implementation, not the host
    // libm, so these bit patterns are the same on every platform. Each is
    // also within 1 ulp of a double-precision reference.
    let xs: [f32; 8] = [0.5, 1.0, -1.0, 3.0, 100.0, 1e-6, 12345.678, -2.5];
    let want: [(&str, [u32; 8]); 4] = [
        ("sin", [0x3ef57744, 0x3f576aa4, 0xbf576aa4, 0x3e1081c3, 0xbf01a12e, 0x358637bd, 0xbf344b08, 0xbf193578]),
        ("cos", [0x3f60a940, 0x3f0a5140, 0x3f0a5140, 0xbf7d7026, 0x3f5cc0ee, 0x3f800000, 0x3f35be20, 0xbf4d17bf]),
        ("ex2", [0x3fb504f3, 0x40000000, 0x3f000000, 0x41000000, 0x71800000, 0x3f800006, 0x7f800000, 0x3e3504f3]),
        ("lg2", [0xbf800000, 0x00000000, 0x7fffffff, 0x3fcae00d, 0x40d49a78, 0xc19f73da, 0x415977ae, 0x7fffffff]),
    ];
    let rows: Vec<[u32; 3]> = xs.iter().map(|x| [x.to_bits(), 0, 0]).collect();
    for (op, bits) in want {
        let got = run_op(&format!("{op}.approx.f32"), 1, &rows);
        assert_eq!(got, bits.to_vec(), "{op}: {got:08x?}");
        for (i, &x) in xs.iter().enumerate() {
            let x = x as f64;
            let r = match op {
                "sin" => x.sin(),
                "cos" => x.cos(),
                "ex2" => x.exp2(),
                _ => x.log2(),
            } as f32;
            let g = f32::from_bits(got[i]);
            if r.is_nan() || r.is_infinite() {
                assert!(g.is_nan() == r.is_nan() && g == r || g.is_nan() && r.is_nan(), "{op}({x})");
            } else {
                assert!((g.to_bits() as i64 - r.to_bits() as i64).abs() <= 1, "{op}({x}): {g} vs {r}");
            }
        }
    }
    // Every f32 operation that produces a NaN returns the canonical NaN, and
    // min/max order -0 below +0, whatever the host.
    let (inf, nan) = (f32::INFINITY.to_bits(), f32::NAN.to_bits());
    let neg_nan = nan | 0x8000_0000;
    let rows = [[inf, inf, 0], [0, 0, 0], [neg_nan, 0, 0], [0x8000_0000, 0, 0], [0, 0x8000_0000, 0]];
    assert_eq!(run_op("sub.f32", 2, &rows[..1]), vec![0x7fff_ffff]);
    assert_eq!(run_op("div.f32", 2, &rows[1..2]), vec![0x7fff_ffff]);
    assert_eq!(run_op("add.f32", 2, &rows[2..3]), vec![0x7fff_ffff]);
    assert_eq!(run_op("sqrt.f32", 1, &[[(-1.0f32).to_bits(), 0, 0]]), vec![0x7fff_ffff]);
    assert_eq!(run_op("min.f32", 2, &rows[3..]), vec![0x8000_0000, 0x8000_0000]);
    assert_eq!(run_op("max.f32", 2, &rows[3..]), vec![0, 0]);
    assert_eq!(run_op("min.f32", 2, &[[neg_nan, neg_nan, 0]]), vec![0x7fff_ffff]);
    // neg/abs only touch the sign bit, also of a NaN.
    assert_eq!(run_op("neg.f32", 1, &rows[2..3]), vec![nan]);
    assert_eq!(run_op("abs.f32", 1, &rows[2..3]), vec![nan]);
}

/// Independent reference for the documented semantics of the ALU/SFU
/// instructions (see examples/gpu/README.md).
fn isa_reference(op: &str, a: u32, b: u32, c: u32) -> u32 {
    let (fa, fb, fc) = (f32::from_bits(a), f32::from_bits(b), f32::from_bits(c));
    let canon = |x: f32| if x.is_nan() { 0x7fff_ffff } else { x.to_bits() };
    let (sa, sb) = (a as i32, b as i32);
    let unord = fa.is_nan() || fb.is_nan();
    let fcmp = |ord: bool, unordered_result: bool| (if unord { unordered_result } else { ord }) as u32;
    match op {
        "add.u32" => a.wrapping_add(b),
        "sub.s32" => a.wrapping_sub(b),
        "mul.u32" => a.wrapping_mul(b),
        "mul.hi.u32" => ((a as u64 * b as u64) >> 32) as u32,
        "mul.hi.s32" => ((sa as i64 * sb as i64) >> 32) as u32,
        "mad.s32" => a.wrapping_mul(b).wrapping_add(c),
        "div.u32" => a.checked_div(b).unwrap_or(u32::MAX),
        "div.s32" => {
            if b == 0 {
                u32::MAX
            } else {
                sa.wrapping_div(sb) as u32
            }
        }
        "rem.u32" => a.checked_rem(b).unwrap_or(a),
        "rem.s32" => {
            if b == 0 {
                a
            } else {
                sa.wrapping_rem(sb) as u32
            }
        }
        "neg.s32" => sa.wrapping_neg() as u32,
        "abs.s32" => sa.wrapping_abs() as u32,
        "min.u32" => a.min(b),
        "max.s32" => sa.max(sb) as u32,
        "min.s32" => sa.min(sb) as u32,
        "and.b32" => a & b,
        "or.b32" => a | b,
        "xor.b32" => a ^ b,
        "not.b32" => !a,
        "shl.b32" => {
            if b >= 32 {
                0
            } else {
                a << b
            }
        }
        "shr.u32" => {
            if b >= 32 {
                0
            } else {
                a >> b
            }
        }
        "shr.s32" => (sa >> b.min(31)) as u32,
        "add.f32" => canon(fa + fb),
        "sub.f32" => canon(fa - fb),
        "mul.f32" => canon(fa * fb),
        "div.f32" => canon(fa / fb),
        "fma.rn.f32" | "mad.f32" => canon(fa.mul_add(fb, fc)),
        "sqrt.f32" => canon(fa.sqrt()),
        "rcp.f32" => canon(1.0 / fa),
        "rsqrt.f32" => canon(1.0 / fa.sqrt()),
        "cmp.eq.u32" => (a == b) as u32,
        "cmp.ne.s32" => (a != b) as u32,
        "cmp.lt.u32" => (a < b) as u32,
        "cmp.lt.s32" => (sa < sb) as u32,
        "cmp.ge.s32" => (sa >= sb) as u32,
        "cmp.le.u32" => (a <= b) as u32,
        "cmp.gt.s32" => (sa > sb) as u32,
        "cmp.eq.f32" => fcmp(fa == fb, false),
        "cmp.ne.f32" => fcmp(fa != fb, true),
        "cmp.lt.f32" => fcmp(fa < fb, false),
        "cmp.le.f32" => fcmp(fa <= fb, false),
        "cmp.gt.f32" => fcmp(fa > fb, false),
        "cmp.ge.f32" => fcmp(fa >= fb, false),
        "cmp.equ.f32" => fcmp(fa == fb, true),
        "cmp.neu.f32" => fcmp(fa != fb, true),
        "cmp.ltu.f32" => fcmp(fa < fb, true),
        "cmp.leu.f32" => fcmp(fa <= fb, true),
        "cmp.gtu.f32" => fcmp(fa > fb, true),
        "cmp.geu.f32" => fcmp(fa >= fb, true),
        "cmp.num.f32" => !unord as u32,
        "cmp.nan.f32" => unord as u32,
        // float -> int: truncate (or round), saturate, NaN -> 0
        "cvt.s32.f32" => fa as i32 as u32,
        "cvt.u32.f32" => fa as u32,
        "cvt.rni.s32.f32" => fa.round_ties_even() as i32 as u32,
        "cvt.rmi.s32.f32" => fa.floor() as i32 as u32,
        "cvt.rpi.u32.f32" => fa.ceil() as u32,
        "cvt.u8.f32" => fa as u8 as u32,
        "cvt.s16.f32" => fa as i16 as i32 as u32,
        "cvt.rni.f32.f32" => canon(fa.round_ties_even()),
        "cvt.rzi.f32.f32" => canon(fa.trunc()),
        "cvt.f32.s32" => (sa as f32).to_bits(),
        "cvt.f32.u32" => (a as f32).to_bits(),
        "cvt.f32.s8" => (a as u8 as i8 as f32).to_bits(),
        "cvt.s32.s8" => a as u8 as i8 as i32 as u32,
        "cvt.u32.u16" => a & 0xffff,
        "cvt.u8.u32" => a & 0xff,
        "cvt.s16.s32" => a as u16 as i16 as i32 as u32,
        "cvt.u32.s16" => a as u16 as i16 as i32 as u32,
        _ => panic!("no reference for {op}"),
    }
}

#[test]
fn isa_semantics_match_reference() {
    let ints: [u32; 14] = [
        0,
        1,
        2,
        7,
        31,
        32,
        33,
        0x7fff_ffff,
        0x8000_0000,
        0x8000_0001,
        0xffff_ffff,
        0xffff_fff9,
        0x1_80ff,
        0xdead_beef,
    ];
    let floats: Vec<u32> = [
        0.0f32,
        -0.0,
        1.0,
        -1.5,
        2.5,
        3.5,
        -2.5,
        1e-40, // denormal
        1e30,
        -3e9,
        4.3e9,
        255.5,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::MIN_POSITIVE,
    ]
    .iter()
    .map(|x| x.to_bits())
    .collect();
    let int_ops: &[(&str, usize)] = &[
        ("add.u32", 2),
        ("sub.s32", 2),
        ("mul.u32", 2),
        ("mul.hi.u32", 2),
        ("mul.hi.s32", 2),
        ("mad.s32", 3),
        ("div.u32", 2),
        ("div.s32", 2),
        ("rem.u32", 2),
        ("rem.s32", 2),
        ("neg.s32", 1),
        ("abs.s32", 1),
        ("min.u32", 2),
        ("max.s32", 2),
        ("min.s32", 2),
        ("and.b32", 2),
        ("or.b32", 2),
        ("xor.b32", 2),
        ("not.b32", 1),
        ("shl.b32", 2),
        ("shr.u32", 2),
        ("shr.s32", 2),
        ("cmp.eq.u32", 2),
        ("cmp.ne.s32", 2),
        ("cmp.lt.u32", 2),
        ("cmp.lt.s32", 2),
        ("cmp.ge.s32", 2),
        ("cmp.le.u32", 2),
        ("cmp.gt.s32", 2),
        ("cvt.f32.s32", 1),
        ("cvt.f32.u32", 1),
        ("cvt.f32.s8", 1),
        ("cvt.s32.s8", 1),
        ("cvt.u32.u16", 1),
        ("cvt.u8.u32", 1),
        ("cvt.s16.s32", 1),
        ("cvt.u32.s16", 1),
    ];
    let float_ops: &[(&str, usize)] = &[
        ("add.f32", 2),
        ("sub.f32", 2),
        ("mul.f32", 2),
        ("div.f32", 2),
        ("fma.rn.f32", 3),
        ("mad.f32", 3),
        ("sqrt.f32", 1),
        ("rcp.f32", 1),
        ("rsqrt.f32", 1),
        ("cmp.eq.f32", 2),
        ("cmp.ne.f32", 2),
        ("cmp.lt.f32", 2),
        ("cmp.le.f32", 2),
        ("cmp.gt.f32", 2),
        ("cmp.ge.f32", 2),
        ("cmp.equ.f32", 2),
        ("cmp.neu.f32", 2),
        ("cmp.ltu.f32", 2),
        ("cmp.leu.f32", 2),
        ("cmp.gtu.f32", 2),
        ("cmp.geu.f32", 2),
        ("cmp.num.f32", 2),
        ("cmp.nan.f32", 2),
        ("cvt.s32.f32", 1),
        ("cvt.u32.f32", 1),
        ("cvt.rni.s32.f32", 1),
        ("cvt.rmi.s32.f32", 1),
        ("cvt.rpi.u32.f32", 1),
        ("cvt.u8.f32", 1),
        ("cvt.s16.f32", 1),
        ("cvt.rni.f32.f32", 1),
        ("cvt.rzi.f32.f32", 1),
    ];
    for (vals, ops) in [(&ints[..], int_ops), (&floats[..], float_ops)] {
        // Every pair of values; the third operand cycles through the list.
        let rows: Vec<[u32; 3]> = (0..vals.len() * vals.len())
            .map(|i| [vals[i / vals.len()], vals[i % vals.len()], vals[(i * 7 + 3) % vals.len()]])
            .collect();
        for &(op, nsrc) in ops {
            let got = run_op(op, nsrc, &rows);
            for (r, g) in rows.iter().zip(&got) {
                let want = isa_reference(op, r[0], r[1], r[2]);
                assert_eq!(*g, want, "{op} {:#x} {:#x} {:#x}: got {g:#x}, want {want:#x}", r[0], r[1], r[2]);
            }
        }
    }
}

// ------------------------------------------------------------------
// SIMT control flow vs. a scalar per-thread interpreter, on random
// structured kernels (nested if/else, loops with data-dependent trip
// counts, break/continue, early exits, guarded instructions, barriers).

struct CfGen {
    seed: u64,
    out: String,
    labels: u32,
    sites: u32,
}

impl CfGen {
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
        self.line(&format!("cmp.{cmp}.u32 p{p}, r7, {k}"));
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
            self.line(&format!("{guard}mad.u32 r{d}, r{a}, {b}, r{c}"));
        } else {
            self.line(&format!("{guard}{op}.u32 r{d}, r{a}, {b}"));
        }
    }
    fn block(&mut self, depth: u32, loops: &[(u32, u32)], n: u32) {
        for _ in 0..n {
            self.stmt(depth, loops);
        }
    }
    fn stmt(&mut self, depth: u32, loops: &[(u32, u32)]) {
        let deep = depth >= 4;
        match self.rnd(20) {
            0..=6 => self.alu(""),
            7 => {
                let g = self.cond(0);
                self.alu(&g);
            }
            8..=10 if !deep => {
                // if / if-else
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
                // counted loop: counter = data & 7
                let ctr = 10 + loops.len() as u32;
                let (top, cont, end) = (self.label(), self.label(), self.label());
                let a = self.rnd(7);
                self.line(&format!("and r{ctr}, r{a}, 7"));
                self.line(&format!("L{top}:"));
                self.line(&format!("cmp.eq.u32 p2, r{ctr}, 0"));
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
            13 | 14 if !loops.is_empty() => {
                // break or continue of the innermost loop
                let (cont, end) = *loops.last().unwrap();
                let g = self.cond(3);
                let t = if self.rnd(2) == 0 { cont } else { end };
                self.line(&format!("{g}bra L{t}"));
            }
            15 => {
                // early exit, branched or predicated
                let g = self.cond(4);
                if self.rnd(2) == 0 {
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
            16 => self.line("barrier.wait"),
            _ => self.alu(""),
        }
    }
}

fn gen_cf_kernel(seed: u64) -> String {
    let mut g = CfGen { seed: seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1, out: String::new(), labels: 0, sites: 0 };
    g.line("ld.arg r8, [0]\nld.arg r7, [1]\nmov r6, %lid.x\nmad.u32 r6, %wgid.x, %wgsize.x, r6");
    g.line("shl r9, r6, 2\nadd r7, r7, r9\nld.global.u32 r0, [r7]\nshl r9, r6, 5\nadd r9, r9, r8");
    g.line("mul.u32 r1, r0, 2654435761\nxor r1, r1, r6\nshr.u32 r2, r0, 7\nadd r3, r6, 17\nmov r4, 0\nmov r5, 1");
    let n = 4 + g.rnd(8);
    g.block(0, &[], n);
    g.store_state("");
    g.out
}

/// Execute one thread of `k` sequentially.
pub(super) fn scalar_run(
    k: &Kernel,
    params: &[u32],
    tid: u32,
    ntid: u32,
    ctaid: u32,
    mem: &mut std::collections::HashMap<u32, u32>,
) {
    let mut r = [0u32; 256];
    let mut p = [false; 8];
    let mut pc = 0usize;
    let val = |o: &Operand, r: &[u32; 256], p: &[bool; 8]| -> u32 {
        match *o {
            Operand::Reg(x) => r[x as usize],
            Operand::Imm(v) => v,
            Operand::Pred { idx, neg } => (p[idx as usize] != neg) as u32,
            Operand::Sreg(s) => match s {
                Sreg::Tid(0) => tid,
                Sreg::Ntid(0) => ntid,
                Sreg::Ctaid(0) => ctaid,
                _ => panic!("sreg {s}"),
            },
            Operand::Mem { .. } | Operand::Vec { .. } | Operand::None => 0,
        }
    };
    for _ in 0..1_000_000 {
        let ins = &k.instrs[pc];
        let on = ins.guard.map(|(g, neg)| p[g as usize] != neg).unwrap_or(true);
        pc += 1;
        if !on {
            continue;
        }
        let a = val(&ins.srcs[0], &r, &p);
        let b = val(&ins.srcs[1], &r, &p);
        let c = val(&ins.srcs[2], &r, &p);
        let res = match ins.op {
            Opcode::Mov => a,
            Opcode::Add => a.wrapping_add(b),
            Opcode::Sub => a.wrapping_sub(b),
            Opcode::Mul => a.wrapping_mul(b),
            Opcode::Mad => a.wrapping_mul(b).wrapping_add(c),
            Opcode::And => a & b,
            Opcode::Or => a | b,
            Opcode::Xor => a ^ b,
            Opcode::Shl => a.checked_shl(b).unwrap_or(0),
            Opcode::Shr => a.checked_shr(b).unwrap_or(0),
            Opcode::Min => a.min(b),
            Opcode::Max => a.max(b),
            Opcode::Setp(cmp) => {
                let t = match cmp {
                    Cmp::Eq => a == b,
                    Cmp::Ne => a != b,
                    Cmp::Lt => a < b,
                    Cmp::Ge => a >= b,
                    _ => panic!("{cmp:?}"),
                };
                p[ins.dst_pred().unwrap() as usize] = t;
                continue;
            }
            Opcode::Ld(Space::Param) => match ins.srcs[0] {
                Operand::Mem { off, .. } => params[off as usize],
                _ => unreachable!(),
            },
            Opcode::Ld(Space::Global) | Opcode::St(Space::Global) => {
                let Operand::Mem { base, off } = ins.srcs[0] else { unreachable!() };
                let addr = base.map(|x| r[x as usize]).unwrap_or(0).wrapping_add(off as u32);
                if let Opcode::St(_) = ins.op {
                    mem.insert(addr, b);
                    continue;
                }
                *mem.get(&addr).unwrap_or(&0)
            }
            Opcode::Bra => {
                pc = ins.target as usize;
                continue;
            }
            Opcode::Exit => return,
            Opcode::Bar | Opcode::Nop => continue,
            o => panic!("scalar interpreter: {o:?}"),
        };
        r[ins.dst_reg().unwrap() as usize] = res;
    }
    panic!("thread {tid} did not terminate");
}

#[test]
fn simt_random_control_flow_matches_scalar_interpreter() {
    let mut cfgs: Vec<(String, GpuConfig)> =
        ["edu-tiny", "edu-small"].iter().map(|p| (p.to_string(), preset(p).unwrap())).collect();
    let mut wide = preset("edu-small").unwrap();
    wide.warp_size = 64;
    wide.max_warps_per_sm = 32;
    cfgs.push(("warp64".into(), wide));
    let (block, grid) = (72u32, 2u32); // partial last warp for every warp size
    let n = block * grid;
    let mut divergent = 0;
    for seed in 0..150u64 {
        let src = gen_cf_kernel(seed);
        let k = Gpu::assemble(&src).unwrap_or_else(|e| panic!("seed {seed}: {e}\n{src}"));
        let mut s = seed + 1;
        let input: Vec<u32> = (0..n).map(|_| lcg(&mut s)).collect();
        // Reference: every thread on its own.
        let (out_base, in_base) = (GLOBAL_BASE as u32, GLOBAL_BASE as u32 + (32 * n).div_ceil(256) * 256 + 256);
        let mut mem = std::collections::HashMap::new();
        for (i, v) in input.iter().enumerate() {
            mem.insert(in_base + 4 * i as u32, *v);
        }
        for t in 0..n {
            scalar_run(&k, &[out_base, in_base], t % block, block, t / block, &mut mem);
        }
        let want: Vec<u32> = (0..8 * n).map(|i| *mem.get(&(out_base + 4 * i)).unwrap_or(&0)).collect();
        for (name, cfg) in &cfgs {
            let mut g = Gpu::new(cfg.clone()).unwrap();
            let out = g.alloc(32 * n as u64);
            let inp = g.alloc(4 * n as u64);
            assert_eq!((out as u32, inp as u32), (out_base, in_base));
            g.write_u32s(inp, &input);
            let st = g.launch(&k, [grid, 1, 1], [block, 1, 1], &[out as u32, inp as u32]).unwrap();
            divergent += st.divergent_branches;
            let got = g.read_u32s(out, 8 * n as usize);
            if got != want {
                let t = (0..n as usize).find(|&t| got[8 * t..8 * t + 8] != want[8 * t..8 * t + 8]).unwrap();
                panic!(
                    "seed {seed} on {name}: thread {t}: got {:x?} want {:x?}\n{}",
                    &got[8 * t..8 * t + 8],
                    &want[8 * t..8 * t + 8],
                    k.disasm()
                );
            }
        }
    }
    assert!(divergent > 1000, "the generator should produce divergent branches ({divergent})");
}

#[test]
fn special_registers() {
    // A 3-D block whose size is not a multiple of the warp size, in a 3-D grid.
    let src = "ld.arg r0, [0]
        mov r1, %lid.x\nmov r2, %lid.y\nmov r3, %lid.z
        mov r4, %wgsize.x\nmov r5, %wgsize.y\nmov r6, %wgsize.z
        mov r7, %wgid.x\nmov r8, %wgid.y\nmov r9, %wgid.z
        mov r10, %nwg.x\nmov r11, %nwg.y\nmov r12, %nwg.z
        mov r13, %lane\nmov r14, %sgsize\nmov r15, %sgid\nmov r16, %cuid\nmov r17, %clock
        // linear block and thread index -> output slot of 20 words
        mad.u32 r20, r9, r11, r8\nmad.u32 r20, r20, r10, r7
        mad.u32 r21, r3, r5, r2\nmad.u32 r21, r21, r4, r1
        mul.u32 r22, r4, r5\nmul.u32 r22, r22, r6\nmad.u32 r20, r20, r22, r21
        mul.u32 r20, r20, 80\nadd r20, r20, r0
        st.global.u32 [r20], r1\nst.global.u32 [r20+4], r2\nst.global.u32 [r20+8], r3
        st.global.u32 [r20+12], r4\nst.global.u32 [r20+16], r5\nst.global.u32 [r20+20], r6
        st.global.u32 [r20+24], r7\nst.global.u32 [r20+28], r8\nst.global.u32 [r20+32], r9
        st.global.u32 [r20+36], r10\nst.global.u32 [r20+40], r11\nst.global.u32 [r20+44], r12
        st.global.u32 [r20+48], r13\nst.global.u32 [r20+52], r14\nst.global.u32 [r20+56], r15
        st.global.u32 [r20+60], r16\nst.global.u32 [r20+64], r17\nmov r18, %clock\nst.global.u32 [r20+68], r18";
    let k = Gpu::assemble(src).unwrap();
    for p in ["edu-tiny", "edu-small"] {
        let mut g = gpu(p);
        let (block, grid) = ([5u32, 3, 2], [2u32, 3, 2]);
        let tpb = 30;
        let nblocks = 12;
        let d = g.alloc(80 * tpb * nblocks);
        g.launch(&k, grid, block, &[d as u32]).unwrap();
        let out = g.read_u32s(d, 20 * (tpb * nblocks) as usize);
        let ws = g.cfg.warp_size;
        for b in 0..nblocks as u32 {
            for t in 0..tpb as u32 {
                let o = &out[20 * (b * tpb as u32 + t) as usize..][..20];
                let want = [t % 5, (t / 5) % 3, t / 15, 5, 3, 2, b % 2, (b / 2) % 3, b / 6, 2, 3, 2, t % ws, ws];
                assert_eq!(o[..14], want, "{p} block {b} thread {t}");
                assert!(o[14] < g.cfg.max_warps_per_sm && o[15] < g.cfg.num_sms, "{p}: warpid/smid {o:?}");
                assert!(o[17] > o[16] && o[16] > 0, "{p}: %clock must advance: {} {}", o[16], o[17]);
            }
        }
    }
}

#[test]
fn shuffles_and_votes_with_inactive_lanes() {
    // 20 threads in a 32-lane warp: lanes 20..31 do not exist. Inside the
    // `if`, only even lanes are active. Shuffles from an inactive or
    // out-of-range lane return the caller's own value; idx wraps modulo the
    // warp size; votes only see active lanes.
    let src = "ld.arg r0, [0]
        mov r1, %lane
        mul.u32 r2, r1, 10               // value = 10 * lane
        shl r3, r1, 5\nadd r3, r3, r0     // 8 words per lane
        and r4, r1, 1\ncmp.eq.u32 p0, r4, 0
        @!p0 bra SKIP
        sgshuffle.idx.b32 r5, r2, 35     // lane 3 (inactive: odd) -> own
        sgshuffle.idx.b32 r6, r2, 34     // lane 2 (active)
        sgshuffle.down.b32 r7, r2, 2     // lane+2 (active unless out of range)
        sgshuffle.up.b32 r8, r2, 1       // lane-1: odd, inactive -> own
        sgshuffle.xor.b32 r9, r2, 2      // lane^2 (active)
        cmp.lt.u32 p1, r1, 8
        sgvote.ballot.b32 r10, p1
        sgvote.all p2, p0\nsel.u32 r11, 1, 0, p2
        sgvote.any p3, !p0\nsel.u32 r12, 1, 0, p3
        st.global.u32 [r3], r5\nst.global.u32 [r3+4], r6\nst.global.u32 [r3+8], r7
        st.global.u32 [r3+12], r8\nst.global.u32 [r3+16], r9\nst.global.u32 [r3+20], r10
        st.global.u32 [r3+24], r11\nst.global.u32 [r3+28], r12
        SKIP:
        sgvote.ballot.b32 r13, p0        // full warp again: 10 even lanes of 20
        sgshuffle.down.b32 r14, r2, 1    // lane 19 reads lane 20, which does not exist
        @!p0 st.global.u32 [r3], r13\n@!p0 st.global.u32 [r3+4], r14";
    let mut g = gpu("edu-small");
    let d = g.alloc(32 * 20);
    g.launch(&Gpu::assemble(src).unwrap(), [1, 1, 1], [20, 1, 1], &[d as u32]).unwrap();
    let out = g.read_u32s(d, 8 * 20);
    let evens = (0..20).filter(|l| l % 2 == 0).fold(0u32, |m, l| m | 1 << l);
    for lane in 0..20u32 {
        let o = &out[8 * lane as usize..][..8];
        let v = |l: u32| 10 * l;
        if lane % 2 == 0 {
            let down = if lane + 2 < 20 { v(lane + 2) } else { v(lane) };
            assert_eq!(o, [v(lane), v(2), down, v(lane), v(lane ^ 2), 0b1_0101_0101 & 0xff, 1, 0], "lane {lane}");
        } else {
            let down = if lane + 1 < 20 { v(lane + 1) } else { v(lane) };
            assert_eq!(o[..2], [evens, down], "lane {lane}");
        }
    }
}

#[test]
fn narrow_loads_and_stores_extend_and_preserve_neighbours() {
    for space in ["global", "shared"] {
        let (setup, base, back) = if space == "global" {
            ("", "mov r1, r0", "")
        } else {
            (
                ".local 16\nld.global.u32 r9, [r0]\nst.local.u32 [0], r9\nld.global.u32 r9, [r0+4]\nst.local.u32 [4], r9\n",
                "mov r1, 0",
                "ld.local.u32 r9, [0]\nst.global.u32 [r0], r9\nld.local.u32 r9, [4]\nst.global.u32 [r0+4], r9\n",
            )
        };
        let src = format!(
            "ld.arg r0, [0]\n{setup}{base}
             ld.{space}.u8 r2, [r1+1]\nld.{space}.s8 r3, [r1+1]\nld.{space}.u16 r4, [r1+2]\nld.{space}.s16 r5, [r1+2]
             ld.{space}.s8 r6, [r1+0]\nld.{space}.u32 r7, [r1+4]
             st.{space}.u8 [r1+5], 0x1ab\nst.{space}.s16 [r1+6], -2
             {back}st.global.u32 [r0+8], r2\nst.global.u32 [r0+12], r3\nst.global.u32 [r0+16], r4
             st.global.u32 [r0+20], r5\nst.global.u32 [r0+24], r6\nst.global.u32 [r0+28], r7"
        );
        let mut g = gpu("edu-small");
        let d = g.alloc(32);
        g.write(d, &[0x7f, 0x80, 0xfe, 0xff, 0x11, 0x22, 0x33, 0x44]);
        g.launch(&Gpu::assemble(&src).unwrap(), [1, 1, 1], [1, 1, 1], &[d as u32]).unwrap();
        let o = g.read_u32s(d, 8);
        assert_eq!(o[1], 0xfffe_ab11, "{space}: narrow stores must keep the other bytes");
        assert_eq!(o[2..], [0x80, 0xffff_ff80, 0xfffe, 0xffff_fffe, 0x7f, 0x4433_2211], "{space}");
    }
    // Shared memory is bounded by `.local`; a negative offset wraps around
    // the 32-bit address space and is out of bounds too.
    let mut g = gpu("edu-small");
    for (ld, ok) in [
        ("ld.local.u32 r1, [12]", true),
        ("ld.local.u32 r1, [16]", false),
        ("ld.local.u8 r1, [15]", true),
        ("mov r2, 0\nld.local.u8 r1, [r2-1]", false),
    ] {
        let k = Gpu::assemble(&format!(".local 16\n{ld}")).unwrap();
        let r = g.launch(&k, [1, 1, 1], [1, 1, 1], &[]);
        assert_eq!(r.is_ok(), ok, "{ld}: {r:?}");
        if !ok {
            assert!(r.unwrap_err().to_string().contains("out-of-bounds local-memory"));
        }
    }
}

#[test]
fn global_atomics_under_contention_across_sms() {
    // Every thread of 64 blocks takes a ticket from one counter and adds to
    // a second; the tickets are a permutation, and the result does not
    // depend on the number of host threads simulating the SMs.
    let src = "ld.arg r0, [0]\nld.arg r1, [1]
        mov r2, %lid.x\nmad.u32 r2, %wgid.x, %wgsize.x, r2
        atom.global.add.u32 r3, [r0], 1
        atom.global.add.u32 r4, [r0+4], r2
        atom.global.max.s32 r5, [r0+8], r2
        atom.global.exch.b32 r6, [r0+12], r2
        shl r7, r2, 2\nadd r7, r7, r1\nst.global.u32 [r7], r3";
    let k = Gpu::assemble(src).unwrap();
    let n = 64 * 128u32;
    let mut results = vec![];
    for threads in [1, 2, 4] {
        let mut cfg = preset("research-medium").unwrap();
        cfg.host_threads = threads;
        let mut g = Gpu::new(cfg).unwrap();
        let (c, t) = (g.alloc(16), g.alloc(4 * n as u64));
        g.launch(&k, [64, 1, 1], [128, 1, 1], &[c as u32, t as u32]).unwrap();
        let cnt = g.read_u32s(c, 4);
        let mut tickets = g.read_u32s(t, n as usize);
        assert_eq!(cnt[..3], [n, (0..n).sum::<u32>(), n - 1]);
        assert!(cnt[3] < n);
        results.push((cnt.clone(), tickets.clone()));
        tickets.sort_unstable();
        assert!(tickets.iter().enumerate().all(|(i, &v)| v == i as u32), "tickets are a permutation");
    }
    assert!(results.windows(2).all(|w| w[0] == w[1]), "independent of host threads");
}

#[test]
fn overrunning_a_buffer_is_reported_even_when_the_next_one_follows() {
    // 64 words = 256 bytes, exactly the allocation alignment: the word past
    // the end of `a` would be the first word of `b` without the guard.
    let mut g = gpu("edu-small");
    let a = g.alloc(4 * 64);
    let b = g.alloc(4 * 64);
    assert!(b >= a + 4 * 64 + 4, "allocations are separated");
    let k = Gpu::assemble("ld.arg r0, [0]\nmov r1, %lid.x\nshl r1, r1, 2\nadd r1, r1, r0\nst.global.u32 [r1], r1\n")
        .unwrap();
    g.launch(&k, [1, 1, 1], [64, 1, 1], &[a as u32]).unwrap();
    let e = g.launch(&k, [1, 1, 1], [65, 1, 1], &[a as u32]).unwrap_err().to_string();
    assert!(e.contains("out-of-bounds global access") && e.contains("thread 64"), "{e}");
    assert_eq!(g.read_u32s(b, 64), vec![0; 64], "the neighbouring buffer is untouched");
}

#[test]
fn exhausting_device_memory_is_an_error() {
    let mut g = gpu("edu-tiny");
    let a = g.alloc(1024);
    for bytes in [GLOBAL_LIMIT, u64::MAX, u64::MAX - 100] {
        let e = g.try_alloc(bytes).unwrap_err().to_string();
        assert!(e.contains("out of memory"), "{e}");
    }
    // The device is still usable and the failed requests reserved nothing.
    let b = g.try_alloc(1024).unwrap();
    assert_eq!(b, a + 1024 + 256);
    g.free_all();
    assert_eq!(g.try_alloc(4).unwrap(), GLOBAL_BASE);
}

#[test]
fn allocations_are_zeroed_without_a_buffer_of_their_size() {
    let mut g = gpu("edu-tiny");
    // The whole device in one allocation: nothing is allocated on the host
    // until the buffer is written.
    let whole = GLOBAL_BYTES - 256;
    assert_eq!(Gpu::alloc_footprint(whole), Some(GLOBAL_BYTES));
    let a = g.try_alloc(whole).unwrap();
    assert_eq!(g.mem.num_pages(), 0);
    assert!(g.try_alloc(1).is_err());
    // Memory reused after free_all reads zero again.
    g.write_u32s(a + 8188, &[7, 8, 9]);
    g.free_all();
    let b = g.try_alloc(16 << 10).unwrap();
    assert_eq!(b, a);
    assert_eq!(g.read_u32s(b + 8188, 3), vec![0; 3]);
    assert_eq!(Gpu::alloc_footprint(u64::MAX), None);
}

#[test]
fn occupancy_rejects_invalid_blocks() {
    let g = gpu("edu-small");
    let k = Gpu::assemble("mov r1, %lid.x\n").unwrap();
    for block in [[0, 1, 1], [65536, 65536, 1], [4097, 1, 1], [1 << 31, 2, 2]] {
        assert!(g.occupancy(&k, block).is_err(), "{block:?}");
    }
    assert_eq!(g.occupancy(&k, [256, 1, 1]).unwrap().0, 4);
}

#[test]
fn atomics_without_active_lanes_are_not_counted() {
    // Lanes >= 40 are guarded off: the second warp of 64 has no active lane
    // for both atomics, the first one executes them.
    let src = ".local 4\nld.arg r0, [0]\nmov r1, %lid.x\ncmp.lt.u32 p0, r1, 32
        @p0 atom.global.add.u32 r2, [r0], 1\n@p0 atom.local.add.u32 r3, [0], 1
        @p0 ld.global.u32 r4, [r0]\n@p0 ld.local.u32 r4, [0]";
    let k = Gpu::assemble(src).unwrap();
    for model in [ExecModel::Simt, ExecModel::Its] {
        let mut cfg = preset("edu-small").unwrap();
        cfg.exec_model = model;
        let mut g = Gpu::new(cfg).unwrap();
        let c = g.alloc(4);
        let s = g.launch(&k, [1, 1, 1], [64, 1, 1], &[c as u32]).unwrap();
        assert_eq!((s.atomic_insts, s.global_load_insts, s.shared_insts), (2, 1, 2), "{model:?}");
    }
}

/// A long streaming kernel keeps the DRAM controller's bookkeeping (row
/// epochs, calendar bookings beyond their windows, activates, booked columns,
/// posted writes) bounded by the traffic in flight: once the grid is large
/// enough to fill the device and its L2 (whose write-back at the end of the
/// launch is the largest burst), a grid several times larger needs no more
/// of it. A controller that booked ever further ahead without backpressure
/// grew without bound here.
#[test]
fn streaming_kernels_keep_dram_bookkeeping_bounded() {
    let k = Gpu::assemble(example!("vector_add.simt")).unwrap();
    for (p, small_n, large_n) in [("edu-small", 1u32 << 17, 1u32 << 20), ("research-medium", 1 << 19, 1 << 21)] {
        let peak = |n: u32| {
            let mut g = gpu(p);
            g.cfg.warm_caches = true; // keep the memory system for inspection
            let (da, db, dc) = (g.alloc(4 * n as u64), g.alloc(4 * n as u64), g.alloc(4 * n as u64));
            let s = g.launch(&k, [n / 256, 1, 1], [256, 1, 1], &[da as u32, db as u32, dc as u32, n]).unwrap();
            let ms = &g.warm.as_ref().expect("memory kept").1;
            assert!(ms.dram.stats.reads + ms.dram.stats.writes >= (3 * n as u64) / 16, "{p}: the stream reached DRAM");
            (ms.dram.peak_storage, s.cycles)
        };
        let (small, c_small) = peak(small_n);
        let (large, c_large) = peak(large_n);
        assert!(c_large > 3 * c_small, "{p}: the larger grid runs longer ({c_small} vs {c_large} cycles)");
        assert!(small > 0, "{p}: the controller held some state");
        assert!(
            large <= small + small / 4 + 256,
            "{p}: DRAM bookkeeping grew with the grid: {small} entries at {small_n} elements, {large} at {large_n}"
        );
    }
}

/// A launch longer than the timeline's bound keeps at most
/// `MAX_TIMELINE_SAMPLES` samples: adjacent ones merge in pairs, and the
/// series equals the one a run with the coarser interval records. Nothing
/// else changes.
#[test]
fn long_launches_keep_a_bounded_timeline() {
    use super::sm::MAX_TIMELINE_SAMPLES;
    let src = "
        ld.arg r0, [0]
        mov r2, 0
    LOOP:
        cmp.ge.u32 p0, r2, r0
        @p0 bra END
        add r2, r2, 1
        bra LOOP
    END:
        exit
    ";
    let k = Gpu::assemble(src).unwrap();
    let run = |interval: u64| {
        let mut cfg = preset("edu-tiny").unwrap();
        cfg.timeline_interval = interval;
        let mut g = Gpu::new(cfg).unwrap();
        g.launch(&k, [1, 1, 1], [32, 1, 1], &[60_000]).unwrap()
    };
    let fine = run(1);
    assert!(fine.cycles > 2 * MAX_TIMELINE_SAMPLES as u64, "the launch outlasts the bound: {}", fine.cycles);
    assert!(fine.timeline.len() <= MAX_TIMELINE_SAMPLES, "{} samples", fine.timeline.len());
    assert!(fine.mem_timeline.len() <= MAX_TIMELINE_SAMPLES + 1);
    // Regular: every sample but the last covers the same interval.
    let every = fine.timeline[1].cycle - fine.timeline[0].cycle;
    assert!(every.is_power_of_two() && every >= 2, "{every}");
    assert!(fine.timeline.windows(2).rev().skip(1).all(|w| w[1].cycle - w[0].cycle == every));
    // The run with that interval records the same series.
    let coarse = run(every);
    assert_eq!(fine.timeline.len(), coarse.timeline.len());
    for (a, b) in fine.timeline.iter().zip(&coarse.timeline) {
        assert_eq!((a.cycle, a.sm, a.issued, a.stalls, a.pipe_busy), (b.cycle, b.sm, b.issued, b.stalls, b.pipe_busy));
        assert_eq!((a.smem_busy, a.mem_requests), (b.smem_busy, b.mem_requests));
        assert!((a.active_warps - b.active_warps).abs() < 1e-9 && (a.barrier_warps - b.barrier_warps).abs() < 1e-9);
    }
    assert_eq!(fine.mem_timeline, coarse.mem_timeline);
    // The rest of the statistics do not depend on the timeline.
    let none = run(0);
    assert_eq!((fine.cycles, fine.warp_insts, fine.stalls), (none.cycles, none.warp_insts, none.stalls));
    let issued: u64 = fine.timeline.iter().map(|t| t.issued).sum();
    assert_eq!(issued, fine.warp_insts);
}

/// The DRAM commands of kernels on every preset keep every timing rule
/// (see `mem::dram::check`): a streaming kernel, a tiled matrix product
/// and global atomics.
#[test]
fn dram_commands_of_kernels_keep_the_timing_rules() {
    let vadd = Gpu::assemble(example!("vector_add.simt")).unwrap();
    let mm = Gpu::assemble(example!("matmul_tiled.simt")).unwrap();
    let hist = Gpu::assemble(example!("histogram_atomic.simt")).unwrap();
    let n = if cfg!(debug_assertions) { 1u32 << 14 } else { 1 << 18 };
    for p in PRESETS {
        let mut g = gpu(p);
        g.cfg.warm_caches = true;
        let (a, b, c) = (g.alloc(4 * n as u64), g.alloc(4 * n as u64), g.alloc(4 * n as u64));
        let bins = g.alloc(4 * 256);
        // A first launch builds the memory system kept for the next ones.
        g.launch(&vadd, [1, 1, 1], [32, 1, 1], &[a as u32, b as u32, c as u32, 32]).unwrap();
        type Launch<'k> = (&'k Kernel, [u32; 3], [u32; 3], Vec<u32>);
        let launches: [Launch; 3] = [
            (&vadd, [n / 256, 1, 1], [256, 1, 1], vec![a as u32, b as u32, c as u32, n]),
            (&mm, [8, 8, 1], [16, 16, 1], vec![a as u32, b as u32, c as u32, 128]),
            (&hist, [n / 256, 1, 1], [256, 1, 1], vec![a as u32, bins as u32, n, 64]),
        ];
        for (k, grid, block, args) in launches {
            g.warm.as_mut().expect("memory kept").1.dram.log = Some(Vec::new());
            g.launch(k, grid, block, &args).unwrap();
            let ms = &g.warm.as_ref().expect("memory kept").1;
            let rep = crate::mem::dram::check::check(&ms.dram);
            assert!(rep.columns > 0, "{p}: no DRAM traffic");
            assert!(rep.hard.is_empty(), "{p}:\n{}", rep.hard_summary());
        }
    }
}

//! Tests of the GPU memory side: L2 slices and the crossbar.

use super::*;

/// Every warp stores 32 consecutive words (one 128-byte segment, four
/// sectors) at `base + warp * stride`, `iters` times (the address advances
/// by `total warps * stride` each time).
fn store_kernel() -> Kernel {
    Gpu::assemble(
        ".kernel store_stride
        ld.param r0, [0]           // base
        ld.param r1, [1]           // stride between warps (bytes)
        ld.param r2, [2]           // iterations
        mov r4, %ctaid.x
        mov r5, %ntid.x
        mov r6, %tid.x
        mad.lo.u32 r7, r4, r5, r6  // global thread id
        shr.u32 r8, r7, 5          // global warp id
        and.b32 r9, r7, 31         // lane
        mov r10, %nctaid.x
        mul.lo.u32 r10, r10, r5
        shr.u32 r10, r10, 5        // total warps
        mul.lo.u32 r11, r10, r1    // bytes per iteration
        mul.lo.u32 r12, r8, r1
        shl r13, r9, 2
        add r12, r12, r13
        add r12, r12, r0           // this lane's first address
        mov r14, 0
    loop:
        st.global.u32 [r12], r7
        add r12, r12, r11
        add r14, r14, 1
        setp.lt.u32 p0, r14, r2
        @p0 bra loop
        exit",
    )
    .unwrap()
}

/// edu-small with `slices` L2 slices of one port each, `interleave` bytes
/// per slice in turn.
fn sliced(slices: u32, interleave: u32) -> GpuConfig {
    let mut c = preset("edu-small").unwrap();
    c.l2_slices = slices;
    c.l2.ports = slices;
    c.l2.mshrs = 64 * slices;
    c.xbar.interleave_bytes = interleave;
    c
}

fn run_store(cfg: GpuConfig, stride: u32, iters: u32) -> LaunchStats {
    let mut g = Gpu::new(cfg).unwrap();
    let k = store_kernel();
    let (grid, block) = (16u32, 128u32);
    let warps = grid * block / 32;
    let buf = g.alloc((warps * stride * iters) as u64);
    let st = g.launch(&k, [grid, 1, 1], [block, 1, 1], &[buf as u32, stride, iters]).unwrap();
    // Functional check: the last iteration's values.
    let last = buf + ((iters - 1) * warps * stride) as u64;
    for w in [0, warps - 1] {
        let v = g.read_u32s(last + (w * stride) as u64, 32);
        assert_eq!(v, (w * 32..w * 32 + 32).collect::<Vec<u32>>());
    }
    st
}

#[test]
fn defaults_keep_one_l2_and_no_crossbar() {
    for p in PRESETS {
        let c = preset(p).unwrap();
        assert_eq!(c.l2_slices, 1, "{p}");
        assert!(c.xbar.is_ideal(), "{p}");
    }
    let st = run_store(preset("edu-small").unwrap(), 128, 4);
    assert!(st.l2_slices.is_empty());
    assert_eq!(st.xbar, crate::mem::XbarStats::default());
}

/// Store bandwidth into the L2 when each slice accepts one sector per
/// cycle: the four CUs could send 16 sectors per cycle, so the slices are
/// the bottleneck and throughput grows with their number. Slices
/// interleave by sector here, so the four sectors of an SG's segment go to
/// four slices.
#[test]
fn l2_bandwidth_scales_with_slices() {
    let iters = 16;
    let sectors = |st: &LaunchStats| st.l2.accesses;
    let cyc: Vec<(u32, LaunchStats)> =
        [1u32, 2, 4].iter().map(|&s| (s, run_store(sliced(s, 32), 128, iters))).collect();
    let total = sectors(&cyc[0].1);
    assert_eq!(total, 16 * 4 * 4 * iters as u64, "one access per sector");
    for (s, st) in &cyc {
        assert_eq!(sectors(st), total);
        // Every slice does its share and each accepts one access per cycle.
        let busiest = st.l2_slices.iter().map(|x| x.accesses).max().unwrap_or(st.l2.accesses);
        assert_eq!(busiest, total / *s as u64, "{s} slices: accesses spread evenly");
        let store_cycles = st.cycles - st.cycles.min(preset("edu-small").unwrap().kernel_launch_latency as u64);
        assert!(store_cycles >= busiest, "{s} slices: at most one access per slice per cycle");
    }
    let c1 = cyc[0].1.cycles as f64;
    let c4 = cyc[2].1.cycles as f64;
    assert!(cyc[1].1.cycles < cyc[0].1.cycles && cyc[2].1.cycles < cyc[1].1.cycles);
    // Kernel launch overhead and the tail are fixed costs; the store phase
    // shrinks almost 4x.
    let launch = preset("edu-small").unwrap().kernel_launch_latency as f64;
    let speedup = (c1 - launch) / (c4 - launch);
    assert!(speedup > 3.0, "4 slices vs 1: store phase {c1} -> {c4} cycles, speedup {speedup:.2}");
}

/// The same stores, either spread over all slices (consecutive 256-byte
/// chunks) or all to one slice (a stride of `slices x 256` bytes).
#[test]
fn a_slice_hot_spot_is_slower_than_spread_accesses() {
    let spread = run_store(sliced(4, 256), 256, 16);
    let hot = run_store(sliced(4, 256), 4 * 256, 16);
    assert_eq!(spread.l2.accesses, hot.l2.accesses);
    let busy: Vec<u64> = hot.l2_slices.iter().map(|x| x.accesses).collect();
    assert_eq!(busy[1..], [0, 0, 0], "hot spot: every access in slice 0");
    assert!(spread.l2_slices.iter().all(|x| x.accesses == spread.l2.accesses / 4));
    // One port takes every access: at least one cycle each.
    let launch = preset("edu-small").unwrap().kernel_launch_latency as u64;
    assert!(hot.cycles >= launch + hot.l2.accesses, "{} cycles", hot.cycles);
    // Spread, a segment's four sectors still share a slice, so the slices
    // are not all busy every cycle; the hot spot is still about twice as slow.
    assert!(hot.cycles as f64 > 1.8 * spread.cycles as f64, "hot {} vs spread {}", hot.cycles, spread.cycles);
    assert!(hot.l2_slices[0].port_stall_cycles > spread.l2_slices[0].port_stall_cycles);
}

/// A bandwidth-limited crossbar: one CU's request port carries
/// `port_bytes` per cycle, so a CU storing 32-byte sectors through a
/// 16-byte port takes two cycles per sector.
#[test]
fn crossbar_port_bandwidth_limits_a_cu() {
    let mut c = preset("edu-small").unwrap();
    c.num_sms = 1;
    c.l2_slices = 4;
    c.xbar = crate::mem::XbarConfig { latency: 5, port_bytes: 16, interleave_bytes: 256 };
    let mut g = Gpu::new(c.clone()).unwrap();
    let k = store_kernel();
    let iters = 32u32;
    let buf = g.alloc(4 * 128 * iters as u64);
    let st = g.launch(&k, [1, 1, 1], [128, 1, 1], &[buf as u32, 128, iters]).unwrap();
    let sectors = st.l2.accesses;
    assert_eq!(sectors, 4 * 4 * iters as u64);
    assert_eq!(st.xbar.request_bytes, sectors * 32);
    assert_eq!(st.xbar.requester_out_bytes, vec![sectors * 32]);
    // Two cycles per sector on the CU's port, after the launch overhead.
    let floor = c.kernel_launch_latency as u64 + 2 * sectors;
    assert!(st.cycles >= floor, "{} < {floor}", st.cycles);
    assert!(st.xbar.contention_cycles > 0);
    // Twice the port bandwidth: the port is no longer the limit.
    let mut c2 = c.clone();
    c2.xbar.port_bytes = 64;
    let mut g2 = Gpu::new(c2).unwrap();
    let buf2 = g2.alloc(4 * 128 * iters as u64);
    let st2 = g2.launch(&k, [1, 1, 1], [128, 1, 1], &[buf2 as u32, 128, iters]).unwrap();
    assert!(st2.cycles < st.cycles, "{} vs {}", st2.cycles, st.cycles);
}

/// Crossbar latency adds exactly twice its value to a dependent L1 miss
/// that hits in the L2 (request and response).
#[test]
fn crossbar_latency_on_a_load() {
    let k = Gpu::assemble(
        ".kernel two_loads
        ld.param r0, [0]
        ld.param r1, [1]
        ld.global.u32 r2, [r0]      // r2 = 0
        add r3, r1, r2              // the second load depends on the first
        ld.global.u32 r4, [r3]
        st.global.u32 [r0], r4
        exit",
    )
    .unwrap();
    let run = |lat: u32| {
        let mut c = preset("edu-small").unwrap();
        c.xbar.latency = lat;
        let mut g = Gpu::new(c).unwrap();
        let a = g.alloc(256);
        g.launch(&k, [1, 1, 1], [1, 1, 1], &[a as u32, a as u32 + 128]).unwrap().cycles
    };
    let (base, slow) = (run(0), run(10));
    // Two dependent loads (request and response each) and the final
    // store's request are on the critical path: the store is posted, but
    // the warp exits only once the L2 accepted it.
    assert_eq!(slow - base, 2 * 20 + 10);
}

#[test]
fn sliced_launches_are_deterministic_across_host_threads() {
    let mut runs = vec![];
    for t in [1u32, 2, 4] {
        let mut c = preset("research-medium").unwrap();
        c.l2_slices = 8;
        c.xbar = crate::mem::XbarConfig { latency: 4, port_bytes: 32, interleave_bytes: 256 };
        c.host_threads = t;
        runs.push(run_store(c, 256, 8));
    }
    assert_eq!(runs[0], runs[1]);
    assert_eq!(runs[0], runs[2]);
    assert_eq!(runs[0].l2_slices.len(), 8);
}

/// The write-back of dirty L2 lines at the end of a launch covers every
/// slice, and the energy model charges the crossbar traffic.
#[test]
fn end_of_launch_write_back_and_energy_cover_every_slice() {
    let one = run_store(preset("edu-small").unwrap(), 256, 4);
    let mut c = sliced(4, 256);
    c.xbar.port_bytes = 32;
    let four = run_store(c, 256, 4);
    // Every stored sector is a distinct dirty line that fits in the L2.
    assert_eq!(one.l2_flush_lines, one.l2.accesses);
    assert_eq!(four.l2_flush_lines, four.l2.accesses);
    assert_eq!(four.dram.writes, one.dram.writes);
    assert!(four.l2_slices.iter().all(|s| s.accesses == four.l2.accesses / 4));
    let xbar = four.energy.of("xbar");
    assert!(xbar > 0.0, "crossbar energy");
    assert_eq!(one.energy.of("xbar"), 0.0);
    // A slice is a quarter of the L2: each lookup costs less.
    let p1 = crate::energy::gpu_params(&preset("edu-small").unwrap());
    let p4 = crate::energy::gpu_params(&sliced(4, 256));
    let get = |p: &[crate::energy::Param], n: &str| p.iter().find(|x| x.name == n).unwrap().value;
    assert!(get(&p4, "l2.access_pj") < get(&p1, "l2.access_pj"));
}

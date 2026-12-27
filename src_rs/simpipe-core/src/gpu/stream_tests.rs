//! Tests of streams, timed copies and concurrent kernels (`gpu::stream`).

use super::stream::{copy_cycles, Plan};
use super::*;

/// `out[i] = in[i] * 3 + 1` for `n` elements, with `iters` dependent
/// multiply-adds per element so the kernel has some length.
fn work_kernel() -> Kernel {
    Gpu::assemble(
        ".kernel work
        ld.arg r0, [0]     // in
        ld.arg r1, [1]     // out
        ld.arg r2, [2]     // n
        ld.arg r3, [3]     // iterations
        mov r4, %wgid.x
        mov r5, %wgsize.x
        mov r6, %lid.x
        mad.u32 r7, r4, r5, r6
        cmp.ge.u32 p0, r7, r2
        @p0 exit
        shl r8, r7, 2
        add r9, r0, r8
        ld.global.u32 r10, [r9]
        mov r11, 0
        mov r13, 3
        mov r14, 1
    loop:
        mad.u32 r10, r10, r13, r14
        add r11, r11, 1
        cmp.lt.u32 p1, r11, r3
        @p1 bra loop
        add r12, r1, r8
        st.global.u32 [r12], r10
        exit",
    )
    .unwrap()
}

fn expected(v: u32, iters: u32) -> u32 {
    (0..iters).fold(v, |x, _| x.wrapping_mul(3).wrapping_add(1))
}

fn bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[test]
fn copy_time_is_latency_plus_bytes_over_bandwidth() {
    let mut g = Gpu::from_preset("edu-small").unwrap();
    let link = g.cfg.host_link;
    let n = 10_000u64;
    let a = g.alloc(n);
    let mut plan = Plan::new();
    plan.upload(0, a, &vec![7u8; n as usize]);
    let d = plan.download(0, a, n);
    let r = g.run_plan(&plan).unwrap();
    let one = link.latency as u64 + (n as f64 / link.bytes_per_cycle(g.cfg.clock_ghz)).ceil() as u64;
    assert_eq!(copy_cycles(&link, g.cfg.clock_ghz, n), one);
    assert_eq!(g.copy_cycles(n), one);
    let (up, down) = (&r.commands[0], &r.commands[1]);
    assert_eq!((up.start, up.end), (0, one));
    // The download starts when the upload has completed (same stream).
    assert_eq!((down.start, down.end), (one, 2 * one));
    assert_eq!(r.cycles, 2 * one);
    assert_eq!(r.download(d), vec![7u8; n as usize]);
    assert_eq!(r.link.upload_bytes, n);
    assert_eq!(r.link.download_busy_cycles, one - link.latency as u64);
}

/// The link's bandwidth is a rate in GB/s: at twice the GPU clock a copy
/// moves half the bytes per cycle and takes twice the transfer cycles, the
/// same time (it used to take the same cycles, so a faster GPU copied
/// faster). The presets keep their timing at their clock: 11.4 bytes per
/// cycle at 1.4 GHz. A configuration that still gives `bytes_per_cycle`
/// keeps its timing at its clock.
#[test]
fn copy_time_follows_the_gpu_clock() {
    let link = preset("edu-small").unwrap().host_link;
    for b in (1..200_000u64).step_by(7).chain([114, 1140, 16384, 65536]) {
        assert_eq!(copy_cycles(&link, 1.4, b), 1400 + (b as f64 / 11.4).ceil() as u64, "{b} bytes");
    }
    let (slow, fast) = (copy_cycles(&link, 1.4, 16384) - 1400, copy_cycles(&link, 2.8, 16384) - 1400);
    assert_eq!((slow, fast), (1438, 2875));
    let mut plan = Plan::new();
    let mut g = Gpu::new(GpuConfig { clock_ghz: 2.8, ..preset("edu-small").unwrap() }).unwrap();
    let a = g.alloc(16384);
    plan.upload(0, a, &[1; 16384]);
    assert_eq!(g.run_plan(&plan).unwrap().commands[0].end, 1400 + 2875);
    // The older key, at the configuration's clock.
    let old = |v: serde_json::Value| GpuConfig::from_partial_over(v, "edu-small").map(|c| c.host_link.bandwidth_gbs);
    assert!((old(serde_json::json!({"host_link": {"bytes_per_cycle": 10.0}})).unwrap() - 14.0).abs() < 1e-9);
    let at2 = old(serde_json::json!({"clock_ghz": 2.0, "host_link": {"bytes_per_cycle": 10.0}})).unwrap();
    assert!((at2 - 20.0).abs() < 1e-9);
    let both = old(serde_json::json!({"host_link": {"bytes_per_cycle": 10.0, "bandwidth_gbs": 5.0}}));
    assert!(both.unwrap_err().to_string().contains("not both"));
}

#[test]
fn copies_share_the_link_by_direction() {
    let mut c = preset("edu-small").unwrap();
    // 10 bytes per cycle.
    c.host_link = HostLinkConfig { latency: 100, bandwidth_gbs: 10.0 * c.clock_ghz, full_duplex: true };
    let mut g = Gpu::new(c.clone()).unwrap();
    let a = g.alloc(1000);
    let b = g.alloc(1000);
    // Two uploads on two streams: the second waits for the link's upload
    // direction (100 transfer cycles), not for the first's latency.
    let mut plan = Plan::new();
    plan.upload(0, a, &[1; 1000]);
    plan.upload(1, b, &[2; 1000]);
    let r = g.run_plan(&plan).unwrap();
    assert_eq!(r.commands[0].end, 200);
    assert_eq!(r.commands[1].end, 300);
    // An upload and a download overlap on a full-duplex link...
    let mut plan = Plan::new();
    plan.upload(0, a, &[1; 1000]);
    plan.download(1, b, 1000);
    let r = g.run_plan(&plan).unwrap();
    assert_eq!((r.commands[0].end, r.commands[1].end), (200, 200));
    // ... and take turns on a half-duplex one.
    c.host_link.full_duplex = false;
    let mut g = Gpu::new(c).unwrap();
    let (a, b) = (g.alloc(1000), g.alloc(1000));
    let mut plan = Plan::new();
    plan.upload(0, a, &[1; 1000]);
    plan.download(1, b, 1000);
    let r = g.run_plan(&plan).unwrap();
    assert_eq!((r.commands[0].end, r.commands[1].end), (200, 300));
}

#[test]
fn a_one_launch_plan_matches_a_launch() {
    let k = work_kernel();
    let n = 512u32;
    let input: Vec<u32> = (0..n).collect();
    let mut g1 = Gpu::from_preset("edu-small").unwrap();
    let (i1, o1) = (g1.alloc(4 * n as u64), g1.alloc(4 * n as u64));
    g1.write_u32s(i1, &input);
    let direct = g1.launch(&k, [4, 1, 1], [128, 1, 1], &[i1 as u32, o1 as u32, n, 20]).unwrap();
    let mut g2 = Gpu::from_preset("edu-small").unwrap();
    let (i2, o2) = (g2.alloc(4 * n as u64), g2.alloc(4 * n as u64));
    g2.write_u32s(i2, &input);
    let mut plan = Plan::new();
    let l = plan.launch(0, &k, [4, 1, 1], [128, 1, 1], &[i2 as u32, o2 as u32, n, 20]);
    let r = g2.run_plan(&plan).unwrap();
    assert_eq!(r.launch_stats(l), &direct);
    assert_eq!(r.cycles, direct.cycles);
    assert_eq!(g1.read_u32s(o1, n as usize), g2.read_u32s(o2, n as usize));
}

/// Two independent kernels of two WGs each on a 4-CU GPU: on one stream
/// they run one after the other, on two streams side by side on disjoint
/// CUs, with bit-identical results.
fn two_kernels(streams: [u32; 2], threads: u32) -> (stream::PlanResult, Vec<u32>, Vec<u32>) {
    let k = work_kernel();
    let mut c = preset("edu-small").unwrap();
    c.host_threads = threads;
    let mut g = Gpu::new(c).unwrap();
    let n = 256u32;
    let ins: Vec<u64> = (0..2).map(|_| g.alloc(4 * n as u64)).collect();
    let outs: Vec<u64> = (0..2).map(|_| g.alloc(4 * n as u64)).collect();
    let data: Vec<Vec<u32>> = (0..2).map(|j| (0..n).map(|i| i * 7 + j).collect()).collect();
    let mut plan = Plan::new();
    for j in 0..2 {
        plan.upload(streams[j], ins[j], &bytes(&data[j]));
        plan.launch(streams[j], &k, [2, 1, 1], [128, 1, 1], &[ins[j] as u32, outs[j] as u32, n, 200]);
    }
    let d0 = plan.download(streams[0], outs[0], 4 * n as u64);
    let d1 = plan.download(streams[1], outs[1], 4 * n as u64);
    let r = g.run_plan(&plan).unwrap();
    for (j, d) in [d0, d1].into_iter().enumerate() {
        let want: Vec<u32> = data[j].iter().map(|&v| expected(v, 200)).collect();
        assert_eq!(r.download_u32s(d), want, "kernel {j} streams {streams:?}");
    }
    let (a, b) = (r.download_u32s(d0), r.download_u32s(d1));
    (r, a, b)
}

#[test]
fn independent_kernels_on_two_streams_overlap() {
    let (serial, sa, sb) = two_kernels([0, 0], 1);
    let (conc, ca, cb) = two_kernels([0, 1], 1);
    assert_eq!((sa, sb), (ca, cb), "results are bit-identical");
    let span = |r: &stream::PlanResult| {
        let l: Vec<_> = r.commands.iter().filter(|c| c.kind == "launch").collect();
        (l[0].start, l[0].end, l[1].start, l[1].end)
    };
    let (s0, e0, s1, e1) = span(&serial);
    assert!(s1 >= e0, "one stream: the second kernel starts after the first");
    let (c0, f0, c1, f1) = span(&conc);
    assert!(c1 < f0, "two streams: the kernels overlap ({c0}..{f0}, {c1}..{f1})");
    let serial_kernels = (e1 - s0) as f64;
    let conc_kernels = (f1.max(f0) - c0.min(c1)) as f64;
    assert!(
        conc_kernels < 0.75 * serial_kernels,
        "kernels: {conc_kernels} cycles on two streams vs {serial_kernels} on one"
    );
    assert!(conc.cycles < serial.cycles);
    // Each kernel ran on two CUs of its own.
    for st in &conc.kernels {
        assert_eq!(st.sm_warp_insts.iter().filter(|&&n| n > 0).count(), 2, "{:?}", st.sm_warp_insts);
    }
    let cus: Vec<Vec<bool>> = conc.kernels.iter().map(|s| s.sm_warp_insts.iter().map(|&n| n > 0).collect()).collect();
    assert!((0..4).all(|i| !(cus[0][i] && cus[1][i])), "disjoint CUs: {cus:?}");
}

/// Overlapping kernels share the L2: the one that ends while the other
/// still runs writes nothing back; the last one writes back both kernels'
/// lines, as many as the two write back when they run one after another.
#[test]
fn the_last_overlapping_kernel_writes_back_the_l2() {
    let (serial, ..) = two_kernels([0, 0], 1);
    let (conc, ..) = two_kernels([0, 1], 1);
    let lines = |r: &stream::PlanResult| r.kernels.iter().map(|k| k.l2_flush_lines).collect::<Vec<_>>();
    let s = lines(&serial);
    assert!(s[0] > 0 && s[0] == s[1], "{s:?}");
    let launches: Vec<_> = conc.commands.iter().filter(|c| c.kind == "launch").collect();
    let (first, last) = if launches[0].end <= launches[1].end { (0, 1) } else { (1, 0) };
    let c = lines(&conc);
    assert_eq!(c[first], 0, "{c:?}");
    assert_eq!(c[last], s[0] + s[1], "{c:?}");
    let writes = |r: &stream::PlanResult| r.kernels.iter().map(|k| k.dram.writes).sum::<u64>();
    assert_eq!(writes(&serial), s[0] + s[1]);
    assert_eq!(writes(&conc), c[last], "no DRAM write is charged twice");
}

/// Two equal, independent kernels with `wgs` WGs each (more than the 4
/// CUs hold in one round) on one stream or on two: the cycles of the plan.
fn filling_kernels(wgs: u32, streams: [u32; 2]) -> u64 {
    let k = work_kernel();
    let mut g = Gpu::from_preset("edu-small").unwrap();
    let n = wgs * 128;
    let mut plan = Plan::new();
    for (j, &s) in streams.iter().enumerate() {
        let (i, o) = (g.alloc(4 * n as u64), g.alloc(4 * n as u64));
        let data: Vec<u32> = (0..n).map(|x| x * 3 + j as u32).collect();
        g.write_u32s(i, &data);
        plan.launch(s, &k, [wgs, 1, 1], [128, 1, 1], &[i as u32, o as u32, n, 200]);
    }
    g.run_plan(&plan).unwrap().cycles
}

/// A younger kernel spreads its WGs over the CUs as the older kernel frees
/// them, as on an idle GPU, so two kernels that each fill the GPU are no
/// slower on two streams than on one (faster when the older one leaves CUs
/// idle in its last round). The younger kernel used to put all its WGs on
/// the first CUs that drained, up to the occupancy limit: 1.4x as long.
#[test]
fn concurrent_kernels_that_fill_the_gpu_are_no_slower_than_serial() {
    for wgs in [6, 8, 10, 12, 16, 24] {
        let serial = filling_kernels(wgs, [0, 0]);
        let conc = filling_kernels(wgs, [0, 1]);
        eprintln!("{wgs} WGs: serial {serial}, concurrent {conc}");
        assert!(conc <= serial, "{wgs} WGs: {conc} cycles on two streams vs {serial} on one");
    }
}

#[test]
fn concurrent_plans_are_deterministic_across_host_threads() {
    let a = two_kernels([0, 1], 1).0;
    let b = two_kernels([0, 1], 4).0;
    assert_eq!(a, b);
}

#[test]
fn copies_overlap_with_compute() {
    let k = work_kernel();
    let mut g = Gpu::from_preset("edu-small").unwrap();
    let n = 1024u32;
    let (i, o) = (g.alloc(4 * n as u64), g.alloc(4 * n as u64));
    let big = g.alloc(64 * 1024);
    let mut plan = Plan::new();
    plan.launch(0, &k, [8, 1, 1], [128, 1, 1], &[i as u32, o as u32, n, 100]);
    plan.upload(1, big, &vec![5u8; 64 * 1024]);
    let r = g.run_plan(&plan).unwrap();
    let kernel = r.commands[0].end;
    let copy = r.commands[1].end;
    assert_eq!(copy, g.copy_cycles(64 * 1024));
    assert_eq!(r.cycles, kernel.max(copy), "the copy runs during the kernel");
    assert!(r.cycles < kernel + copy);
}

#[test]
fn events_order_streams() {
    let k = work_kernel();
    let mut g = Gpu::from_preset("edu-small").unwrap();
    let n = 128u32;
    let (a, b, c) = (g.alloc(4 * n as u64), g.alloc(4 * n as u64), g.alloc(4 * n as u64));
    let input: Vec<u32> = (0..n).collect();
    let mut plan = Plan::new();
    plan.upload(0, a, &bytes(&input));
    plan.record(0, "start");
    let l0 = plan.launch(0, &k, [1, 1, 1], [128, 1, 1], &[a as u32, b as u32, n, 10]);
    plan.record(0, "produced");
    // Stream 1 consumes stream 0's output.
    plan.wait(1, "produced");
    let l1 = plan.launch(1, &k, [1, 1, 1], [128, 1, 1], &[b as u32, c as u32, n, 10]);
    plan.record(1, "consumed");
    let d = plan.download(1, c, 4 * n as u64);
    let r = g.run_plan(&plan).unwrap();
    let want: Vec<u32> = input.iter().map(|&v| expected(expected(v, 10), 10)).collect();
    assert_eq!(r.download_u32s(d), want);
    assert_eq!(r.commands[l1].start, r.commands[l0].end);
    assert_eq!(r.events["produced"], r.commands[l0].end);
    assert_eq!(r.elapsed("start", "produced"), Some(r.commands[l0].end - r.commands[l0].start));
    assert_eq!(r.events["consumed"], r.commands[l1].end);
}

#[test]
fn a_waiting_kernel_takes_cus_as_they_drain() {
    // A long kernel fills every CU and has WGs to spare; a second kernel
    // on another stream gets CUs only once the first has none left to
    // dispatch, and both finish correctly.
    let k = work_kernel();
    let mut g = Gpu::from_preset("edu-small").unwrap();
    let n = 64 * 128u32;
    let (i, o) = (g.alloc(4 * n as u64), g.alloc(4 * n as u64));
    let (i2, o2) = (g.alloc(512), g.alloc(512));
    let input: Vec<u32> = (0..n).collect();
    g.write_u32s(i, &input);
    g.write_u32s(i2, &input[..128]);
    let mut plan = Plan::new();
    let big = plan.launch(0, &k, [64, 1, 1], [128, 1, 1], &[i as u32, o as u32, n, 50]);
    let small = plan.launch(1, &k, [1, 1, 1], [128, 1, 1], &[i2 as u32, o2 as u32, 128, 50]);
    let r = g.run_plan(&plan).unwrap();
    assert_eq!(g.read_u32s(o, 5), (0..5).map(|v| expected(v, 50)).collect::<Vec<_>>());
    assert_eq!(g.read_u32s(o2 + 4 * 127, 1), [expected(127, 50)]);
    // Alone, the small kernel takes this long:
    let mut alone = Plan::new();
    alone.launch(0, &k, [1, 1, 1], [128, 1, 1], &[i2 as u32, o2 as u32, 128, 50]);
    let solo = g.run_plan(&alone).unwrap().cycles;
    // Next to the big kernel it waits for a CU that holds none of the big
    // kernel's WGs: the big kernel has 64 WGs for 4 CUs of 8 WGs each, so
    // that only happens once it has dispatched its last WGs.
    let (s, b) = (&r.commands[small], &r.commands[big]);
    assert_eq!(s.start, 0);
    assert!(s.end - s.start > solo + b.end / 3, "small kernel {}..{} (alone {solo}), big ..{}", s.start, s.end, b.end);
    assert!(r.launch_stats(small).stalls.idle > 0, "it waited for a CU");
}

#[test]
fn plan_errors() {
    let mut g = Gpu::from_preset("edu-tiny").unwrap();
    let mut plan = Plan::new();
    plan.wait(0, "never");
    assert!(g.run_plan(&plan).is_err());
    let mut plan = Plan::new();
    plan.launch(0, &work_kernel(), [1, 1, 1], [8, 1, 1], &[0]);
    assert!(g.run_plan(&plan).unwrap_err().to_string().contains("parameter"));
    // The device is still usable.
    let a = g.alloc(16);
    let mut plan = Plan::new();
    plan.upload(0, a, &[1, 2, 3, 4]);
    g.run_plan(&plan).unwrap();
    assert_eq!(g.read_u32s(a, 1), [u32::from_le_bytes([1, 2, 3, 4])]);
}

/// A plan whose launch the device can never run (a `grid.sync` kernel:
/// streams have no cooperative launch; a WG that does not fit on a CU) is
/// refused before anything runs: the upload queued ahead of it never
/// happens. (Such a launch used to fail only when it started.)
#[test]
fn plans_with_launches_that_can_never_run_are_refused_up_front() {
    for (src, want) in [
        (".kernel gs\nld.arg r0, [0]\ngrid.sync\nst.global.u32 [r0], r0\n", "grid.sync"),
        (".kernel big\n.local 1000000\nld.arg r0, [0]\nst.global.u32 [r0], r0\n", "does not fit on a CU"),
    ] {
        let mut g = Gpu::from_preset("edu-small").unwrap();
        let k = Gpu::assemble(src).unwrap();
        let a = g.alloc(64);
        let mut plan = Plan::new();
        plan.upload(0, a, &[7u8; 64]);
        plan.launch(0, &k, [1, 1, 1], [32, 1, 1], &[a as u32]);
        let e = g.run_plan(&plan).unwrap_err().to_string();
        assert!(e.contains(want), "{e}");
        assert_eq!(g.read_u32s(a, 16), vec![0; 16], "nothing ran: {e}");
    }
}

/// An older kernel holds three of the four CUs for a long time; a younger
/// one with 16 WGs gets the fourth. Its share is computed over the CUs it
/// may use, so it fills that CU up to the occupancy limit and runs as fast
/// as alone on a one-CU GPU. (Shares counted the CUs the older kernel held,
/// so the free CU took at most 16 / 4 WGs at a time: 1.2x as long.)
#[test]
fn a_younger_kernel_fills_the_cus_older_kernels_leave_free() {
    let src = ".kernel work
        ld.arg r0, [0]
        ld.arg r1, [1]
        mov r2, %wgid.x
        mov r3, %wgsize.x
        mov r4, %lid.x
        mad.u32 r5, r2, r3, r4
        mov r6, 0
        mov r7, r5
    L:
        cmp.ge.u32 p0, r6, r1
        @p0 bra D
        mad.u32 r7, r7, 3, 1
        add r6, r6, 1
        bra L
    D:
        shl r8, r5, 2
        add r8, r8, r0
        st.global.u32 [r8], r7";
    let k = Gpu::assemble(src).unwrap();
    let mut g = Gpu::from_preset("edu-small").unwrap();
    assert_eq!(g.cfg.num_sms, 4);
    let (a, b) = (g.alloc(4 * 4096), g.alloc(4 * 4096));
    let mut plan = Plan::new();
    plan.launch(0, &k, [3, 1, 1], [64, 1, 1], &[a as u32, 3000]);
    plan.launch(1, &k, [16, 1, 1], [64, 1, 1], &[b as u32, 200]);
    let r = g.run_plan(&plan).unwrap();
    let (old, young) = (&r.kernels[0], &r.kernels[1]);
    assert!(young.cycles < old.cycles, "the younger kernel ends first");
    assert_eq!(young.sm_warp_insts.iter().filter(|&&n| n > 0).count(), 1, "{:?}", young.sm_warp_insts);
    let mut c = config::preset("edu-small").unwrap();
    c.num_sms = 1;
    let mut one = Gpu::new(c).unwrap();
    let b1 = one.alloc(4 * 4096);
    let alone = one.launch(&k, [16, 1, 1], [64, 1, 1], &[b1 as u32, 200]).unwrap();
    assert!(young.blocks_per_sm >= 8);
    assert!(
        (young.cycles as f64) < 1.02 * alone.cycles as f64,
        "younger kernel {} cycles, alone on one CU {}",
        young.cycles,
        alone.cycles
    );
}

/// A maximum is not a counter: the second of two identical kernels in a
/// plan reports the MSHR peaks it reached, not its peak minus the first
/// kernel's.
#[test]
fn later_kernels_report_their_mshr_peaks() {
    let k = Gpu::assemble(include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/gpu/vector_add.simt")))
        .unwrap();
    let mut g = Gpu::from_preset("edu-small").unwrap();
    let n = 1u32 << 15;
    let bufs: Vec<u64> = (0..4).map(|_| g.alloc(4 * n as u64)).collect();
    let mut plan = Plan::new();
    let l0 = plan.launch(0, &k, [n / 256, 1, 1], [256, 1, 1], &[bufs[0] as u32, bufs[1] as u32, bufs[2] as u32, n]);
    let l1 = plan.launch(0, &k, [n / 256, 1, 1], [256, 1, 1], &[bufs[2] as u32, bufs[1] as u32, bufs[3] as u32, n]);
    let r = g.run_plan(&plan).unwrap();
    let (a, b) = (r.launch_stats(l0), r.launch_stats(l1));
    assert!(b.l1.misses > 1000, "{}", b.l1.misses);
    assert!(a.l1.mshr_peak_live > 0 && b.l1.mshr_peak_live > 0, "{} {}", a.l1.mshr_peak_live, b.l1.mshr_peak_live);
    assert!(b.l2.mshr_peak_live > 0);
    assert!(b.l1.mshr_peak_live <= g.cfg.l1.mshrs as u64);
    // The same work: the same peaks.
    assert_eq!((a.l1.mshr_peak_live, a.l1.mshr_overruns), (b.l1.mshr_peak_live, b.l1.mshr_overruns));
}

/// A plan with copies, events and kernels that overlap on three streams.
fn busy_plan(g: &mut Gpu) -> (Plan, Vec<u64>) {
    let k = work_kernel();
    let n = 512u32;
    let bufs: Vec<u64> = (0..6).map(|_| g.alloc(4 * n as u64)).collect();
    let input: Vec<u32> = (0..n).map(|i| i * 5 + 1).collect();
    let mut plan = Plan::new();
    plan.upload(0, bufs[0], &bytes(&input));
    plan.upload(1, bufs[2], &bytes(&input));
    plan.launch(0, &k, [4, 1, 1], [128, 1, 1], &[bufs[0] as u32, bufs[1] as u32, n, 60]);
    plan.record(0, "a");
    plan.launch(1, &k, [3, 1, 1], [128, 1, 1], &[bufs[2] as u32, bufs[3] as u32, n, 90]);
    plan.wait(2, "a");
    plan.launch(2, &k, [4, 1, 1], [128, 1, 1], &[bufs[1] as u32, bufs[4] as u32, n, 30]);
    plan.upload(2, bufs[5], &vec![9u8; 4 * n as usize]);
    plan.download(1, bufs[3], 4 * n as u64);
    plan.download(2, bufs[4], 4 * n as u64);
    (plan, bufs)
}

#[test]
fn a_plan_run_in_steps_matches_a_plan_run_whole() {
    let run = |steps: Option<crate::pace::Pacer>| {
        let mut g = Gpu::from_preset("edu-small").unwrap();
        let (plan, bufs) = busy_plan(&mut g);
        let r = match steps {
            None => g.run_plan(&plan).unwrap(),
            Some(mut p) => g.run_plan_paced(&plan, &mut p, &mut || false).unwrap().expect("not stopped"),
        };
        let mem: Vec<Vec<u32>> = bufs.iter().map(|&b| g.read_u32s(b, 512)).collect();
        (r.to_json(), mem, g.last_stats.as_ref().map(|s| s.to_json()))
    };
    let whole = run(None);
    for p in [
        crate::pace::Pacer::fixed(1),
        crate::pace::Pacer::fixed(97),
        crate::pace::Pacer::fixed(256),
        crate::pace::Pacer::gpu(),
    ] {
        assert_eq!(run(Some(p.clone())), whole, "steps {p:?}");
    }
}

#[test]
fn a_plan_run_in_steps_stops_when_asked() {
    let mut g = Gpu::from_preset("edu-small").unwrap();
    let (plan, _) = busy_plan(&mut g);
    let mut calls = 0;
    let r = g.run_plan_paced(&plan, &mut crate::pace::Pacer::fixed(256), &mut || {
        calls += 1;
        calls == 3
    });
    assert!(r.unwrap().is_none());
    assert_eq!(calls, 3);
    assert!(g.last_stats.is_none(), "no launch of the stopped plan counts as finished");
    // The device is usable, and a whole run gives its usual results.
    let mut fresh = Gpu::from_preset("edu-small").unwrap();
    let (plan2, _) = busy_plan(&mut fresh);
    let want = fresh.run_plan(&plan2).unwrap();
    let got = g.run_plan(&plan).unwrap();
    assert_eq!(got.cycles, want.cycles);
    assert_eq!(got.downloads, want.downloads);
    // A plan that can never finish still fails in steps.
    let mut blocked = Plan::new();
    blocked.wait(0, "never");
    assert!(g.run_plan_paced(&blocked, &mut crate::pace::Pacer::fixed(64), &mut || false).is_err());
}

/// The compute units of a plan in steps: a snapshot of every launch
/// running (its own L1 counters), the final state of each launch kept, the
/// commands' states; none of it changes the results.
#[test]
fn a_plan_in_steps_shows_the_compute_units_of_its_launches() {
    use super::stream::{CommandState, PlanScratch};
    let whole = {
        let mut g = Gpu::from_preset("edu-small").unwrap();
        let (plan, _) = busy_plan(&mut g);
        g.run_plan(&plan).unwrap().to_json()
    };
    let mut g = Gpu::from_preset("edu-small").unwrap();
    let (plan, _) = busy_plan(&mut g);
    let mut scratch = PlanScratch::new(&plan);
    let mut run = g.begin_plan(&plan, &mut scratch).unwrap();
    run.keep_final_cores(None);
    let launches: Vec<usize> = run.timings().iter().enumerate().filter(|t| t.1.kind == "launch").map(|t| t.0).collect();
    assert_eq!(launches, [2, 4, 6]);
    let (mut seen_live, mut seen_between, mut finals) = (vec![], 0, vec![]);
    loop {
        let states = run.command_states();
        assert_eq!(states.len(), run.commands());
        let cores = run.cores_snapshots(None);
        let running: Vec<usize> = launches.iter().copied().filter(|&i| states[i] == CommandState::Running).collect();
        assert_eq!(cores.iter().map(|c| c.0).collect::<Vec<_>>(), running, "a snapshot per running launch");
        for (i, s) in &cores {
            assert_eq!(s.kernel, "work");
            assert!(!s.done && s.cus.iter().all(|c| c.detailed));
            assert!(s.cycle <= run.cycle() - run.timings()[*i].start);
            seen_live.push(*i);
        }
        if cores.is_empty() && states.contains(&CommandState::Running) {
            seen_between += 1;
        }
        finals.extend(run.take_final_cores());
        if !run.step(150).unwrap() {
            finals.extend(run.take_final_cores());
            break;
        }
    }
    assert!(run.command_states().iter().all(|s| *s == CommandState::Done));
    for l in &launches {
        assert!(seen_live.contains(l), "launch {l} seen live");
    }
    assert!(seen_between > 0, "copies with no launch running");
    let r = run.finish().unwrap();
    assert_eq!(r.to_json(), whole, "snapshots do not change the plan");
    let mut ids: Vec<usize> = finals.iter().map(|f| f.0).collect();
    ids.sort_unstable();
    assert_eq!(ids, launches, "one final state per launch");
    for (i, s) in &finals {
        let st = r.launch_stats(*i);
        assert!(s.done && s.wgs_done == s.wgs_total as u64 && s.wgs_total == st.grid[0]);
        assert_eq!(s.cycle, st.cycles);
        let l1: u64 = s.cus.iter().map(|c| c.l1.accesses).sum();
        assert_eq!(l1, st.l1.accesses, "launch {i}: the L1 counters are its own");
    }
    // Off by default: nothing is kept.
    let mut g = Gpu::from_preset("edu-small").unwrap();
    let (plan, _) = busy_plan(&mut g);
    let mut scratch = PlanScratch::new(&plan);
    let mut run = g.begin_plan(&plan, &mut scratch).unwrap();
    while run.step(1000).unwrap() {}
    assert!(run.take_final_cores().is_empty());
}

/// Stepping a plan in steps longer than its launches, with
/// `stop_at_first_issue`, ends a step where each launch first issues: every
/// launch is seen running with resident WGs, and the results are those of
/// a whole run.
#[test]
fn a_plan_stepped_past_its_launches_stops_where_each_first_issues() {
    use super::stream::PlanScratch;
    let whole = {
        let mut g = Gpu::from_preset("edu-small").unwrap();
        let (plan, _) = busy_plan(&mut g);
        g.run_plan(&plan).unwrap().to_json()
    };
    let mut g = Gpu::from_preset("edu-small").unwrap();
    let (plan, _) = busy_plan(&mut g);
    let cfg = g.cfg.clone();
    let mut scratch = PlanScratch::new(&plan);
    let mut run = g.begin_plan(&plan, &mut scratch).unwrap();
    run.stop_at_first_issue(true);
    let mut resident = std::collections::BTreeSet::new();
    loop {
        for (i, s) in run.cores_snapshots(None) {
            if s.cus.iter().any(|c| c.resident_wgs > 0) {
                resident.insert(i);
            }
            let start = run.timings()[i].start;
            assert!(
                run.cycle() - start <= (cfg.kernel_launch_latency + cfg.block_launch_latency + 1) as u64
                    || resident.contains(&i)
            );
        }
        // Steps far longer than any launch.
        if !run.step(1_000_000).unwrap() {
            break;
        }
    }
    assert_eq!(resident.into_iter().collect::<Vec<_>>(), [2, 4, 6], "every launch seen with resident WGs");
    assert_eq!(run.finish().unwrap().to_json(), whole);
}

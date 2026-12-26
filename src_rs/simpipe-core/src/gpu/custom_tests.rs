//! Tests of the GPU custom units (`xop`, `custom_units`): the built-ins
//! against `tmac` and a scalar reference, name and configuration errors,
//! the missing-provider rule, per-CU instances on several host threads, a
//! provider that must run on one thread, timing, statistics, snapshots and
//! the configuration loaders.

use super::f16::{self, Half};
use super::isa::Rnd;
use super::*;
use crate::ext::{GpuCustomUnit, GpuUnitImpl, SgCall, SgReply, UnitProvider, Units};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

fn rng(seed: &mut u64) -> u32 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    (*seed >> 16) as u32
}

fn unit(name: &str, imp: &str, params: serde_json::Value) -> GpuCustomUnit {
    GpuCustomUnit {
        name: name.into(),
        impl_: imp.into(),
        params: params.as_object().cloned().unwrap_or_default(),
        ..Default::default()
    }
}

/// A kernel that loads the A, B and C fragments from packed tiles in memory
/// (lane L's register j holding word L*R + j), runs `op D, A, B, C` (the
/// mnemonic `op`, e.g. `tmac.m8n8k8.f32.f16` or `xop.mma`) and stores D the
/// same way. Parameters: A, B, C, D word buffers.
fn tile_kernel(op: &str, tile: isa::Tile, input: &str, ws: usize) -> String {
    use matrix::Frag;
    let ity = isa::Ty::parse(input).unwrap();
    let r = |f| matrix::regs_per_lane(tile, f, ity, ws);
    let (ra, rb, rc) = (r(Frag::A), r(Frag::B), r(Frag::Acc));
    let (ba, bb, bc) = (10, 10 + ra, 10 + ra + rb);
    let mut s = String::from(
        ".kernel t\nld.param r0, [0]\nld.param r1, [1]\nld.param r2, [2]\nld.param r3, [3]\nmov r4, %laneid\n",
    );
    for (base, n, p) in [(ba, ra, 0), (bb, rb, 1), (bc, rc, 2)] {
        let words = matrix::words(tile, [Frag::A, Frag::B, Frag::Acc][p], ity);
        s.push_str(&format!("mul.lo.u32 r5, r4, {}\nadd r5, r5, r{p}\n", 4 * n));
        for j in 0..n {
            s.push_str(&format!("mul.lo.u32 r6, r4, {n}\nadd r6, r6, {j}\nsetp.lt.u32 p0, r6, {words}\n"));
            s.push_str(&format!("@p0 ld.global.b32 r{}, [r5+{}]\n", base + j, 4 * j));
        }
    }
    let v = |b: usize, n: usize| format!("{{r{}..r{}}}", b, b + n - 1);
    s.push_str(&format!("{op} {}, {}, {}, {}\n", v(bc, rc), v(ba, ra), v(bb, rb), v(bc, rc)));
    let words = matrix::words(tile, Frag::Acc, ity);
    s.push_str(&format!("mul.lo.u32 r5, r4, {}\nadd r5, r5, r3\n", 4 * rc));
    for j in 0..rc {
        s.push_str(&format!("mul.lo.u32 r6, r4, {rc}\nadd r6, r6, {j}\nsetp.lt.u32 p0, r6, {words}\n"));
        s.push_str(&format!("@p0 st.global.b32 [r5+{}], r{}\n", 4 * j, bc + j));
    }
    s
}

/// Run one tile kernel on `g`; returns D's words and the statistics.
fn run_tile(g: &mut Gpu, src: &str, a: &[u32], b: &[u32], c: &[u32], ws: usize) -> (Vec<u32>, LaunchStats) {
    let k = Gpu::assemble(src).unwrap();
    let bufs: Vec<u64> = [a, b, c, c].iter().map(|v| g.alloc(4 * v.len() as u64)).collect();
    g.write_u32s(bufs[0], a);
    g.write_u32s(bufs[1], b);
    g.write_u32s(bufs[2], c);
    let p: Vec<u32> = bufs.iter().map(|&x| x as u32).collect();
    let st = g.launch(&k, [1, 1, 1], [ws as u32, 1, 1], &p).unwrap();
    (g.read_u32s(bufs[3], c.len()), st)
}

/// `builtin:tile_mma` gives exactly `tmac`'s results, and with the matrix
/// unit's count, rate and latency also its cycles.
#[test]
fn tile_mma_is_bit_exact_with_tmac() {
    let mut seed = 0x1234_5678u64;
    for (tile, acc, input) in [
        (isa::Tile::M8n8k8, "f32", "f16"),
        (isa::Tile::M16n16k16, "f32", "bf16"),
        (isa::Tile::M16n16k16, "s32", "s8"),
        (isa::Tile::M8n8k8, "s32", "u8"),
    ] {
        for ws in [8usize, 32] {
            let (m, n, kk) = tile.dims();
            let ity = isa::Ty::parse(input).unwrap();
            let pw = matrix::per_word(ity);
            let el = |seed: &mut u64| -> u32 {
                let r = rng(seed);
                match input {
                    "f16" => {
                        f16::from_f32_bits(((r % 400) as f32 / 16.0 - 12.0).to_bits(), Half::F16, Rnd::Nearest) as u32
                    }
                    "bf16" => {
                        f16::from_f32_bits(((r % 400) as f32 / 9.0 - 20.0).to_bits(), Half::Bf16, Rnd::Nearest) as u32
                    }
                    _ => r & 0xff,
                }
            };
            let pack = |v: Vec<u32>| -> Vec<u32> {
                v.chunks(pw).map(|ch| ch.iter().enumerate().fold(0, |w, (s, &x)| w | (x << (32 / pw * s)))).collect()
            };
            let a = pack((0..m * kk).map(|_| el(&mut seed)).collect());
            let b = pack((0..kk * n).map(|_| el(&mut seed)).collect());
            let c: Vec<u32> = (0..m * n)
                .map(|_| if acc == "f32" { ((rng(&mut seed) % 64) as f32 * 0.25).to_bits() } else { rng(&mut seed) })
                .collect();
            let mut cfg = preset("edu-small").unwrap();
            cfg.warp_size = ws as u32;
            let rate = if pw == 4 { cfg.matrix.int8_macs_per_cycle } else { cfg.matrix.macs_per_cycle } as u64;
            let busy = matrix::macs(tile).div_ceil(rate);
            cfg.custom_units = vec![GpuCustomUnit {
                units: cfg.matrix.units,
                latency: cfg.matrix.latency,
                ..unit(
                    "mma",
                    "builtin:tile_mma",
                    serde_json::json!({"m": m, "n": n, "k": kk, "input": input, "macs_per_cycle": rate}),
                )
            }];
            let mut g = Gpu::new(cfg).unwrap();
            let tmac = format!("tmac.{}.{acc}.{input}", tile.name());
            let (d0, s0) = run_tile(&mut g, &tile_kernel(&tmac, tile, input, ws), &a, &b, &c, ws);
            let (d1, s1) = run_tile(&mut g, &tile_kernel("xop.mma", tile, input, ws), &a, &b, &c, ws);
            assert_eq!(d0, d1, "{} {acc}.{input} ws {ws}", tile.name());
            assert_eq!(s0.cycles, s1.cycles, "{} {acc}.{input} ws {ws}", tile.name());
            assert_eq!((s1.unit_mix.custom, s1.unit_mix.matrix, s0.unit_mix.matrix), (1, 0, 1));
            assert_eq!(s1.custom_units.len(), 1);
            assert_eq!((s1.custom_units[0].insts, s1.custom_units[0].busy_cycles), (1, busy));
            assert!(s1.energy.components.iter().any(|c| c.name == "cu.custom.mma" && c.dynamic_j > 0.0));
        }
    }
}

/// A chain of dependent tile operations costs the same with `tmac` and
/// with `builtin:tile_mma` at the matrix unit's rate and latency: each one
/// waits `busy + latency` cycles for the previous result. (tile_mma used to
/// make D ready `max(latency, busy)` cycles after issue: 8 cycles per link
/// where `tmac` takes 16 on edu-tiny.)
#[test]
fn dependent_tile_mma_chain_costs_what_tmac_costs() {
    use matrix::Frag;
    for (p, tile) in [("edu-tiny", isa::Tile::M8n8k8), ("edu-small", isa::Tile::M16n16k16)] {
        let mut cfg = preset(p).unwrap();
        let ws = cfg.warp_size as usize;
        let r = |f| matrix::regs_per_lane(tile, f, isa::Ty::F16, ws);
        let (ra, rb, rc) = (r(Frag::A), r(Frag::B), r(Frag::Acc));
        let v = |b: usize, n: usize| format!("{{r{}..r{}}}", b, b + n - 1);
        let (a, b, d) = (v(8, ra), v(8 + ra, rb), v(8 + ra + rb, rc));
        let (m, n, k) = tile.dims();
        let busy = matrix::macs(tile).div_ceil(cfg.matrix.macs_per_cycle as u64);
        cfg.custom_units = vec![GpuCustomUnit {
            units: cfg.matrix.units,
            latency: cfg.matrix.latency,
            ..unit(
                "mma",
                "builtin:tile_mma",
                serde_json::json!({"m": m, "n": n, "k": k, "input": "f16", "macs_per_cycle": cfg.matrix.macs_per_cycle}),
            )
        }];
        let mut g = Gpu::new(cfg.clone()).unwrap();
        let mut cycles = |op: &str, links: usize| {
            let mut s = String::from(".kernel c\n");
            for _ in 0..links {
                s.push_str(&format!("{op} {d}, {a}, {b}, {d}\n"));
            }
            g.launch(&Gpu::assemble(&s).unwrap(), [1, 1, 1], [ws as u32, 1, 1], &[]).unwrap().cycles
        };
        let tmac = format!("tmac.{}.f32.f16", tile.name());
        let t = cycles(&tmac, 9) - cycles(&tmac, 1);
        let x = cycles("xop.mma", 9) - cycles("xop.mma", 1);
        assert_eq!(t, 8 * (busy + cfg.matrix.latency as u64), "{p}: tmac");
        assert_eq!(x, t, "{p}: tile_mma");
    }
}

/// `builtin:sg_dot` against a scalar reference, with a partial SG (the
/// inactive lanes keep their registers).
#[test]
fn sg_dot_matches_a_scalar_reference() {
    let mut cfg = preset("edu-small").unwrap();
    cfg.custom_units = vec![unit("dot", "builtin:sg_dot", serde_json::json!({}))];
    let mut g = Gpu::new(cfg).unwrap();
    let k = Gpu::assemble(
        ".kernel d
        ld.param r0, [0]
        mov r1, %laneid
        cvt.f32.u32 r2, r1          // a = lane
        add.f32 r3, r2, 0.5         // b = lane + 0.5
        mov r5, 7
        setp.lt.u32 p0, r1, 20
        @p0 xop.dot r5, r2, r3      // lanes 0..19
        shl r6, r1, 2
        add r6, r6, r0
        st.global.b32 [r6], r5",
    )
    .unwrap();
    let out = g.alloc(4 * 32);
    g.launch(&k, [1, 1, 1], [32, 1, 1], &[out as u32]).unwrap();
    let mut want = 0.0f32;
    for l in 0..20 {
        want = (l as f32).mul_add(l as f32 + 0.5, want);
    }
    let got = g.read_u32s(out, 32);
    for (l, &v) in got.iter().enumerate() {
        if l < 20 {
            assert_eq!(f32::from_bits(v), want, "lane {l}");
        } else {
            assert_eq!(v, 7, "inactive lane {l} keeps its register");
        }
    }
}

#[test]
fn xop_launch_errors() {
    let mut cfg = preset("edu-small").unwrap();
    cfg.custom_units = vec![unit("mma", "builtin:tile_mma", serde_json::json!({"m": 8, "n": 8, "k": 8}))];
    let mut g = Gpu::new(cfg.clone()).unwrap();
    let k = Gpu::assemble(".kernel x\nmov r0, 1\nxop.pymma r1, r0").unwrap();
    let e = g.launch(&k, [1, 1, 1], [32, 1, 1], &[]).unwrap_err().to_string();
    assert!(e.contains("kernel `x` line 3: xop.pymma: no custom unit named `pymma` (configured: mma)"), "{e}");
    let e = Gpu::new(preset("edu-small").unwrap()).unwrap().launch(&k, [1, 1, 1], [32, 1, 1], &[]).unwrap_err();
    assert!(e.to_string().contains("(configured: none)"), "{e}");
    // Wrong fragment sizes and a partial SG are the unit's errors, with the place.
    let k = Gpu::assemble(".kernel x\nxop.mma {r0, r1}, r2, r3, r4").unwrap();
    let e = g.launch(&k, [1, 1, 1], [32, 1, 1], &[]).unwrap_err().to_string();
    assert!(e.contains("the C operand of tile_mma 8x8x8.f16 takes 2 register(s)"), "{e}");
    assert!(e.contains("custom unit `mma`") || e.contains("mma"), "{e}");
    let k = Gpu::assemble(".kernel x\nxop.mma {r0, r1}, r2, r3, {r0, r1}").unwrap();
    let e = g.launch(&k, [1, 1, 1], [24, 1, 1], &[]).unwrap_err().to_string();
    assert!(e.contains("needs a full, converged SG, but only 24 of 32 lanes"), "{e}");
    assert!(e.contains("[WG (0,0,0) SG 0, CU 0]"), "{e}");
    // mimd is refused at launch.
    let mut m = cfg.clone();
    m.exec_model = ExecModel::Mimd;
    let k = Gpu::assemble(".kernel x\nxop.mma {r0, r1}, r2, r3, {r0, r1}").unwrap();
    let e = Gpu::new(m).unwrap().launch(&k, [1, 1, 1], [32, 1, 1], &[]).unwrap_err().to_string();
    assert!(e.contains("not available under exec_model = mimd"), "{e}");
}

/// A `python:` unit without a provider: the device and kernels that do not
/// use it work; the first launch that uses it fails with the opt-in message.
#[test]
fn python_unit_without_provider_fails_at_launch() {
    let mut cfg = preset("edu-small").unwrap();
    cfg.custom_units = vec![unit("pymma", "python:mymod:Mma", serde_json::json!({}))];
    cfg.validate().unwrap();
    let mut g = Gpu::new(cfg).unwrap();
    let plain = Gpu::assemble(".kernel p\nmov r0, 1").unwrap();
    g.launch(&plain, [1, 1, 1], [32, 1, 1], &[]).unwrap();
    let k = Gpu::assemble(".kernel x\nxop.pymma r1, r0").unwrap();
    let e = g.launch(&k, [1, 1, 1], [32, 1, 1], &[]).unwrap_err().to_string();
    assert!(e.contains("custom unit `pymma` (python:mymod:Mma) needs Python components"), "{e}");
    assert!(e.contains("python_components=True") && e.contains("simpipe python enable"), "{e}");
}

/// A test unit: `D = A + B` per word (u32), recording the threads that
/// call it and how often.
struct AddUnit {
    calls: Arc<AtomicU64>,
    threads: Arc<Mutex<Vec<std::thread::ThreadId>>>,
}

impl GpuUnitImpl for AddUnit {
    fn execute(&mut self, c: &SgCall, srcs: [&[u32]; 3], dst: &mut [u32]) -> Result<SgReply, String> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let id = std::thread::current().id();
        let mut t = self.threads.lock().unwrap();
        if !t.contains(&id) {
            t.push(id);
        }
        for l in 0..c.sg_size as usize {
            if c.active >> l & 1 == 1 {
                for r in 0..c.dst_regs as usize {
                    let i = l * c.dst_regs as usize + r;
                    dst[i] = srcs[0][i].wrapping_add(srcs[1][i]);
                }
            }
        }
        Ok(SgReply { latency: Some(3), busy: Some(2) })
    }

    fn report(&self) -> Option<serde_json::Value> {
        Some(serde_json::json!({"calls": self.calls.load(Ordering::Relaxed)}))
    }
}

/// Provides `AddUnit`s for `python:` units, one shared counter per device.
#[derive(Default)]
struct TestProvider {
    calls: Arc<AtomicU64>,
    threads: Arc<Mutex<Vec<std::thread::ThreadId>>>,
    made: AtomicU64,
}

impl UnitProvider for TestProvider {
    fn cpu_unit(&self, u: &crate::ext::CustomUnit, _core: u32) -> SimResult<Box<dyn crate::ext::CustomUnitImpl>> {
        Err(SimError::Config(format!("test provider has no CPU unit {}", u.name)))
    }
    fn gpu_unit(&self, _u: &GpuCustomUnit, _cu: u32) -> SimResult<Box<dyn GpuUnitImpl>> {
        self.made.fetch_add(1, Ordering::Relaxed);
        Ok(Box::new(AddUnit { calls: Arc::clone(&self.calls), threads: Arc::clone(&self.threads) }))
    }
}

const ADD_KERNEL: &str = ".kernel a
    ld.param r0, [0]
    mov r1, %tid.x
    mov r2, %ctaid.x
    mad.lo.u32 r3, r2, %ntid.x, r1
    add r4, r3, 1000
    xop.add r5, r3, r4
    xop.add r6, r5, r5
    shl r7, r3, 2
    add r7, r7, r0
    st.global.u32 [r7], r6";

/// A provider's units run on the calling thread only (host threads forced
/// to 1), once per SG instruction, with per-CU instances made with the
/// device; the summary goes into the statistics.
#[test]
fn python_units_force_one_host_thread() {
    let mut cfg = preset("research-medium").unwrap();
    cfg.host_threads = 4;
    cfg.custom_units = vec![GpuCustomUnit { units: 2, ..unit("add", "python:t:Add", serde_json::json!({})) }];
    let p = Arc::new(TestProvider::default());
    let mut g = Gpu::with_units(cfg.clone(), Units(Some(p.clone()))).unwrap();
    assert_eq!(p.made.load(Ordering::Relaxed), cfg.num_sms as u64);
    let k = Gpu::assemble(ADD_KERNEL).unwrap();
    let (blocks, tpb) = (4 * cfg.num_sms, 128u32);
    let out = g.alloc(4 * (blocks * tpb) as u64);
    let params = [out as u32];
    let mut run = g.begin_launch(&k, [blocks, 1, 1], [tpb, 1, 1], &params).unwrap();
    while run.step(1000).unwrap() {}
    let st = run.finish().unwrap();
    let sgs = (blocks * tpb / cfg.warp_size) as u64;
    assert_eq!(p.calls.load(Ordering::Relaxed), 2 * sgs);
    assert_eq!(p.threads.lock().unwrap().len(), 1, "every call on one thread");
    assert_eq!(st.custom_units[0].insts, 2 * sgs);
    assert_eq!(st.custom_units[0].busy_cycles, 2 * 2 * sgs);
    assert_eq!(st.python_components["add"]["calls"], serde_json::json!(2 * sgs));
    let v = g.read_u32s(out, (blocks * tpb) as usize);
    for (i, &x) in v.iter().enumerate() {
        assert_eq!(x, 2 * (2 * i as u32 + 1000), "thread {i}");
    }
    // Instances are kept across launches.
    g.launch(&k, [blocks, 1, 1], [tpb, 1, 1], &[out as u32]).unwrap();
    assert_eq!(p.made.load(Ordering::Relaxed), cfg.num_sms as u64);
}

/// Built-in units are per CU, so results do not depend on host threads.
#[test]
fn builtin_units_are_identical_on_one_and_four_host_threads() {
    let k = Gpu::assemble(
        ".kernel s
        ld.param r0, [0]
        mov r1, %tid.x
        mov r2, %ctaid.x
        mad.lo.u32 r3, r2, %ntid.x, r1
        cvt.f32.u32 r4, r3
        xop.dot r5, r4, r4
        xop.dot r6, r5, r4
        shl r7, r3, 2
        add r7, r7, r0
        st.global.b32 [r7], r6",
    )
    .unwrap();
    let run = |threads: u32| {
        let mut cfg = preset("research-medium").unwrap();
        cfg.host_threads = threads;
        cfg.custom_units = vec![GpuCustomUnit { units: 2, ..unit("dot", "builtin:sg_dot", serde_json::json!({})) }];
        let mut g = Gpu::new(cfg.clone()).unwrap();
        let n = 8 * cfg.num_sms * 64;
        let out = g.alloc(4 * n as u64);
        let params = [out as u32];
        let mut r = g.begin_launch(&k, [8 * cfg.num_sms, 1, 1], [64, 1, 1], &params).unwrap();
        while r.step(5000).unwrap() {}
        let st = r.finish().unwrap();
        (st, g.read_u32s(out, n as usize))
    };
    let (a, da) = run(1);
    let (b, db) = run(4);
    assert_eq!(da, db);
    assert_eq!(serde_json::to_string(&a).unwrap(), serde_json::to_string(&b).unwrap());
    assert!(a.custom_units[0].insts > 0);
}

/// Static timing: an SG's dependent `xop`s take `max(latency, busy)` each;
/// independent ones issue every `busy` cycles on its partition's unit.
#[test]
fn xop_timing_from_first_principles() {
    let cycles = |src: &str, lat: u32, interval: u32| {
        let mut cfg = preset("edu-small").unwrap();
        // One unit per scheduler partition: an SG's instructions share one.
        let units = cfg.schedulers_per_sm;
        cfg.custom_units = vec![GpuCustomUnit {
            latency: lat,
            interval,
            units,
            ..unit("dot", "builtin:sg_dot", serde_json::json!({}))
        }];
        Gpu::new(cfg).unwrap().launch(&Gpu::assemble(src).unwrap(), [1, 1, 1], [32, 1, 1], &[]).unwrap().cycles
    };
    let chain = |n: usize| {
        let mut s = String::from(".kernel c\nmov r0, 1\n");
        for _ in 0..n {
            s.push_str("xop.dot r0, r0, r0\n");
        }
        s
    };
    let indep = |n: usize| {
        let mut s = String::from(".kernel c\nmov r0, 1\n");
        for i in 0..n {
            s.push_str(&format!("xop.dot r{}, r0, r0\n", i + 1));
        }
        s
    };
    for (lat, iv) in [(10u32, 1u32), (5, 8)] {
        let step = lat.max(iv) as u64;
        assert_eq!(cycles(&chain(9), lat, iv) - cycles(&chain(1), lat, iv), 8 * step, "chain lat {lat} interval {iv}");
        assert_eq!(cycles(&indep(9), lat, iv) - cycles(&indep(1), lat, iv), 8 * iv.max(1) as u64, "indep {lat} {iv}");
    }
}

/// Snapshots list the custom pipes by name.
#[test]
fn snapshots_list_custom_pipes() {
    let mut cfg = preset("edu-small").unwrap();
    cfg.custom_units = vec![GpuCustomUnit { units: 3, ..unit("dot", "builtin:sg_dot", serde_json::json!({})) }];
    let mut g = Gpu::new(cfg).unwrap();
    let k = Gpu::assemble(".kernel s\nmov r0, 1\nxop.dot r1, r0, r0\nxop.dot r2, r1, r1").unwrap();
    let mut run = g.begin_launch(&k, [1, 1, 1], [32, 1, 1], &[]).unwrap();
    while run.step(1).unwrap() {}
    let snap = run.cores_snapshot();
    let p = snap.cus[0].pipes.iter().find(|p| p.name == "dot").expect("custom pipe");
    assert_eq!(p.units, 3);
    assert!(p.busy_cycles >= 2);
    let st = run.finish().unwrap();
    assert_eq!(st.sm_activity[0].custom_busy.len(), 1);
}

#[test]
fn config_validation_and_loaders() {
    let ok = |units: Vec<GpuCustomUnit>| GpuConfig { custom_units: units, ..preset("edu-small").unwrap() }.validate();
    ok(vec![unit("mma", "builtin:tile_mma", serde_json::json!({}))]).unwrap();
    for (units, want) in [
        (vec![unit("Bad", "builtin:sg_dot", serde_json::json!({}))], "the name must be"),
        (
            vec![
                unit("a", "builtin:sg_dot", serde_json::json!({})),
                unit("a", "builtin:sg_dot", serde_json::json!({})),
            ],
            "two custom units are named `a`",
        ),
        (
            vec![unit("a", "builtin:nope", serde_json::json!({}))],
            "unknown built-in `nope` (available: tile_mma, sg_dot)",
        ),
        (vec![unit("a", "python:mod", serde_json::json!({}))], "must be python:<module>:<class>"),
        (vec![unit("a", "rust:x", serde_json::json!({}))], "must be `builtin:<kind>` or `python:<module>:<class>`"),
        (
            vec![GpuCustomUnit { units: 0, ..unit("a", "builtin:sg_dot", serde_json::json!({})) }],
            "units must be in 1..=4096",
        ),
        (vec![GpuCustomUnit { latency: 0, ..unit("a", "builtin:sg_dot", serde_json::json!({})) }], "latency must be"),
    ] {
        let e = ok(units).unwrap_err().to_string();
        assert!(e.contains(want), "{e}");
    }
    // Built-in params are checked when the device is built.
    let bad = GpuConfig {
        custom_units: vec![unit("m", "builtin:tile_mma", serde_json::json!({"m": 4, "n": 4, "k": 4}))],
        ..preset("edu-small").unwrap()
    };
    assert!(Gpu::new(bad).err().unwrap().to_string().contains("tile 4x4x4 is not supported"));
    let bad = GpuConfig {
        custom_units: vec![unit("m", "builtin:sg_dot", serde_json::json!({"x": 1}))],
        ..preset("edu-small").unwrap()
    };
    assert!(Gpu::new(bad).err().unwrap().to_string().contains("unknown param `x` (params: none)"));

    // Partial trees: [arch] stripped, preset, DRAM preset, units, unknown keys.
    let v = serde_json::json!({
        "arch": {"name": "t", "kind": "gpu"},
        "preset": "edu-tiny",
        "num_sms": 3,
        "custom_units": [{"name": "mma", "impl": "builtin:tile_mma", "params": {"input": "s8"}, "latency": 12}],
    });
    let c = GpuConfig::from_partial_over(v, "edu-small").unwrap();
    assert_eq!(
        (c.name.as_str(), c.num_sms, c.custom_units[0].latency, c.custom_units[0].units),
        ("edu-tiny", 3, 12, 1)
    );
    // Free-form maps (`energy.overrides`) accept any key; typos elsewhere fail.
    let c = GpuConfig::from_partial_over(
        serde_json::json!({"energy": {"overrides": {"cu.alu_pj": 2.0}, "vdd": 0.9}}),
        "edu-small",
    )
    .unwrap();
    assert_eq!(c.energy.vdd, 0.9);
    let e = GpuConfig::from_partial_over(serde_json::json!({"energy": {"vddd": 0.9}}), "edu-small").unwrap_err();
    assert!(e.to_string().contains("unknown GPU config key(s): energy.vddd (did you mean `vdd`?)"), "{e}");
    let e = GpuConfig::from_partial_over(serde_json::json!({"num_cus": 2}), "edu-small").unwrap_err().to_string();
    assert!(e.contains("unknown GPU config key(s): num_cus (did you mean `num_sms`?)"), "{e}");
    let e = GpuConfig::from_partial_over(serde_json::json!({"custom_units": [{"name": "a", "slot": 1}]}), "edu-small")
        .unwrap_err()
        .to_string();
    assert!(e.contains("unknown field `slot`"), "{e}");
    // The library's form (`input = "i8"`, an alias of s8) loads and builds.
    let lib = toml::from_str::<toml::Value>(
        "preset = \"edu-small\"\nname = \"tile-mma-gpu\"\n[arch]\nname = \"tile-mma-gpu\"\nkind = \"gpu\"\n\
         [[custom_units]]\nname = \"mma\"\nimpl = \"builtin:tile_mma\"\nunits = 1\nlatency = 8\ninterval = 1\n\
         params = { m = 16, n = 16, k = 16, input = \"i8\" }\n",
    )
    .unwrap();
    let c = GpuConfig::from_partial_over(serde_json::to_value(lib).unwrap(), "edu-small").unwrap();
    Gpu::new(c).unwrap();
    let d = GpuConfig::from_partial_over(serde_json::json!({"dram": {"preset": "hbm2e", "channels": 4}}), "edu-small")
        .unwrap();
    assert_eq!((d.dram.preset.as_str(), d.dram.channels), ("hbm2e", 4));

    // Files: relative unit paths become absolute.
    let dir = std::env::temp_dir().join(format!("simpipe-gpu-units-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let f = dir.join("g.toml");
    std::fs::write(
        &f,
        "preset = \"edu-small\"\n[arch]\nname = \"x\"\n[[custom_units]]\nname = \"pymma\"\nimpl = \"python:mma:Mma\"\npath = \"comp\"\n",
    )
    .unwrap();
    let c = GpuConfig::from_file_over(f.to_str().unwrap(), "edu-tiny").unwrap();
    assert_eq!(std::path::Path::new(&c.custom_units[0].path), dir.join("comp"));
    std::fs::write(&f, "num_cus = 1\n").unwrap();
    let e = GpuConfig::from_file_over(f.to_str().unwrap(), "edu-tiny").unwrap_err().to_string();
    assert!(e.contains("g.toml: unknown GPU config key(s): num_cus"), "{e}");
    std::fs::remove_dir_all(&dir).ok();
}

/// Streams and heterogeneous devices use the device's instances too.
#[test]
fn streams_run_custom_units() {
    let mut cfg = preset("edu-small").unwrap();
    cfg.custom_units = vec![unit("add", "python:t:Add", serde_json::json!({}))];
    let p = Arc::new(TestProvider::default());
    let mut g = Gpu::with_units(cfg, Units(Some(p.clone()))).unwrap();
    let k = Gpu::assemble(ADD_KERNEL).unwrap();
    let out = g.alloc(4 * 64);
    let mut plan = stream::Plan::new();
    plan.launch(0, &k, [1, 1, 1], [64, 1, 1], &[out as u32]);
    plan.download(0, out, 4 * 64);
    let r = g.run_plan(&plan).unwrap();
    assert_eq!(r.download_u32s(1)[5], 2 * (2 * 5 + 1000));
    assert_eq!(p.calls.load(Ordering::Relaxed), 4);
    // Without a provider the plan's launch fails with the opt-in message.
    let mut cfg = preset("edu-small").unwrap();
    cfg.custom_units = vec![unit("add", "python:t:Add", serde_json::json!({}))];
    let e = Gpu::new(cfg).unwrap().run_plan(&plan).unwrap_err().to_string();
    assert!(e.contains("needs Python components"), "{e}");
}

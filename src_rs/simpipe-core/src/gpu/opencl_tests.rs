//! Tests of the OpenCL C -> SPIR-V -> SIMT front end.
//!
//! Tests that compile OpenCL C need a SPIR-V capable clang (see
//! `opencl::find_compiler`); they are skipped with a message otherwise. The
//! checked-in `vector_add.spv` test always runs.

use super::*;

const EX: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/gpu");

fn have_compiler() -> bool {
    if opencl::compiler_available() {
        true
    } else {
        eprintln!("skipping OpenCL test: no SPIR-V capable clang (pip install ziglang or set SIMPIPE_CLANG)");
        false
    }
}

fn example(name: &str) -> String {
    std::fs::read_to_string(format!("{EX}/opencl/{name}")).unwrap()
}

fn cl(src: &str, name: Option<&str>) -> Kernel {
    match Kernel::from_opencl(src, name) {
        Ok(k) => k,
        Err(e) => panic!("{e}"),
    }
}

fn dev() -> Gpu {
    Gpu::from_preset("edu-small").unwrap()
}

fn rnd(n: usize, seed: u32) -> Vec<u32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        })
        .collect()
}

fn vector_add_check(k: &Kernel) -> LaunchStats {
    let n = 1000usize;
    let mut g = dev();
    let a: Vec<f32> = (0..n).map(|i| i as f32 * 0.5).collect();
    let b: Vec<f32> = (0..n).map(|i| 3.0 - i as f32).collect();
    let (pa, pb, pc) = (g.alloc(4 * n as u64), g.alloc(4 * n as u64), g.alloc(4 * n as u64));
    g.write_f32s(pa, &a);
    g.write_f32s(pb, &b);
    let st = g.launch(k, [4, 1, 1], [256, 1, 1], &[pa as u32, pb as u32, pc as u32, n as u32]).unwrap();
    let c = g.read_f32s(pc, n);
    for i in 0..n {
        assert_eq!(c[i].to_bits(), (a[i] + b[i]).to_bits(), "element {i}");
    }
    st
}

#[test]
fn checked_in_spirv_vector_add_runs_without_a_compiler() {
    let bytes = std::fs::read(format!("{EX}/opencl/vector_add.spv")).unwrap();
    assert_eq!(spirv::entry_points(&bytes).unwrap(), vec!["vector_add".to_string()]);
    let k = Kernel::from_spirv(&bytes, None).unwrap();
    assert_eq!(k.name, "vector_add");
    let st = vector_add_check(&k);
    // Same work as the hand-written kernel, within a small margin.
    let hand = asm::assemble(&std::fs::read_to_string(format!("{EX}/vector_add.simt")).unwrap()).unwrap();
    let st_hand = vector_add_check(&hand);
    let ratio = st.cycles as f64 / st_hand.cycles as f64;
    eprintln!(
        "vector_add: OpenCL {} cycles / {} warp-insts / {} regs; hand-written {} cycles / {} warp-insts / {} regs",
        st.cycles, st.warp_insts, k.regs_used, st_hand.cycles, st_hand.warp_insts, hand.regs_used
    );
    assert!((0.8..1.25).contains(&ratio), "cycle ratio {ratio}");
    assert!(k.regs_used <= hand.regs_used, "regs {} vs {}", k.regs_used, hand.regs_used);
    assert!(spirv::to_simt(&bytes, Some("nope")).unwrap_err().to_string().contains("available: vector_add"));
}

#[test]
fn opencl_vector_add_matches_hand_written() {
    if !have_compiler() {
        return;
    }
    let k = cl(&example("vector_add.cl"), None);
    vector_add_check(&k);
}

#[test]
fn opencl_saxpy() {
    if !have_compiler() {
        return;
    }
    let k = cl(&example("saxpy.cl"), None);
    let n = 777usize;
    let mut g = dev();
    let x: Vec<f32> = (0..n).map(|i| i as f32 * 0.25 - 7.0).collect();
    let y: Vec<f32> = (0..n).map(|i| (i % 13) as f32).collect();
    let (px, py) = (g.alloc(4 * n as u64), g.alloc(4 * n as u64));
    g.write_f32s(px, &x);
    g.write_f32s(py, &y);
    let a = 2.5f32;
    g.launch(&k, [n.div_ceil(128) as u32, 1, 1], [128, 1, 1], &[n as u32, a.to_bits(), px as u32, py as u32]).unwrap();
    let out = g.read_f32s(py, n);
    let fused = k.disasm().contains("fma.f32");
    for i in 0..n {
        let want = if fused { a.mul_add(x[i], y[i]) } else { a * x[i] + y[i] };
        assert_eq!(out[i].to_bits(), want.to_bits(), "element {i}");
    }
}

#[test]
fn opencl_reduce_local_with_barriers() {
    if !have_compiler() {
        return;
    }
    let k = cl(&example("reduce_local.cl"), None);
    assert_eq!(k.shared_bytes, 1024);
    let n = 1000usize;
    let blocks = n.div_ceil(256);
    let mut g = dev();
    let data: Vec<f32> = rnd(n, 7).iter().map(|v| (v % 1000) as f32 / 8.0).collect();
    let (pi, po) = (g.alloc(4 * n as u64), g.alloc(4 * blocks as u64));
    g.write_f32s(pi, &data);
    g.launch(&k, [blocks as u32, 1, 1], [256, 1, 1], &[pi as u32, po as u32, n as u32]).unwrap();
    let out = g.read_f32s(po, blocks);
    for b in 0..blocks {
        let mut t: Vec<f32> = (0..256).map(|l| if b * 256 + l < n { data[b * 256 + l] } else { 0.0 }).collect();
        let mut s = 128;
        while s > 0 {
            for l in 0..s {
                t[l] += t[l + s];
            }
            s >>= 1;
        }
        assert_eq!(out[b].to_bits(), t[0].to_bits(), "block {b}");
    }
}

#[test]
fn opencl_divergence_and_simd_efficiency() {
    if !have_compiler() {
        return;
    }
    let k = cl(&example("divergence.cl"), None);
    let n = 256usize;
    let iters = 20i32;
    let mut g = dev();
    let po = g.alloc(4 * n as u64);
    let st = g.launch(&k, [1, 1, 1], [n as u32, 1, 1], &[po as u32, iters as u32]).unwrap();
    let out = g.read_i32s(po, n);
    for (i, &v) in out.iter().enumerate() {
        let want: i32 = if i & 1 == 1 { (0..iters).map(|k| k * 3).sum() } else { -(0..iters).sum::<i32>() };
        assert_eq!(v, want, "work-item {i}");
    }
    assert!(st.simd_efficiency < 0.95, "divergence should lower SIMD efficiency: {}", st.simd_efficiency);
    assert!(k.disasm().contains("reconverge"), "listing shows reconvergence points");
}

fn matmul(k: &Kernel, n: usize) -> (Vec<f32>, LaunchStats) {
    let mut g = dev();
    let a: Vec<f32> = rnd(n * n, 3).iter().map(|v| (v % 17) as f32 - 8.0).collect();
    let b: Vec<f32> = rnd(n * n, 9).iter().map(|v| (v % 13) as f32 * 0.5).collect();
    let (pa, pb, pc) = (g.alloc(4 * (n * n) as u64), g.alloc(4 * (n * n) as u64), g.alloc(4 * (n * n) as u64));
    g.write_f32s(pa, &a);
    g.write_f32s(pb, &b);
    let t = (n / 16) as u32;
    let st = g.launch(k, [t, t, 1], [16, 16, 1], &[pa as u32, pb as u32, pc as u32, n as u32]).unwrap();
    let c = g.read_f32s(pc, n * n);
    let fused = k.disasm().contains("fma.f32");
    for r in 0..n {
        for col in 0..n {
            let mut acc = 0.0f32;
            for kk in 0..n {
                acc = if fused {
                    a[r * n + kk].mul_add(b[kk * n + col], acc)
                } else {
                    acc + a[r * n + kk] * b[kk * n + col]
                };
            }
            assert_eq!(c[r * n + col].to_bits(), acc.to_bits(), "C[{r}][{col}]");
        }
    }
    (c, st)
}

#[test]
fn opencl_matmul_naive_and_tiled() {
    if !have_compiler() {
        return;
    }
    let src = example("matmul_tiled.cl");
    let tiled = cl(&src, Some("matmul_tiled"));
    let naive = cl(&src, Some("matmul_naive"));
    let (_, st_t) = matmul(&tiled, 64);
    let (_, st_n) = matmul(&naive, 64);
    eprintln!(
        "matmul 64: tiled {} cycles, {} global load transactions; naive {} cycles, {} transactions",
        st_t.cycles, st_t.global_load_transactions, st_n.cycles, st_n.global_load_transactions
    );
    assert!(st_t.global_load_transactions * 4 < st_n.global_load_transactions);
}

#[test]
fn opencl_histogram_atomics() {
    if !have_compiler() {
        return;
    }
    let k = cl(&example("histogram.cl"), None);
    let n = 4096usize;
    let data: Vec<u8> = rnd(n, 11).iter().map(|v| (*v >> 3) as u8).collect();
    let mut g = dev();
    let (pd, pb) = (g.alloc(n as u64), g.alloc(64 * 4));
    g.write(pd, &data);
    g.launch(&k, [(n / 256) as u32, 1, 1], [256, 1, 1], &[pd as u32, pb as u32, n as u32]).unwrap();
    let bins = g.read_u32s(pb, 64);
    let mut want = [0u32; 64];
    for d in &data {
        want[(d & 63) as usize] += 1;
    }
    assert_eq!(bins, want.to_vec());
}

const MISC: &str = r#"
__kernel void loops(__global int *out, __global const int *in, int n) {
    int i = get_global_id(0);
    int acc = 0;
    for (int k = 0; k < n; k++) {
        int v = in[k];
        if (v < 0) continue;
        if (v > 1000) break;
        acc += v ^ i;
    }
    out[i] = acc;
}
__kernel void twod(__global int *out, int w) {
    int x = get_local_id(0) + get_group_id(0) * get_local_size(0);
    int y = get_local_id(1) + get_group_id(1) * get_local_size(1);
    out[y * w + x] = x * 1000 + y + get_num_groups(0) * 7 + (int)get_global_size(1) * 100000;
}
__kernel void vec4(__global float4 *o, __global const float4 *a) {
    int i = get_global_id(0);
    o[i] = a[i] * 2.0f + (float4)(1.0f, 2.0f, 3.0f, 4.0f);
}
__kernel void chars(__global uchar *o, __global const char *a, __global short *s) {
    int i = get_global_id(0);
    o[i] = (uchar)(a[i] * 3 + 1);
    s[i] = (short)(a[i] >> 1) - (short)(o[i] / 3);
}
__kernel void atomics(__global int *c, __global uint *u) {
    int g = get_global_id(0);
    atomic_add(&c[0], 2);
    atomic_sub(&c[1], 1);
    atomic_min(&c[2], -g);
    atomic_max(&u[0], (uint)g);
    atomic_xchg(&c[3], 5);
    atomic_cmpxchg(&c[4], 0, 7);
    atomic_dec(&c[5]);
    __local int l;
    if (get_local_id(0) == 0) l = 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    atomic_add(&l, 1);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (get_local_id(0) == 0) c[6 + get_group_id(0)] = l;
}
__kernel void mathf(__global float *o, __global const float *a, __global int *q) {
    int i = get_global_id(0);
    float x = a[i];
    o[i] = sqrt(fabs(x)) + fmin(x, 2.0f) + fmax(x, 1.0f) + floor(x) + ceil(x) + trunc(x) + (float)(int)x;
    q[i] = x > 0.5f ? (int)(x * 4.0f) : -3;
}
__kernel void sel(__global float *o, __global const int *a) {
    int i = get_global_id(0);
    int v = a[i];
    o[i] = (v & 1) ? (float)v * 0.5f : (float)(v / 3);
}
"#;

#[test]
fn opencl_loops_break_continue() {
    if !have_compiler() {
        return;
    }
    let k = cl(MISC, Some("loops"));
    let input: Vec<i32> = vec![5, -1, 7, 300, -9, 12, 2000, 4, 8];
    let mut g = dev();
    let n = 64usize;
    let (po, pi) = (g.alloc(4 * n as u64), g.alloc(4 * input.len() as u64));
    g.write_i32s(pi, &input);
    g.launch(&k, [1, 1, 1], [n as u32, 1, 1], &[po as u32, pi as u32, input.len() as u32]).unwrap();
    let out = g.read_i32s(po, n);
    for (i, &o) in out.iter().enumerate() {
        let mut acc = 0i32;
        for &v in &input {
            if v < 0 {
                continue;
            }
            if v > 1000 {
                break;
            }
            acc += v ^ i as i32;
        }
        assert_eq!(o, acc, "work-item {i}");
    }
}

#[test]
fn opencl_two_dimensional_ids() {
    if !have_compiler() {
        return;
    }
    let k = cl(MISC, Some("twod"));
    let (gx, gy, bx, by) = (2usize, 3usize, 4usize, 2usize);
    let w = gx * bx;
    let mut g = dev();
    let po = g.alloc((4 * w * gy * by) as u64);
    g.launch(&k, [gx as u32, gy as u32, 1], [bx as u32, by as u32, 1], &[po as u32, w as u32]).unwrap();
    let out = g.read_i32s(po, w * gy * by);
    for y in 0..gy * by {
        for x in 0..w {
            let want = (x * 1000 + y + gx * 7 + gy * by * 100000) as i32;
            assert_eq!(out[y * w + x], want, "({x},{y})");
        }
    }
}

#[test]
fn opencl_vectors_and_narrow_types() {
    if !have_compiler() {
        return;
    }
    let k = cl(MISC, Some("vec4"));
    let n = 64usize;
    let mut g = dev();
    let a: Vec<f32> = (0..4 * n).map(|i| i as f32 * 0.75 - 3.0).collect();
    let (po, pa) = (g.alloc(16 * n as u64), g.alloc(16 * n as u64));
    g.write_f32s(pa, &a);
    g.launch(&k, [1, 1, 1], [n as u32, 1, 1], &[po as u32, pa as u32]).unwrap();
    let o = g.read_f32s(po, 4 * n);
    let fused = k.disasm().contains("fma.f32");
    for i in 0..4 * n {
        let c = (i % 4) as f32 + 1.0;
        let want = if fused { a[i].mul_add(2.0, c) } else { a[i] * 2.0 + c };
        assert_eq!(o[i].to_bits(), want.to_bits(), "component {i}");
    }

    let k = cl(MISC, Some("chars"));
    let a: Vec<i8> = (0..n).map(|i| (i as i32 * 37 - 100) as i8).collect();
    let mut g = dev();
    let (po, pa, ps) = (g.alloc(n as u64), g.alloc(n as u64), g.alloc(2 * n as u64));
    g.write(pa, &a.iter().map(|v| *v as u8).collect::<Vec<_>>());
    g.launch(&k, [1, 1, 1], [n as u32, 1, 1], &[po as u32, pa as u32, ps as u32]).unwrap();
    let mut o = vec![0u8; n];
    g.read(po, &mut o);
    let mut s = vec![0u8; 2 * n];
    g.read(ps, &mut s);
    for i in 0..n {
        let oc = (a[i] as i32 * 3 + 1) as u8;
        assert_eq!(o[i], oc, "uchar {i}");
        let sv = i16::from_le_bytes([s[2 * i], s[2 * i + 1]]);
        let want = ((a[i] >> 1) as i16).wrapping_sub((oc / 3) as i16);
        assert_eq!(sv, want, "short {i}");
    }
}

#[test]
fn opencl_atomics_global_and_local() {
    if !have_compiler() {
        return;
    }
    let k = cl(MISC, Some("atomics"));
    let (blocks, threads) = (3usize, 64usize);
    let total = blocks * threads;
    let mut g = dev();
    let (pc, pu) = (g.alloc(4 * 16), g.alloc(4));
    g.write_i32s(pc, &[0, 100, 0, 0, 0, 10]);
    g.launch(&k, [blocks as u32, 1, 1], [threads as u32, 1, 1], &[pc as u32, pu as u32]).unwrap();
    let c = g.read_i32s(pc, 6 + blocks);
    assert_eq!(c[0], 2 * total as i32);
    assert_eq!(c[1], 100 - total as i32);
    assert_eq!(c[2], -(total as i32 - 1));
    assert_eq!(g.read_u32s(pu, 1)[0], total as u32 - 1);
    assert_eq!(c[3], 5);
    assert_eq!(c[4], 7);
    assert_eq!(c[5], 10 - total as i32);
    for b in 0..blocks {
        assert_eq!(c[6 + b], threads as i32, "local counter of block {b}");
    }
}

#[test]
fn opencl_math_select_and_conversions() {
    if !have_compiler() {
        return;
    }
    let k = cl(MISC, Some("mathf"));
    let n = 64usize;
    let a: Vec<f32> = (0..n).map(|i| i as f32 * 0.37 - 9.0).collect();
    let mut g = dev();
    let (po, pa, pq) = (g.alloc(4 * n as u64), g.alloc(4 * n as u64), g.alloc(4 * n as u64));
    g.write_f32s(pa, &a);
    g.launch(&k, [1, 1, 1], [n as u32, 1, 1], &[po as u32, pa as u32, pq as u32]).unwrap();
    let o = g.read_f32s(po, n);
    let q = g.read_i32s(pq, n);
    for i in 0..n {
        let x = a[i];
        let want = x.abs().sqrt() + x.min(2.0) + x.max(1.0) + x.floor() + x.ceil() + x.trunc() + (x as i32) as f32;
        assert_eq!(o[i].to_bits(), want.to_bits(), "mathf {i} (x = {x})");
        assert_eq!(q[i], if x > 0.5 { (x * 4.0) as i32 } else { -3 }, "select {i}");
    }

    let k = cl(MISC, Some("sel"));
    let v: Vec<i32> = (0..n as i32).map(|i| i * 7 - 50).collect();
    let mut g = dev();
    let (po, pv) = (g.alloc(4 * n as u64), g.alloc(4 * n as u64));
    g.write_i32s(pv, &v);
    g.launch(&k, [1, 1, 1], [n as u32, 1, 1], &[po as u32, pv as u32]).unwrap();
    let o = g.read_f32s(po, n);
    for i in 0..n {
        let want = if v[i] & 1 != 0 { v[i] as f32 * 0.5 } else { (v[i] / 3) as f32 };
        assert_eq!(o[i], want, "sel {i}");
    }
}

#[test]
fn opencl_errors_are_clear() {
    if !have_compiler() {
        return;
    }
    let e = Kernel::from_opencl("__kernel void k(__global int *o) { o[0] = undefined_thing; }", None).unwrap_err();
    assert!(e.to_string().contains("compilation failed"), "{e}");
    let private = r#"__kernel void k(__global int *o, __global const int *in) {
        int t[8]; for (int j = 0; j < 8; j++) t[j] = in[j] * j;
        o[get_global_id(0)] = t[in[get_global_id(0)] & 7]; }"#;
    let e = Kernel::from_opencl(private, None).unwrap_err();
    assert!(e.to_string().contains("private"), "{e}");
    let e = Kernel::from_opencl(&example("vector_add.cl"), Some("missing")).unwrap_err();
    assert!(e.to_string().contains("not found"), "{e}");
}

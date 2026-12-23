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

/// Run an OpenCL kernel `k(__global uint *out, __global const uint *in)` on
/// `threads` work-items of one work-group and return `nout` output words.
fn run1(src: &str, input: &[u32], nout: usize, threads: u32) -> Vec<u32> {
    let k = cl(src, None);
    let mut g = dev();
    let (o, i) = (g.alloc(4 * nout as u64), g.alloc(4 * input.len().max(1) as u64));
    g.write_u32s(i, input);
    g.launch(&k, [1, 1, 1], [threads, 1, 1], &[o as u32, i as u32]).unwrap();
    g.read_u32s(o, nout)
}

fn fbits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn opencl_ordered_and_unordered_float_comparisons() {
    if !have_compiler() {
        return;
    }
    // Negated comparisons are unordered in C: !(a < b) is true for a NaN.
    let src = "__kernel void k(__global uint *o, __global const float *in) {
        float a = in[0], b = in[1];
        o[0] = !(a < b); o[1] = !(a >= b); o[2] = islessgreater(a, b); o[3] = a == b;
        o[4] = a != b; o[5] = !(a <= b) ? 10 : 20; o[6] = isunordered(a, b); o[7] = isordered(a, b);
        uint r = 1; if (!(a > b)) r = 2; o[8] = r;
        o[9] = (a < b) || (a > b);
    }";
    let nan = f32::NAN;
    for (a, b) in [(nan, 1.0f32), (1.0, nan), (1.0, 2.0), (2.0, 1.0), (1.0, 1.0)] {
        let un = a.is_nan() || b.is_nan();
        let want = vec![
            !(a < b) as u32,
            !(a >= b) as u32,
            (a < b || a > b) as u32,
            (a == b) as u32,
            (a != b) as u32,
            if !(a <= b) { 10 } else { 20 },
            un as u32,
            !un as u32,
            if !(a > b) { 2 } else { 1 },
            (a < b || a > b) as u32,
        ];
        assert_eq!(run1(src, &fbits(&[a, b]), 10, 1), want, "a={a} b={b}");
    }
}

#[test]
fn opencl_math_builtins_edge_cases() {
    if !have_compiler() {
        return;
    }
    // round: half away from zero, exact for 0.49999997 and odd values above 2^23.
    let xs = [0.49999997f32, 8388609.0, -2.5, 2.5, -0.3, 1e30, 0.5, -8388607.5];
    let src = "__kernel void k(__global float *o, __global const float *in) {
        uint i = get_global_id(0); o[i] = round(in[i]); }";
    let got = run1(src, &fbits(&xs), xs.len(), xs.len() as u32);
    for (x, g) in xs.iter().zip(&got) {
        let want = x.round();
        assert_eq!(*g, want.to_bits(), "round({x}) = {} want {want}", f32::from_bits(*g));
    }
    // pow with a negative base, zero exponents and pown.
    let cases = [(-2.0f32, 3.0f32, -8.0f32), (-2.0, 2.0, 4.0), (5.0, 0.0, 1.0), (0.0, 0.0, 1.0), (2.0, 10.0, 1024.0)];
    let src = "__kernel void k(__global float *o, __global const float *in) {
        uint i = get_global_id(0); o[2 * i] = pow(in[2 * i], in[2 * i + 1]);
        o[2 * i + 1] = pown(in[2 * i], (int)in[2 * i + 1]); }";
    let inp: Vec<f32> = cases.iter().flat_map(|c| [c.0, c.1]).collect();
    let got = run1(src, &fbits(&inp), 2 * cases.len(), cases.len() as u32);
    for (k, c) in cases.iter().enumerate() {
        for g in [got[2 * k], got[2 * k + 1]] {
            let g = f32::from_bits(g);
            assert!((g - c.2).abs() <= c.2.abs() * 1e-6, "pow({}, {}) = {g}, want {}", c.0, c.1, c.2);
        }
    }
    let src = "__kernel void k(__global float *o, __global const float *in) {
        o[0] = pow(in[0], in[1]); o[1] = pow(in[0], in[2]); }";
    let got = run1(src, &fbits(&[-2.0, 0.5, f32::NAN]), 2, 1);
    assert!(f32::from_bits(got[0]).is_nan() && f32::from_bits(got[1]).is_nan(), "{got:x?}");
    // fmod is exact while the quotient is below 2^24, with the sign of x.
    let cases = [(5.5f32, 1.1f32), (-7.0, 2.0), (-4.0, 2.0), (1e7, 3.0), (0.3, 0.1), (-1.25, -0.5), (7.0, 0.0)];
    let src = "__kernel void k(__global float *o, __global const float *in) {
        uint i = get_global_id(0); o[i] = fmod(in[2 * i], in[2 * i + 1]); }";
    let inp: Vec<f32> = cases.iter().flat_map(|c| [c.0, c.1]).collect();
    let got = run1(src, &fbits(&inp), cases.len(), cases.len() as u32);
    for (c, g) in cases.iter().zip(&got) {
        let want = c.0 % c.1; // Rust's % on floats is the exact fmod
        let g = f32::from_bits(*g);
        assert!(g.to_bits() == want.to_bits() || g.is_nan() && want.is_nan(), "fmod({}, {}) = {g}, want {want}", c.0, c.1);
    }
}

#[test]
fn opencl_integer_builtins_on_narrow_and_wide_values() {
    if !have_compiler() {
        return;
    }
    // Narrow (char/short) operands are normalized before the built-in.
    let src = "__kernel void k(__global int *o, __global const int *in) {
        char c = (char)in[0]; char d = (char)in[1]; uchar u = (uchar)in[2]; short s = (short)in[3];
        o[0] = abs(c); o[1] = min(c, d); o[2] = max(c, d); o[3] = clamp(u, (uchar)10, (uchar)200);
        o[4] = abs(s); o[5] = abs_diff(c, d); o[6] = mul_hi(c, d); o[7] = mul_hi(u, (uchar)in[1]);
        o[8] = abs_diff(in[4], in[5]); o[9] = abs_diff((uint)in[6], (uint)in[7]);
        o[10] = clamp(s, (short)-5, (short)5);
    }";
    let inp = [0x1ff, 0x105, 0x1ff, 0x18000, 2_000_000_000, (-1_000_000_000i32) as u32, 1, 0xffff_ffff];
    let got = run1(src, &inp, 11, 1);
    let (c, d, u, s) = (-1i32, 5i32, 255i32, -32768i32);
    let want: Vec<u32> = vec![
        1,
        (-1i32) as u32,
        5,
        200,
        32768,
        6,
        ((c * d) >> 8) as u32,
        ((u * 5) >> 8) as u32,
        3_000_000_000,
        0xffff_fffe,
        (s.clamp(-5, 5)) as u32,
    ];
    assert_eq!(got, want);
    // The high half of a 64-bit product is exact when shifted right by a
    // constant (the usual mul_hi idiom).
    let src = "__kernel void k(__global uint *o, __global const uint *in) {
        uint a = in[0], b = in[1]; int x = (int)in[2], y = (int)in[3];
        ulong p = (ulong)a * (ulong)b; long q = (long)x * (long)y;
        o[0] = (uint)(p >> 32); o[1] = (uint)(p >> 40); o[2] = (uint)(p >> 3); o[3] = (uint)p;
        o[4] = (uint)(q >> 32); o[5] = (uint)(q >> 33); o[6] = (uint)((ulong)a * 1000u >> 32);
    }";
    for inp in [[0xffff_ffffu32, 0x10, 5, 7], [0x9e37_79b9, 0x7f4a_7c15, (-123456789i32) as u32, 987654321]] {
        let got = run1(src, &inp, 7, 1);
        let p = inp[0] as u64 * inp[1] as u64;
        let q = inp[2] as i32 as i64 * inp[3] as i32 as i64;
        let want =
            vec![(p >> 32) as u32, (p >> 40) as u32, (p >> 3) as u32, p as u32, (q >> 32) as u32, (q >> 33) as u32, (inp[0] as u64 * 1000 >> 32) as u32];
        assert_eq!(got, want, "{inp:x?}");
    }
}

#[test]
fn opencl_saturating_and_rounding_conversions() {
    if !have_compiler() {
        return;
    }
    let src = "__kernel void k(__global int *o, __global const int *in) {
        float f0 = as_float(in[0]), f1 = as_float(in[1]), f2 = as_float(in[2]);
        o[0] = convert_uchar_sat(f0); o[1] = convert_int_rte(f1); o[2] = convert_int_rtz(f1);
        o[3] = convert_int_rtp(f1); o[4] = convert_int_rtn(f1); o[5] = convert_char_sat(-f0);
        o[6] = convert_int_sat(f2); o[7] = convert_uint_sat(-f0); o[8] = convert_short_sat_rte(f1 * 10000.0f);
        o[9] = convert_ushort_sat(f2); o[10] = convert_int_sat(-f2); o[11] = convert_uchar_sat_rtp(as_float(in[3]));
        o[12] = convert_uint(f1 * -2.0f); o[13] = convert_int_rte(as_float(in[4]));
    }";
    let inp = [300.0f32.to_bits(), (-3.5f32).to_bits(), 3e10f32.to_bits(), 254.2f32.to_bits(), 2.5f32.to_bits()];
    let got = run1(src, &inp, 14, 1);
    let want: Vec<i32> = vec![255, -4, -3, -3, -4, -128, i32::MAX, 0, -32768, 65535, i32::MIN, 255, 7, 2];
    assert_eq!(got, want.iter().map(|&v| v as u32).collect::<Vec<_>>());
    // Integer-to-integer saturation arrives without its source signedness
    // from clang's SPIR-V backend: rejected rather than guessed.
    let e = Kernel::from_opencl("__kernel void k(__global char *o, __global const int *in) { o[0] = convert_char_sat(in[0]); }", None)
        .unwrap_err()
        .to_string();
    assert!(e.contains("saturating integer-to-integer"), "{e}");
    // So are int-to-float conversions with a directed rounding mode.
    let e = Kernel::from_opencl("__kernel void k(__global float *o, __global const int *in) { o[0] = convert_float_rtz(in[0]); }", None)
        .unwrap_err()
        .to_string();
    assert!(e.contains("round to nearest"), "{e}");
}

#[test]
fn opencl_unsupported_64_bit_atomics_are_rejected() {
    if !have_compiler() {
        return;
    }
    let src = "#pragma OPENCL EXTENSION cl_khr_int64_base_atomics : enable
        __kernel void k(__global long *a) { atom_add(a, 1L); }";
    let e = Kernel::from_opencl(src, None).unwrap_err().to_string();
    assert!(e.contains("32-bit"), "{e}");
}

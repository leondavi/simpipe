//! Tests of the OpenCL C -> SPIR-V -> SIMT front end.
//!
//! Tests that compile OpenCL C need a SPIR-V capable clang (see
//! `opencl::find_compiler`); they are skipped with a message otherwise, or
//! fail when `SIMPIPE_REQUIRE_CLANG=1` (see `opencl::test_compiler_gate`). The
//! checked-in `vector_add.spv` test always runs.

use super::*;

const EX: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/gpu");

fn have_compiler() -> bool {
    opencl::test_compiler_gate()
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
    // The translation declares the parameters' kinds, so buffers and
    // scalars given apart (as `simpipe gpu` and the app give them, buffers
    // first) bind to `(int n, float a, x, y)`.
    use super::ParamKind::{Buffer, Scalar};
    assert_eq!(k.param_kinds, [Scalar, Scalar, Buffer, Buffer]);
    let params = k.bind_args(&[px as u32, py as u32], &[n as u32, a.to_bits()]).unwrap();
    assert_eq!(params, [n as u32, a.to_bits(), px as u32, py as u32]);
    g.launch(&k, [n.div_ceil(128) as u32, 1, 1], [128, 1, 1], &params).unwrap();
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
#[allow(clippy::neg_cmp_op_on_partial_ord, clippy::double_comparisons)] // NaN semantics are the point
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
    // pow(-1, +-inf) is 1.
    let got = run1(src, &fbits(&[-1.0, f32::INFINITY, f32::NEG_INFINITY]), 2, 1);
    assert_eq!(got, vec![1f32.to_bits(); 2]);
    // fmod is exact while the quotient is below 2^24, with the sign of x.
    let cases = [(5.5f32, 1.1f32), (-7.0, 2.0), (-4.0, 2.0), (1e7, 3.0), (0.3, 0.1), (-1.25, -0.5), (7.0, 0.0)];
    let src = "__kernel void k(__global float *o, __global const float *in) {
        uint i = get_global_id(0); o[i] = fmod(in[2 * i], in[2 * i + 1]); }";
    let inp: Vec<f32> = cases.iter().flat_map(|c| [c.0, c.1]).collect();
    let got = run1(src, &fbits(&inp), cases.len(), cases.len() as u32);
    for (c, g) in cases.iter().zip(&got) {
        let want = c.0 % c.1; // Rust's % on floats is the exact fmod
        let g = f32::from_bits(*g);
        assert!(
            g.to_bits() == want.to_bits() || g.is_nan() && want.is_nan(),
            "fmod({}, {}) = {g}, want {want}",
            c.0,
            c.1
        );
    }
}

/// Error of `got` against the exact `want` in units in the last place of
/// the float nearest `want` (subnormal results count in 2^-149 units).
fn ulp_err(got: f32, want: f64) -> f64 {
    let w = want.abs().max(f32::MIN_POSITIVE as f64);
    let ulp = 2f64.powi(w.log2().floor() as i32 - 23);
    (got as f64 - want).abs() / ulp
}

#[test]
fn opencl_exp_exp10_and_pow_meet_the_opencl_accuracy() {
    if !have_compiler() {
        return;
    }
    // OpenCL 1.2 allows 3 ulp for exp and exp10 and 16 for pow, pown and powr.
    let src = "__kernel void k(__global float *o, __global const float *in) {
        uint i = get_global_id(0); float x = in[3 * i], b = in[3 * i + 1], y = in[3 * i + 2];
        o[5 * i] = exp(x); o[5 * i + 1] = exp10(x * 0.45f); o[5 * i + 2] = pow(b, y);
        o[5 * i + 3] = powr(b, y); o[5 * i + 4] = pown(-b, 7); }";
    let n = 2048usize;
    let ys = [19.5f32, -19.5, 0.5, 2.0, 7.25, -3.7, 1.0 / 3.0, 11.0, -0.75, 31.0];
    let mut inp = Vec::with_capacity(3 * n);
    for i in 0..n {
        let t = i as f32 / n as f32;
        // exp: [-103, 88.7], with every 8th value small; pow: bases in [2^-6, 2^6].
        let x = if i % 8 == 0 { (t - 0.5) * 1e-3 } else { -103.0 + 191.7 * t };
        let b = 2f32.powf(12.0 * t - 6.0) * if i % 16 == 3 { 1.0 + 1e-6 } else { 1.0 };
        inp.extend([x, b, ys[i % ys.len()]]);
    }
    let k = cl(src, None);
    let mut g = dev();
    let (o, ip) = (g.alloc(20 * n as u64), g.alloc(12 * n as u64));
    g.write_f32s(ip, &inp);
    g.launch(&k, [(n / 256) as u32, 1, 1], [256, 1, 1], &[o as u32, ip as u32]).unwrap();
    let got = g.read_f32s(o, 5 * n);
    let mut worst = [0f64; 5];
    for i in 0..n {
        let (x, b, y) = (inp[3 * i] as f64, inp[3 * i + 1] as f64, inp[3 * i + 2] as f64);
        let x10 = (inp[3 * i] * 0.45f32) as f64;
        let want = [x.exp(), 10f64.powf(x10), b.powf(y), b.powf(y), -b.powi(7)];
        for k in 0..5 {
            // Only results in the float range (pow overflows for some pairs).
            if want[k].abs() > f32::MAX as f64 || want[k].abs() < 2f64.powi(-149) {
                continue;
            }
            let e = ulp_err(got[5 * i + k], want[k]);
            assert!(e.is_finite(), "k={k} x={x} b={b} y={y}: {} want {}", got[5 * i + k], want[k]);
            worst[k] = worst[k].max(e);
        }
    }
    eprintln!(
        "max ulp error: exp {:.2} exp10 {:.2} pow {:.2} powr {:.2} pown {:.2}",
        worst[0], worst[1], worst[2], worst[3], worst[4]
    );
    assert!(worst[0] <= 3.0 && worst[1] <= 3.0, "{worst:?}");
    assert!(worst[2] <= 16.0 && worst[3] <= 16.0 && worst[4] <= 16.0, "{worst:?}");
    // Special values.
    let src = "__kernel void k(__global float *o, __global const float *in) {
        uint i = get_global_id(0); o[3 * i] = exp(in[i]); o[3 * i + 1] = exp10(in[i]);
        o[3 * i + 2] = pow(in[i], 3.0f); }";
    let xs = [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 100.0, -110.0, 0.0, -0.0, 1e-30, 88.72, -2.0, 1e-40];
    let got = run1(src, &fbits(&xs), 3 * xs.len(), xs.len() as u32);
    for (i, &x) in xs.iter().enumerate() {
        let want = [(x as f64).exp(), 10f64.powf(x as f64), (x as f64).powi(3)];
        for k in 0..3 {
            let (g, w) = (f32::from_bits(got[3 * i + k]), want[k] as f32);
            let ok = if w.is_nan() {
                g.is_nan()
            } else if w.is_infinite() || w == 0.0 {
                g == w && g.is_sign_negative() == w.is_sign_negative()
            } else {
                ulp_err(g, want[k]) <= 3.0
            };
            assert!(ok, "k={k} x={x}: got {g} want {w}");
        }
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
        let want = vec![
            (p >> 32) as u32,
            (p >> 40) as u32,
            (p >> 3) as u32,
            p as u32,
            (q >> 32) as u32,
            (q >> 33) as u32,
            ((inp[0] as u64 * 1000) >> 32) as u32,
        ];
        assert_eq!(got, want, "{inp:x?}");
    }
}

#[test]
fn opencl_64_bit_integer_arithmetic_is_exact() {
    if !have_compiler() {
        return;
    }
    // Products, shifts, 64-bit constants, sums of them, comparisons,
    // selects, loop-carried values and conversions, against u64/i64 on the
    // host. The low halves of the products alone would give other results.
    let src = "__kernel void k(__global uint *o, __global const uint *in) {
        uint i = get_global_id(0);
        uint a = in[2 * i], b = in[2 * i + 1];
        __global uint *r = o + 24 * i;
        ulong p = (ulong)a * (ulong)b;
        r[0] = (uint)p; r[1] = (uint)(p >> 32); r[2] = p > 0x100000000UL;
        long s = (long)(int)a + (long)b * 65536L;
        r[3] = (uint)(s >> 20); r[4] = (uint)(s >> 40);
        ulong q = p + (ulong)a * 7919UL;
        r[5] = (uint)(q >> 33); r[6] = (p >> 7) == (q >> 7); r[7] = q >= p + 4000000000UL;
        long d = (long)(int)a - (long)b * 3L;
        r[8] = d < 0; r[9] = (uint)(d >> 32); r[10] = (uint)((ulong)d >> 35);
        ulong x = p ^ (q << 3);
        r[11] = (uint)(x >> 31);
        uint n = b & 63;
        r[12] = (uint)((p << n) >> 32); r[13] = (uint)(p >> n); r[14] = (uint)(d >> n);
        r[15] = as_uint((float)p); r[16] = as_uint((float)d);
        long t = (long)(-(float)a * 3.5f);
        r[17] = (uint)t; r[18] = (uint)(t >> 32);
        ulong acc = 0;
        for (uint j = 0; j < (b & 15); j++) acc += (ulong)a * (j + 1);
        r[19] = (uint)(acc >> 32); r[20] = acc > 0x200000000UL;
        ulong m = a > b ? p : q;
        r[21] = (uint)(m >> 32);
        r[22] = (uint)(-s >> 16); r[23] = (uint)(~p >> 40);
    }";
    let mut inp = vec![0u32, 0, 1, 0xffff_ffff, 0xffff_ffff, 0xffff_ffff, 0x8000_0000, 0x7fff_ffff, 100000, 100000];
    inp.extend(rnd(2 * 251, 77));
    let n = inp.len() / 2;
    let got = run1(src, &inp, 24 * n, n as u32);
    for i in 0..n {
        let (a, b) = (inp[2 * i], inp[2 * i + 1]);
        let p = a as u64 * b as u64;
        let s = a as i32 as i64 + b as i64 * 65536;
        let q = p.wrapping_add(a as u64 * 7919);
        let d = a as i32 as i64 - b as i64 * 3;
        let x = p ^ (q << 3);
        let nn = b & 63;
        let t = (-(a as f32) * 3.5f32) as i64;
        let acc = (0..(b & 15) as u64).fold(0u64, |s, j| s.wrapping_add(a as u64 * (j + 1)));
        let m = if a > b { p } else { q };
        let want: Vec<u32> = vec![
            p as u32,
            (p >> 32) as u32,
            (p > 0x1_0000_0000) as u32,
            (s >> 20) as u32,
            (s >> 40) as u32,
            (q >> 33) as u32,
            (p >> 7 == q >> 7) as u32,
            (q >= p.wrapping_add(4_000_000_000)) as u32,
            (d < 0) as u32,
            (d >> 32) as u32,
            ((d as u64) >> 35) as u32,
            (x >> 31) as u32,
            ((p << nn) >> 32) as u32,
            (p >> nn) as u32,
            (d >> nn) as u32,
            (p as f32).to_bits(),
            (d as f32).to_bits(),
            t as u32,
            (t >> 32) as u32,
            (acc >> 32) as u32,
            (acc > 0x2_0000_0000) as u32,
            (m >> 32) as u32,
            ((-s) >> 16) as u32,
            ((!p) >> 40) as u32,
        ];
        assert_eq!(&got[24 * i..24 * i + 24], &want[..], "a={a:#x} b={b:#x}");
    }
}

#[test]
fn opencl_64_bit_division_beyond_32_bits_is_rejected() {
    if !have_compiler() {
        return;
    }
    // A 64-bit product divided by a constant (the low halves alone would
    // give a wrong quotient) is rejected with a clear message.
    let src = "__kernel void k(__global uint *out, uint a, uint b) {
        uint i = get_global_id(0);
        ulong p = (ulong)a * (ulong)b;
        out[i * 2] = (uint)(p / 3);
        out[i * 2 + 1] = (uint)(p % 1000003UL); }";
    let e = Kernel::from_opencl(src, None).unwrap_err().to_string();
    assert!(e.contains("64-bit integer division") && e.contains("long or ulong"), "{e}");
    // Division of 32-bit values cast to 64 bits is exact.
    let src = "__kernel void k(__global uint *o, __global const uint *in) {
        uint a = in[0], b = in[1]; int x = (int)in[2], y = (int)in[3];
        o[0] = (uint)((ulong)a / (ulong)b); o[1] = (uint)((ulong)a % (ulong)b);
        o[2] = (uint)((long)x / (long)y); o[3] = (uint)((long)x % (long)y);
        o[4] = (uint)(((long)x / (long)y) >> 32); }";
    let inp = [4_000_000_000u32, 7, (-2_000_000_000i32) as u32, 3];
    let got = run1(src, &inp, 5, 1);
    let (x, y) = (-2_000_000_000i64, 3i64);
    assert_eq!(got, vec![4_000_000_000 / 7, 4_000_000_000 % 7, (x / y) as u32, (x % y) as u32, ((x / y) >> 32) as u32]);
}

#[test]
fn opencl_64_bit_high_halves_cost_nothing_when_unused() {
    if !have_compiler() {
        return;
    }
    // Index arithmetic in size_t and a truncated product compile to the
    // same 32-bit instructions as before: no high half is computed.
    let src = "__kernel void k(__global uint *o, __global const uint *in, uint n) {
        size_t i = get_global_id(0);
        if (i < n) o[i * 3 + 1] = (uint)((ulong)in[i] * (ulong)in[i + 1]) + (uint)(i << 40 >> 38); }";
    let simt = opencl::to_simt(src, None).unwrap();
    assert!(!simt.contains("mul.hi"), "{simt}");
    assert_eq!(simt.matches("cmp.").count(), 1, "{simt}");
}

#[test]
fn opencl_64_bit_sums_constants_built_ins_and_size_t() {
    if !have_compiler() {
        return;
    }
    // A ulong accumulator, a 64-bit constant in a built-in, sign extension
    // read back through the high half, size_t arithmetic that wraps, an
    // add with carry, and the 64-bit integer built-ins.
    let src = "__kernel void k(__global uint *o, __global const uint *in, int n) {
        uint i = get_global_id(0);
        uint a = in[2 * i], b = in[2 * i + 1];
        __global uint *r = o + 20 * i;
        ulong s = 0;
        for (int j = 0; j < n; j++) s += in[j];
        r[0] = (uint)s; r[1] = (uint)(s >> 32);
        long v = (long)a + 1;
        r[2] = (uint)min(v, 0x100000000L); r[3] = (uint)(min(v, 0x100000000L) >> 32);
        long e = (int)a;
        r[4] = (uint)((ulong)e >> 32);
        size_t z = get_global_id(0) + 8;
        r[5] = z - 9 < 10; r[6] = (long)z - 9 < 0;
        ulong c = (ulong)a + b;
        r[7] = (uint)(c >> 32);
        long m = max((long)a, (long)(int)b);
        r[8] = (uint)m; r[9] = (uint)(m >> 32);
        ulong cl = clamp((ulong)a + (ulong)b, 5UL, 0x100000000UL);
        r[10] = (uint)cl; r[11] = (uint)(cl >> 32);
        ulong d = abs_diff((long)(int)a, (long)b);
        r[12] = (uint)d; r[13] = (uint)(d >> 32);
        ulong w = ((ulong)a << 32) | b;
        r[14] = (uint)popcount(w); r[15] = (uint)clz(w); r[16] = (uint)ctz(w);
        ulong t = rotate(w, (ulong)(b & 63));
        r[17] = (uint)t; r[18] = (uint)(t >> 32);
        r[19] = (uint)(abs((long)(int)a) >> 31);
    }";
    let mut inp = vec![0u32, 0, 1, 0xffff_ffff, 0xffff_ffff, 0xffff_ffff, 0x8000_0000, 0x7fff_ffff, 4_000_000_000, 5];
    inp.extend(rnd(2 * 59, 91));
    let n = inp.len() / 2;
    let k = cl(src, None);
    let mut g = dev();
    let (o, ip) = (g.alloc(80 * n as u64), g.alloc(4 * inp.len() as u64));
    g.write_u32s(ip, &inp);
    let cnt = 12u32;
    g.launch(&k, [1, 1, 1], [n as u32, 1, 1], &[o as u32, ip as u32, cnt]).unwrap();
    let got = g.read_u32s(o, 20 * n);
    let s: u64 = inp[..cnt as usize].iter().map(|&x| x as u64).sum();
    for i in 0..n {
        let (a, b) = (inp[2 * i], inp[2 * i + 1]);
        let v = a as i64 + 1;
        let mn = v.min(0x1_0000_0000);
        let e = a as i32 as i64;
        let z = i as u64 + 8;
        let m = (a as i64).max(b as i32 as i64);
        let cl = (a as u64 + b as u64).clamp(5, 0x1_0000_0000);
        let d = (a as i32 as i64).abs_diff(b as i64);
        let w = (a as u64) << 32 | b as u64;
        let t = w.rotate_left(b & 63);
        let want: Vec<u32> = vec![
            s as u32,
            (s >> 32) as u32,
            mn as u32,
            (mn >> 32) as u32,
            ((e as u64) >> 32) as u32,
            (z.wrapping_sub(9) < 10) as u32,
            ((z as i64 - 9) < 0) as u32,
            ((a as u64 + b as u64) >> 32) as u32,
            m as u32,
            (m >> 32) as u32,
            cl as u32,
            (cl >> 32) as u32,
            d as u32,
            (d >> 32) as u32,
            w.count_ones(),
            w.leading_zeros(),
            w.trailing_zeros(),
            t as u32,
            (t >> 32) as u32,
            ((a as i32 as i64).unsigned_abs() >> 31) as u32,
        ];
        assert_eq!(&got[20 * i..20 * i + 20], &want[..], "i={i} a={a:#x} b={b:#x}");
    }
}

#[test]
fn opencl_fmod_is_exact() {
    if !have_compiler() {
        return;
    }
    // IEEE fmod is exact for every pair, however far apart the exponents.
    let src = "__kernel void k(__global float *o, __global const float *in) {
        uint i = get_global_id(0); o[2 * i] = fmod(in[2 * i], in[2 * i + 1]);
        o[2 * i + 1] = fmod(-in[2 * i], in[2 * i + 1]); }";
    let mut pairs: Vec<(f32, f32)> = vec![
        (1.0, 1e-30),
        (1.0, 1.4e-45),
        (5.0, f32::INFINITY),
        (1e10, 3.0),
        (f32::MAX, 1.4e-45),
        (f32::MAX, 3.0),
        (7.0, 0.0),
        (f32::INFINITY, 2.0),
        (f32::NAN, 2.0),
        (2.0, f32::NAN),
        (0.0, 3.0),
        (5.5, 1.1),
        (1e-40, 3e-41),
        (3e-41, 1e-40),
        (-0.0, 1.0),
        (16777217.0, 2.0),
    ];
    for (k, w) in rnd(256, 5).chunks(2).enumerate() {
        // Random magnitudes over the whole range, finite.
        let f = |u: u32| f32::from_bits(u % 0x7f80_0000);
        pairs.push((f(w[0]), if k % 3 == 0 { f(w[1]) } else { f(w[1] >> 4) }));
    }
    let inp: Vec<f32> = pairs.iter().flat_map(|p| [p.0, p.1]).collect();
    let got = run1(src, &fbits(&inp), 2 * pairs.len(), pairs.len() as u32);
    for (k, &(x, y)) in pairs.iter().enumerate() {
        for (j, x) in [x, -x].into_iter().enumerate() {
            let want = x % y; // Rust's % on floats is the exact fmod
            let g = f32::from_bits(got[2 * k + j]);
            assert!(
                g.to_bits() == want.to_bits() || g.is_nan() && want.is_nan(),
                "fmod({x:e}, {y:e}) = {g:e}, want {want:e}"
            );
        }
    }
}

#[test]
fn opencl_vload_and_vstore() {
    if !have_compiler() {
        return;
    }
    let src = "__kernel void k(__global uint *O, __global const uint *A) {
        uint i = get_global_id(0); uint4 v = vload4(i, A); uint3 t = vload3(i, A + 1);
        vstore4(v.s3210 + t.s0120, i, O); }";
    let a: Vec<u32> = (0..64).map(|x| x * 7 + 1).collect();
    let got = run1(src, &a, 32, 8);
    let mut want = vec![];
    for i in 0..8 {
        let (v, t) = (&a[4 * i..4 * i + 4], &a[3 * i + 1..3 * i + 4]);
        want.extend([v[3] + t[0], v[2] + t[1], v[1] + t[2], v[0] + t[0]]);
    }
    assert_eq!(got, want);
}

#[test]
fn opencl_bit_counting_builtins() {
    if !have_compiler() {
        return;
    }
    let src = "__kernel void k(__global uint *o, __global const uint *in) {
        uint i = get_global_id(0), x = in[i];
        o[6 * i] = clz(x); o[6 * i + 1] = __builtin_ctz(x | 0x80000000u); o[6 * i + 2] = popcount(x);
        o[6 * i + 3] = clz((uchar)x); o[6 * i + 4] = popcount((short)x); o[6 * i + 5] = popcount((char)x);
    }";
    let xs = [0u32, 1, 0x8000_0000, 0xffff_ffff, 0x0001_0000, 0x1234_5678, 0x80, 0x10_0000];
    let got = run1(src, &xs, 6 * xs.len(), xs.len() as u32);
    for (i, &x) in xs.iter().enumerate() {
        let want = [
            x.leading_zeros(),
            (x | 0x8000_0000).trailing_zeros(),
            x.count_ones(),
            (x as u8).leading_zeros(),
            (x as u16).count_ones(),
            (x as u8).count_ones(),
        ];
        assert_eq!(got[6 * i..6 * i + 6], want, "x = {x:#x}");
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
    // from clang's SPIR-V backend; the prelude defines the plain forms (see
    // `opencl_saturating_integer_conversions_are_exact`), and the forms with
    // a rounding mode are rejected rather than guessed.
    let e = Kernel::from_opencl(
        "__kernel void k(__global char *o, __global const int *in) { o[0] = convert_char_sat_rte(in[0]); }",
        None,
    )
    .unwrap_err()
    .to_string();
    assert!(e.contains("saturating integer-to-integer"), "{e}");
    // So are int-to-float conversions with a directed rounding mode.
    let e = Kernel::from_opencl(
        "__kernel void k(__global float *o, __global const int *in) { o[0] = convert_float_rtz(in[0]); }",
        None,
    )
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

#[test]
fn opencl_unsupported_builtins_and_instructions_are_named() {
    if !have_compiler() {
        return;
    }
    let cases = [
        (
            "__kernel void k(__global float *o, __global int *c) {
                uint i = get_global_id(0); o[i] = remainder(o[i], o[i + 1]); }",
            "`remainder` (OpenCL.std #51)",
        ),
        ("__kernel void k(__global float4 *o) { o[0] = (float4)(length(o[1])); }", "`length` (OpenCL.std #106)"),
        ("__kernel void k(__global int4 *o) { o[0].x = any(o[1]); }", "OpAny"),
    ];
    for (src, want) in cases {
        let e = Kernel::from_opencl(src, None).unwrap_err().to_string();
        assert!(e.contains(want), "{e}");
        assert!(!e.contains("opcode"), "{e}");
    }
}

// ------------------------------------------------------------------
// Random OpenCL C kernels against a CPU interpreter of the same program.
// Integer arithmetic is done in `uint` (signed operations through casts) so
// the C source has no undefined behaviour; float code avoids the
// approximate SFU functions and contraction (FP_CONTRACT OFF).

mod fuzz {
    pub const NU: usize = 10; // uint variables v0..
    pub const NF: usize = 3; // float variables f0..
    pub const LS: u32 = 64; // work-group size

    #[derive(Clone)]
    pub enum U {
        Var(usize),
        Lid,
        Gid,
        K(u32),
        Bin(&'static str, Box<U>, Box<U>),
        /// signed op through casts: shr, div, rem, lt, min, max
        Signed(&'static str, Box<U>, Box<U>),
        Narrow(&'static str, Box<U>),
        Call(&'static str, Vec<U>),
        Sel(Box<C>, Box<U>, Box<U>),
        FromF(&'static str, Box<F>),
        Cmp(Box<C>),
    }
    #[derive(Clone)]
    pub enum F {
        Var(usize),
        K(f32),
        Bin(&'static str, Box<F>, Box<F>),
        Call(&'static str, Vec<F>),
        FromU(bool, Box<U>),
        Sel(Box<C>, Box<F>, Box<F>),
    }
    #[derive(Clone)]
    pub enum C {
        U(&'static str, U, U),
        S(&'static str, U, U),
        F(&'static str, F, F),
        Not(Box<C>),
        And(Box<C>, Box<C>),
        Or(Box<C>, Box<C>),
    }
    #[derive(Clone)]
    pub enum S {
        SetU(usize, U),
        SetF(usize, F),
        If(C, Vec<S>, Vec<S>),
        /// for (uint i = 0; i < (bound & 7); i++)
        For(U, Vec<S>),
        Break(C),
        Continue(C),
        Return(C),
        /// lm[lid] = v; barrier; dst ^= lm[(lid * mul + add) % LS]; barrier
        Exchange(usize, usize, u32, u32),
        Atomic(&'static str, usize, U),
        Vec4(usize, &'static str, [U; 8]),
    }

    pub struct Gen {
        pub seed: u64,
        /// Early returns and barriers do not mix (a work-item that returned
        /// never reaches the barrier): each program uses one or the other.
        pub returns: bool,
    }
    impl Gen {
        pub fn r(&mut self, n: u32) -> u32 {
            self.seed = self.seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.seed >> 33) as u32) % n
        }
        pub fn u(&mut self, d: u32) -> U {
            if d == 0 || self.r(4) == 0 {
                return match self.r(6) {
                    0 => U::K([0, 1, 7, 31, 0x8000_0000, 0xffff_ffff, 1000, 0x7fff_ffff][self.r(8) as usize]),
                    1 => U::Lid,
                    2 => U::Gid,
                    _ => U::Var(self.r(NU as u32) as usize),
                };
            }
            let b = |g: &mut Gen| Box::new(g.u(d - 1));
            match self.r(10) {
                0..=2 => {
                    U::Bin(["+", "-", "*", "&", "|", "^", "<<", ">>", "/", "%"][self.r(10) as usize], b(self), b(self))
                }
                3 => U::Signed(["shr", "div", "rem", "min", "max"][self.r(5) as usize], b(self), b(self)),
                4 => U::Narrow(["char", "uchar", "short", "ushort"][self.r(4) as usize], b(self)),
                5 => {
                    let f = [
                        "abs_c",
                        "min_s",
                        "max_c",
                        "clamp_uc",
                        "abs_diff_i",
                        "abs_diff_u",
                        "mul_hi_u",
                        "mul_hi_i",
                        "mul_hi_c",
                        "abs_diff_s",
                    ][self.r(10) as usize];
                    let n = if f == "clamp_uc" { 3 } else { 2 };
                    U::Call(f, (0..n).map(|_| self.u(d - 1)).collect())
                }
                6 => U::Sel(Box::new(self.c(d - 1)), b(self), b(self)),
                7 => U::FromF(
                    [
                        "convert_int_sat",
                        "convert_uint_sat",
                        "convert_int_sat_rte",
                        "convert_uchar_sat",
                        "convert_char_sat_rtn",
                        "convert_short_sat_rtp",
                    ][self.r(6) as usize],
                    Box::new(self.f(d - 1)),
                ),
                8 => U::Cmp(Box::new(self.c(d - 1))),
                _ => U::Bin(["+", "^"][self.r(2) as usize], b(self), b(self)),
            }
        }
        pub fn f(&mut self, d: u32) -> F {
            if d == 0 || self.r(4) == 0 {
                return match self.r(3) {
                    0 => F::K([0.0, -0.0, 1.5, -2.5, 0.1, 1e20, 3.0][self.r(7) as usize]),
                    _ => F::Var(self.r(NF as u32) as usize),
                };
            }
            let b = |g: &mut Gen| Box::new(g.f(d - 1));
            match self.r(7) {
                0..=2 => F::Bin(["+", "-", "*", "/"][self.r(4) as usize], b(self), b(self)),
                3 => {
                    let f =
                        ["fabs", "floor", "ceil", "trunc", "rint", "round", "sqrt", "fmin", "fmax", "copysign", "fma"]
                            [self.r(11) as usize];
                    let n = match f {
                        "fmin" | "fmax" | "copysign" => 2,
                        "fma" => 3,
                        _ => 1,
                    };
                    F::Call(f, (0..n).map(|_| self.f(d - 1)).collect())
                }
                4 => F::FromU(self.r(2) == 0, Box::new(self.u(d - 1))),
                5 => F::Sel(Box::new(self.c(d - 1)), b(self), b(self)),
                _ => F::Var(self.r(NF as u32) as usize),
            }
        }
        pub fn c(&mut self, d: u32) -> C {
            match self.r(8) {
                0 | 1 => C::U(["<", "<=", "==", "!=", ">", ">="][self.r(6) as usize], self.u(d), self.u(d)),
                2 => C::S(["<", ">="][self.r(2) as usize], self.u(d), self.u(d)),
                3 | 4 => C::F(
                    ["<", "<=", "==", "!=", ">", ">=", "isless", "islessgreater", "isunordered", "isgreaterequal"]
                        [self.r(10) as usize],
                    self.f(d),
                    self.f(d),
                ),
                5 if d > 0 => C::Not(Box::new(self.c(d - 1))),
                6 if d > 0 => C::And(Box::new(self.c(d - 1)), Box::new(self.c(d - 1))),
                7 if d > 0 => C::Or(Box::new(self.c(d - 1)), Box::new(self.c(d - 1))),
                _ => C::U("<", self.u(0), U::K(self.r(100))),
            }
        }
        pub fn stmts(&mut self, depth: u32, in_loop: bool, top: bool, n: u32) -> Vec<S> {
            (0..n).map(|_| self.stmt(depth, in_loop, top)).collect()
        }
        fn stmt(&mut self, depth: u32, in_loop: bool, top: bool) -> S {
            let e = 2 + self.r(2);
            match self.r(16) {
                0..=4 => S::SetU(self.r(NU as u32) as usize, self.u(e)),
                5 | 6 => S::SetF(self.r(NF as u32) as usize, self.f(e)),
                7 | 8 if depth < 3 => {
                    let (a, b) = (1 + self.r(3), self.r(3));
                    S::If(self.c(1), self.stmts(depth + 1, in_loop, false, a), self.stmts(depth + 1, in_loop, false, b))
                }
                9 if depth < 2 => {
                    let n = 1 + self.r(4);
                    S::For(self.u(1), self.stmts(depth + 1, true, false, n))
                }
                10 if in_loop => S::Break(self.c(1)),
                11 if in_loop => S::Continue(self.c(1)),
                12 if !top && self.returns => S::Return(self.c(1)),
                13 if top && !self.returns => {
                    S::Exchange(self.r(NU as u32) as usize, self.r(NU as u32) as usize, 1 + 2 * self.r(8), self.r(LS))
                }
                14 if top => {
                    // One operation per counter, so the order of the
                    // work-items does not matter.
                    let k = self.r(6) as usize;
                    S::Atomic(["add", "or", "xor", "min", "max", "and"][k], k, self.u(1))
                }
                15 => {
                    let us: Vec<U> = (0..8).map(|_| self.u(1)).collect();
                    S::Vec4(
                        self.r(NU as u32) as usize,
                        ["+", "*", "^", "-"][self.r(4) as usize],
                        us.try_into().ok().unwrap(),
                    )
                }
                _ => S::SetU(self.r(NU as u32) as usize, self.u(e)),
            }
        }
    }

    // ---------------------------------------------------------- printing
    pub fn pu(e: &U) -> String {
        match e {
            U::Var(i) => format!("v{i}"),
            U::Lid => "(uint)get_local_id(0)".into(),
            U::Gid => "(uint)get_global_id(0)".into(),
            U::K(k) => format!("{k}u"),
            U::Bin(o, a, b) => match *o {
                "<<" | ">>" => format!("({} {o} ({} & 31u))", pu(a), pu(b)),
                "/" | "%" => format!("({} {o} (({} & 0xffu) + 1u))", pu(a), pu(b)),
                _ => format!("({} {o} {})", pu(a), pu(b)),
            },
            U::Signed(o, a, b) => match *o {
                "shr" => format!("(uint)((int){} >> ({} & 31u))", pu(a), pu(b)),
                "div" => format!("(uint)((int){} / (int)(({} & 0xffu) + 1u))", pu(a), pu(b)),
                "rem" => format!("(uint)((int){} % (int)(({} & 0xffu) + 1u))", pu(a), pu(b)),
                _ => format!("(uint){o}((int){}, (int){})", pu(a), pu(b)),
            },
            U::Narrow(t, a) => format!("(uint)({t}){}", pu(a)),
            U::Call(f, a) => {
                let s: Vec<String> = a.iter().map(pu).collect();
                match *f {
                    "abs_c" => format!("(uint)abs((char){})", s[0]),
                    "min_s" => format!("(uint)min((short){}, (short){})", s[0], s[1]),
                    "max_c" => format!("(uint)max((char){}, (char){})", s[0], s[1]),
                    "clamp_uc" => {
                        format!("(uint)clamp((uchar){}, (uchar)({} & 0x7fu), (uchar)({} | 0x80u))", s[0], s[1], s[2])
                    }
                    "abs_diff_i" => format!("abs_diff((int){}, (int){})", s[0], s[1]),
                    "abs_diff_u" => format!("abs_diff({}, {})", s[0], s[1]),
                    "abs_diff_s" => format!("(uint)abs_diff((short){}, (short){})", s[0], s[1]),
                    "mul_hi_u" => format!("mul_hi({}, {})", s[0], s[1]),
                    "mul_hi_i" => format!("(uint)mul_hi((int){}, (int){})", s[0], s[1]),
                    _ => format!("(uint)mul_hi((char){}, (char){})", s[0], s[1]),
                }
            }
            U::Sel(c, a, b) => format!("({} ? {} : {})", pc(c), pu(a), pu(b)),
            U::FromF(f, x) => format!("(uint){f}({})", pf(x)),
            U::Cmp(c) => format!("(uint)({})", pc(c)),
        }
    }
    pub fn pf(e: &F) -> String {
        match e {
            F::Var(i) => format!("f{i}"),
            F::K(k) => format!("{k:?}f"),
            F::Bin(o, a, b) => format!("({} {o} {})", pf(a), pf(b)),
            F::Call(f, a) => format!("{f}({})", a.iter().map(pf).collect::<Vec<_>>().join(", ")),
            F::FromU(signed, u) => {
                if *signed {
                    format!("(float)(int){}", pu(u))
                } else {
                    format!("(float){}", pu(u))
                }
            }
            F::Sel(c, a, b) => format!("({} ? {} : {})", pc(c), pf(a), pf(b)),
        }
    }
    pub fn pc(c: &C) -> String {
        match c {
            C::U(o, a, b) => format!("({} {o} {})", pu(a), pu(b)),
            C::S(o, a, b) => format!("((int){} {o} (int){})", pu(a), pu(b)),
            C::F(o, a, b) if o.starts_with("is") => format!("{o}({}, {})", pf(a), pf(b)),
            C::F(o, a, b) => format!("({} {o} {})", pf(a), pf(b)),
            C::Not(a) => format!("!{}", pc(a)),
            C::And(a, b) => format!("({} && {})", pc(a), pc(b)),
            C::Or(a, b) => format!("({} || {})", pc(a), pc(b)),
        }
    }
    fn store_all(out: &mut String, ind: &str) {
        for i in 0..NU {
            out.push_str(&format!("{ind}o[gid * {} + {i}] = v{i};\n", NU + NF));
        }
        for i in 0..NF {
            out.push_str(&format!("{ind}o[gid * {} + {}] = as_uint(f{i});\n", NU + NF, NU + i));
        }
    }
    pub fn ps(s: &S, out: &mut String, ind: &str) {
        let deeper = format!("{ind}    ");
        match s {
            S::SetU(i, e) => out.push_str(&format!("{ind}v{i} = {};\n", pu(e))),
            S::SetF(i, e) => out.push_str(&format!("{ind}f{i} = {};\n", pf(e))),
            S::If(c, a, b) => {
                out.push_str(&format!("{ind}if ({}) {{\n", pc(c)));
                a.iter().for_each(|s| ps(s, out, &deeper));
                out.push_str(&format!("{ind}}} else {{\n"));
                b.iter().for_each(|s| ps(s, out, &deeper));
                out.push_str(&format!("{ind}}}\n"));
            }
            S::For(n, body) => {
                out.push_str(&format!("{ind}for (uint i = 0; i < ({} & 7u); i++) {{\n", pu(n)));
                body.iter().for_each(|s| ps(s, out, &deeper));
                out.push_str(&format!("{ind}}}\n"));
            }
            S::Break(c) => out.push_str(&format!("{ind}if ({}) break;\n", pc(c))),
            S::Continue(c) => out.push_str(&format!("{ind}if ({}) continue;\n", pc(c))),
            S::Return(c) => {
                out.push_str(&format!("{ind}if ({}) {{\n", pc(c)));
                store_all(out, &deeper);
                out.push_str(&format!("{deeper}return;\n{ind}}}\n"));
            }
            S::Exchange(src, dst, m, a) => out.push_str(&format!(
                "{ind}lm[lid] = v{src};\n{ind}barrier(CLK_LOCAL_MEM_FENCE);\n{ind}v{dst} ^= lm[(lid * {m}u + {a}u) % {LS}u];\n{ind}barrier(CLK_LOCAL_MEM_FENCE);\n"
            )),
            S::Atomic(o, k, e) => {
                out.push_str(&format!("{ind}atomic_{o}(&cnt[{k}], {});\n", pu(e)));
            }
            S::Vec4(d, o, us) => {
                let s: Vec<String> = us.iter().map(pu).collect();
                out.push_str(&format!(
                    "{ind}{{ uint4 t = (uint4)({}, {}, {}, {}) {o} (uint4)({}, {}, {}, {}).wzyx; v{d} = (t.x ^ t.y) + (t.z * t.w); }}\n",
                    s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]
                ));
            }
        }
    }
    pub fn program(name: &str, body: &[S]) -> String {
        let mut out = format!(
            "__kernel void {name}(__global uint *o, __global const uint *in, __global uint *cnt) {{\n\
             \x20   __local uint lm[{LS}];\n    uint gid = get_global_id(0), lid = get_local_id(0);\n"
        );
        for i in 0..NU {
            out.push_str(&format!("    uint v{i} = in[gid * {} + {i}];\n", NU + NF));
        }
        for i in 0..NF {
            out.push_str(&format!("    float f{i} = as_float(in[gid * {} + {}]);\n", NU + NF, NU + i));
        }
        for s in body {
            ps(s, &mut out, "    ");
        }
        store_all(&mut out, "    ");
        out.push_str("}\n");
        out
    }

    // ------------------------------------------------------ interpreter
    pub struct T {
        pub v: [u32; NU],
        pub f: [f32; NF],
        pub lid: u32,
        pub gid: u32,
        pub done: bool,
        pub out: Option<Vec<u32>>,
    }
    pub enum Flow {
        Normal,
        Break,
        Continue,
        Return,
    }
    fn fsat<const LO: i64, const HI: i64>(x: f32) -> u32 {
        if x.is_nan() {
            0
        } else {
            (x as f64).clamp(LO as f64, HI as f64) as i64 as u32
        }
    }
    pub fn eu(t: &T, e: &U) -> u32 {
        match e {
            U::Var(i) => t.v[*i],
            U::Lid => t.lid,
            U::Gid => t.gid,
            U::K(k) => *k,
            U::Bin(o, a, b) => {
                let (x, y) = (eu(t, a), eu(t, b));
                match *o {
                    "+" => x.wrapping_add(y),
                    "-" => x.wrapping_sub(y),
                    "*" => x.wrapping_mul(y),
                    "&" => x & y,
                    "|" => x | y,
                    "^" => x ^ y,
                    "<<" => x << (y & 31),
                    ">>" => x >> (y & 31),
                    "/" => x / ((y & 0xff) + 1),
                    _ => x % ((y & 0xff) + 1),
                }
            }
            U::Signed(o, a, b) => {
                let (x, y) = (eu(t, a) as i32, eu(t, b));
                (match *o {
                    "shr" => x >> (y & 31),
                    "div" => x / ((y & 0xff) + 1) as i32,
                    "rem" => x % ((y & 0xff) + 1) as i32,
                    "min" => x.min(y as i32),
                    _ => x.max(y as i32),
                }) as u32
            }
            U::Narrow(ty, a) => {
                let x = eu(t, a);
                match *ty {
                    "char" => x as i8 as i32 as u32,
                    "uchar" => x as u8 as u32,
                    "short" => x as i16 as i32 as u32,
                    _ => x as u16 as u32,
                }
            }
            U::Call(f, a) => {
                let s: Vec<u32> = a.iter().map(|x| eu(t, x)).collect();
                let c = |v: u32| v as i8 as i32;
                let sh = |v: u32| v as i16 as i32;
                match *f {
                    "abs_c" => c(s[0]).unsigned_abs() as u8 as u32,
                    "min_s" => sh(s[0]).min(sh(s[1])) as u32,
                    "max_c" => c(s[0]).max(c(s[1])) as u32,
                    "clamp_uc" => (s[0] as u8).clamp((s[1] & 0x7f) as u8, (s[2] | 0x80) as u8) as u32,
                    "abs_diff_i" => (s[0] as i32 as i64 - s[1] as i32 as i64).unsigned_abs() as u32,
                    "abs_diff_u" => s[0].abs_diff(s[1]),
                    "abs_diff_s" => (sh(s[0]) - sh(s[1])).unsigned_abs() as u16 as u32,
                    "mul_hi_u" => ((s[0] as u64 * s[1] as u64) >> 32) as u32,
                    "mul_hi_i" => ((s[0] as i32 as i64 * s[1] as i32 as i64) >> 32) as u32,
                    _ => ((c(s[0]) * c(s[1])) >> 8) as i8 as i32 as u32,
                }
            }
            U::Sel(c, a, b) => {
                if ec(t, c) {
                    eu(t, a)
                } else {
                    eu(t, b)
                }
            }
            U::FromF(f, x) => {
                let x = ef(t, x);
                match *f {
                    "convert_int_sat" => fsat::<{ i32::MIN as i64 }, { i32::MAX as i64 }>(x.trunc()),
                    "convert_uint_sat" => fsat::<0, { u32::MAX as i64 }>(x.trunc()),
                    "convert_int_sat_rte" => fsat::<{ i32::MIN as i64 }, { i32::MAX as i64 }>(x.round_ties_even()),
                    "convert_uchar_sat" => fsat::<0, 255>(x.trunc()),
                    "convert_char_sat_rtn" => fsat::<-128, 127>(x.floor()),
                    _ => fsat::<-32768, 32767>(x.ceil()),
                }
            }
            U::Cmp(c) => ec(t, c) as u32,
        }
    }
    fn canon(x: f32) -> f32 {
        if x.is_nan() {
            f32::from_bits(0x7fff_ffff)
        } else {
            x
        }
    }
    pub fn ef(t: &T, e: &F) -> f32 {
        match e {
            F::Var(i) => t.f[*i],
            F::K(k) => *k,
            // Arithmetic NaNs are the model's canonical NaN (positive), which
            // copysign can observe.
            F::Bin(o, a, b) => {
                let (x, y) = (ef(t, a), ef(t, b));
                canon(match *o {
                    "+" => x + y,
                    "-" => x - y,
                    "*" => x * y,
                    _ => x / y,
                })
            }
            F::Call(f, a) => {
                let s: Vec<f32> = a.iter().map(|x| ef(t, x)).collect();
                let r = match *f {
                    "fabs" => return s[0].abs(),
                    "copysign" => return s[0].copysign(s[1]),
                    "floor" => s[0].floor(),
                    "ceil" => s[0].ceil(),
                    "trunc" => s[0].trunc(),
                    "rint" => s[0].round_ties_even(),
                    "round" => s[0].round(),
                    "sqrt" => s[0].sqrt(),
                    // The model orders -0 below +0 (OpenCL allows either).
                    "fmin" if s[0] == s[1] => f32::from_bits(s[0].to_bits() | s[1].to_bits()),
                    "fmax" if s[0] == s[1] => f32::from_bits(s[0].to_bits() & s[1].to_bits()),
                    "fmin" => s[0].min(s[1]),
                    "fmax" => s[0].max(s[1]),
                    _ => s[0].mul_add(s[1], s[2]),
                };
                canon(r)
            }
            F::FromU(signed, u) => {
                let x = eu(t, u);
                if *signed {
                    x as i32 as f32
                } else {
                    x as f32
                }
            }
            F::Sel(c, a, b) => {
                if ec(t, c) {
                    ef(t, a)
                } else {
                    ef(t, b)
                }
            }
        }
    }
    pub fn ec(t: &T, c: &C) -> bool {
        match c {
            C::U(o, a, b) | C::S(o, a, b) => {
                let (x, y) = (eu(t, a), eu(t, b));
                let ord = if matches!(c, C::S(..)) { (x as i32).cmp(&(y as i32)) } else { x.cmp(&y) };
                match *o {
                    "<" => ord.is_lt(),
                    "<=" => ord.is_le(),
                    "==" => ord.is_eq(),
                    "!=" => ord.is_ne(),
                    ">" => ord.is_gt(),
                    _ => ord.is_ge(),
                }
            }
            C::F(o, a, b) => {
                let (x, y) = (ef(t, a), ef(t, b));
                match *o {
                    "<" | "isless" => x < y,
                    "<=" => x <= y,
                    "==" => x == y,
                    "!=" => x != y,
                    ">" => x > y,
                    ">=" | "isgreaterequal" => x >= y,
                    "islessgreater" => !x.is_nan() && !y.is_nan() && x != y,
                    _ => x.is_nan() || y.is_nan(),
                }
            }
            C::Not(a) => !ec(t, a),
            C::And(a, b) => ec(t, a) && ec(t, b),
            C::Or(a, b) => ec(t, a) || ec(t, b),
        }
    }
    fn snapshot(t: &T) -> Vec<u32> {
        t.v.iter().copied().chain(t.f.iter().map(|x| x.to_bits())).collect()
    }
    /// Execute `s` for one work-item (no barriers inside).
    pub fn exec(t: &mut T, s: &[S], cnt: &mut [u32; 6]) -> Flow {
        for st in s {
            match st {
                S::SetU(i, e) => t.v[*i] = eu(t, e),
                S::SetF(i, e) => t.f[*i] = ef(t, e),
                S::If(c, a, b) => {
                    let f = if ec(t, c) { exec(t, a, cnt) } else { exec(t, b, cnt) };
                    if !matches!(f, Flow::Normal) {
                        return f;
                    }
                }
                S::For(n, body) => {
                    let mut i = 0u32;
                    while i < (eu(t, n) & 7) {
                        match exec(t, body, cnt) {
                            Flow::Break => break,
                            Flow::Return => return Flow::Return,
                            _ => {}
                        }
                        i += 1;
                    }
                }
                S::Break(c) if ec(t, c) => return Flow::Break,
                S::Continue(c) if ec(t, c) => return Flow::Continue,
                S::Return(c) if ec(t, c) => {
                    t.out = Some(snapshot(t));
                    return Flow::Return;
                }
                S::Break(_) | S::Continue(_) | S::Return(_) => {}
                S::Atomic(o, k, e) => {
                    let (x, c) = (eu(t, e), &mut cnt[*k]);
                    *c = match *o {
                        "add" => c.wrapping_add(x),
                        "or" => *c | x,
                        "xor" => *c ^ x,
                        "min" => (*c).min(x),
                        "max" => (*c).max(x),
                        _ => *c & x,
                    };
                }
                S::Vec4(d, o, us) => {
                    let s: Vec<u32> = us.iter().map(|u| eu(t, u)).collect();
                    let bv = [s[7], s[6], s[5], s[4]];
                    let r: Vec<u32> = (0..4)
                        .map(|k| match *o {
                            "+" => s[k].wrapping_add(bv[k]),
                            "*" => s[k].wrapping_mul(bv[k]),
                            "^" => s[k] ^ bv[k],
                            _ => s[k].wrapping_sub(bv[k]),
                        })
                        .collect();
                    t.v[*d] = (r[0] ^ r[1]).wrapping_add(r[2].wrapping_mul(r[3]));
                }
                S::Exchange(..) => unreachable!("exchange at top level only"),
            }
        }
        Flow::Normal
    }
    /// Run a whole work-group (top-level exchanges synchronize it).
    pub fn run_group(ts: &mut [T], body: &[S], cnt: &mut [u32; 6]) {
        for st in body {
            if let S::Exchange(src, dst, m, a) = st {
                let lm: Vec<u32> = ts.iter().map(|t| t.v[*src]).collect();
                for t in ts.iter_mut() {
                    t.v[*dst] ^= lm[((t.lid.wrapping_mul(*m).wrapping_add(*a)) % LS) as usize];
                }
                continue;
            }
            for t in ts.iter_mut().filter(|t| !t.done) {
                if let Flow::Return = exec(t, std::slice::from_ref(st), cnt) {
                    t.done = true;
                }
            }
        }
        for t in ts.iter_mut() {
            if t.out.is_none() {
                t.out = Some(snapshot(t));
            }
        }
    }
}

#[test]
fn opencl_random_kernels_match_cpu_interpreter() {
    if !have_compiler() {
        return;
    }
    use fuzz::*;
    let groups = 2u32;
    let n = (groups * LS) as usize;
    let nw = NU + NF;
    let specials = [
        0u32,
        1,
        0x8000_0000,
        0xffff_ffff,
        f32::NAN.to_bits(),
        f32::INFINITY.to_bits(),
        (-0.0f32).to_bits(),
        0x7f7f_ffff,
    ];
    let rounds: u64 = std::env::var("SIMPIPE_OPENCL_FUZZ").ok().and_then(|v| v.parse().ok()).unwrap_or(6);
    for round in 0..rounds {
        // Several kernels per compilation (clang start-up dominates).
        let mut g = fuzz::Gen { seed: 0x5eed_0000 + round * 7919, returns: false };
        let progs: Vec<Vec<S>> = (0..6)
            .map(|i| {
                g.returns = i % 2 == 1;
                let n = 4 + g.r(6);
                g.stmts(0, false, true, n)
            })
            .collect();
        let src = format!(
            "#pragma OPENCL FP_CONTRACT OFF\n{}",
            progs.iter().enumerate().map(|(i, p)| program(&format!("k{i}"), p)).collect::<String>()
        );
        let mut seed = round as u32 + 1;
        let input: Vec<u32> = (0..n * nw)
            .map(|i| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                match seed % 8 {
                    0 => specials[(seed >> 8) as usize % specials.len()],
                    1 => seed % 50,
                    _ if i % nw >= NU => ((seed % 2000) as f32 / 16.0 - 60.0).to_bits(),
                    _ => seed,
                }
            })
            .collect();
        for (i, p) in progs.iter().enumerate() {
            let name = format!("k{i}");
            let k = match Kernel::from_opencl(&src, Some(&name)) {
                Ok(k) => k,
                Err(e) => panic!("round {round} {name}: {e}\n{}", program(&name, p)),
            };
            // CPU reference.
            let cnt0 = [5u32, 0x10, 7, 0x8000_0000, 3, 0xffff_ff0f];
            let mut cnt = cnt0;
            let mut want = vec![0u32; n * nw];
            for grp in 0..groups {
                let mut ts: Vec<T> = (0..LS)
                    .map(|lid| {
                        let gid = grp * LS + lid;
                        let base = gid as usize * nw;
                        T {
                            v: input[base..base + NU].try_into().unwrap(),
                            f: std::array::from_fn(|k| f32::from_bits(input[base + NU + k])),
                            lid,
                            gid,
                            done: false,
                            out: None,
                        }
                    })
                    .collect();
                run_group(&mut ts, p, &mut cnt);
                for t in &ts {
                    want[t.gid as usize * nw..][..nw].copy_from_slice(t.out.as_ref().unwrap());
                }
            }
            let mut dev = dev();
            let (o, inp, c) = (dev.alloc(4 * (n * nw) as u64), dev.alloc(4 * (n * nw) as u64), dev.alloc(24));
            dev.write_u32s(inp, &input);
            dev.write_u32s(c, &cnt0);
            dev.launch(&k, [groups, 1, 1], [LS, 1, 1], &[o as u32, inp as u32, c as u32])
                .unwrap_or_else(|e| panic!("round {round} {name}: {e}"));
            let got = dev.read_u32s(o, n * nw);
            let same = |a: u32, b: u32, float: bool| {
                a == b
                    || float && {
                        let (x, y) = (f32::from_bits(a), f32::from_bits(b));
                        x.is_nan() && y.is_nan() || x == y
                    }
            };
            for idx in 0..n * nw {
                let float = idx % nw >= NU;
                if !same(got[idx], want[idx], float) {
                    let wi = idx / nw;
                    panic!(
                        "round {round} {name}: work-item {} (input {:#x?}) {}{}: got {:#x} want {:#x}\n{}",
                        wi,
                        &input[wi * nw..wi * nw + nw],
                        if float { "f" } else { "v" },
                        if float { idx % nw - NU } else { idx % nw },
                        got[idx],
                        want[idx],
                        program(&name, p)
                    );
                }
            }
            assert_eq!(
                dev.read_u32s(c, 6),
                cnt.to_vec(),
                "round {round} {name}: atomic counters\n{}",
                program(&name, p)
            );
        }
    }
}

#[test]
fn opencl_phi_cycles_and_register_pressure() {
    if !have_compiler() {
        return;
    }
    // 24 values rotate every iteration (one big parallel-copy cycle on the
    // back edge) while 8 more stay live across the loop.
    let n = 24;
    let decl: String = (0..n).map(|k| format!("uint a{k} = in[gid * {n} + {k}];\n")).collect();
    let rot: String = (0..n - 1).map(|k| format!("a{k} = a{};\n", k + 1)).collect();
    let keep: String = (0..8).map(|k| format!("uint b{k} = a{k} * {} + gid;\n", k + 3)).collect();
    let sum: String = (0..n).map(|k| format!("o[gid * {} + {k}] = a{k};\n", n + 8)).collect();
    let sumb: String = (0..8).map(|k| format!("o[gid * {} + {}] = b{k};\n", n + 8, n + k)).collect();
    let src = format!(
        "__kernel void k(__global uint *o, __global const uint *in) {{\nuint gid = get_global_id(0);\n{decl}{keep}\
         for (uint i = 0; i < (gid & 15u) + 3u; i++) {{\nuint t = a0;\n{rot}a{} = t + i * b{};\n}}\n{sum}{sumb}}}",
        n - 1,
        3
    );
    let k = cl(&src, None);
    let threads = 64usize;
    let input = rnd(threads * n, 17);
    let mut g = dev();
    let (o, i) = (g.alloc((4 * threads * (n + 8)) as u64), g.alloc((4 * threads * n) as u64));
    g.write_u32s(i, &input);
    g.launch(&k, [1, 1, 1], [threads as u32, 1, 1], &[o as u32, i as u32]).unwrap();
    let got = g.read_u32s(o, threads * (n + 8));
    for gid in 0..threads {
        let mut a: Vec<u32> = input[gid * n..][..n].to_vec();
        let b: Vec<u32> = (0..8).map(|k| a[k].wrapping_mul(k as u32 + 3).wrapping_add(gid as u32)).collect();
        for it in 0..(gid as u32 & 15) + 3 {
            let t = a[0];
            a.rotate_left(1);
            a[n - 1] = t.wrapping_add(it.wrapping_mul(b[3]));
        }
        let want: Vec<u32> = a.into_iter().chain(b).collect();
        assert_eq!(got[gid * (n + 8)..][..n + 8], want[..], "work-item {gid}");
    }
}

#[test]
fn opencl_pointer_offsets_structs_and_local_2d() {
    if !have_compiler() {
        return;
    }
    let src = "typedef struct { char c; int i; float f; short s; } rec;
        __kernel void k(__global int *o, __global const int *in, __global const rec *r) {
            int gid = get_global_id(0), lid = get_local_id(0);
            __global const int *q = in + 10;
            __local int t[4][8];
            t[lid / 8][lid % 8] = q[gid - 10] * 3;
            barrier(CLK_LOCAL_MEM_FENCE);
            o[gid * 6 + 0] = t[3 - lid / 8][7 - lid % 8];
            o[gid * 6 + 1] = q[-3] + (q + 5)[-7];
            o[gid * 6 + 2] = r[gid].c;
            o[gid * 6 + 3] = r[gid].i;
            o[gid * 6 + 4] = (int)(r[gid].f * 2.0f);
            o[gid * 6 + 5] = r[gid].s;
        }";
    let k = cl(src, None);
    let n = 32usize;
    let input: Vec<u32> = (0..n as u32).map(|v| v * 7 + 1).collect();
    // struct layout: c@0, i@4, f@8, s@12, size 16
    let mut recs = vec![0u8; 16 * n];
    for g in 0..n {
        let b = &mut recs[16 * g..16 * g + 16];
        b[0] = (g as i8 - 16) as u8;
        b[4..8].copy_from_slice(&(g as i32 * -1000).to_le_bytes());
        b[8..12].copy_from_slice(&(g as f32 + 0.25).to_le_bytes());
        b[12..14].copy_from_slice(&(-(g as i16) * 300).to_le_bytes());
    }
    let mut d = dev();
    let (o, i, r) = (d.alloc(4 * 6 * n as u64), d.alloc(4 * n as u64), d.alloc(16 * n as u64));
    d.write_u32s(i, &input);
    d.write(r, &recs);
    d.launch(&k, [1, 1, 1], [n as u32, 1, 1], &[o as u32, i as u32, r as u32]).unwrap();
    let got = d.read_i32s(o, 6 * n);
    for g in 0..n {
        let mirror = 31 - g;
        let want = [
            input[mirror] as i32 * 3,
            input[7] as i32 + input[8] as i32,
            g as i32 - 16,
            g as i32 * -1000,
            ((g as f32 + 0.25) * 2.0) as i32,
            -(g as i32) * 300,
        ];
        assert_eq!(got[6 * g..6 * g + 6], want, "work-item {g}");
    }
}

#[test]
fn opencl_popcount_clz_ctz_rotate_on_every_width() {
    if !have_compiler() {
        return;
    }
    // 24 results per (value, amount): popcount, clz, ctz, rotate on int,
    // uint, char, uchar, short, ushort (narrow results zero-extended).
    let src = "__kernel void k(__global uint *o, __global const uint *in) {
        uint i = get_global_id(0), x = in[2 * i], n = in[2 * i + 1];
        int sx = (int)x; char c = (char)x; uchar uc = (uchar)x; short s = (short)x; ushort us = (ushort)x;
        o[24 * i + 0] = popcount(sx); o[24 * i + 1] = clz(sx); o[24 * i + 2] = ctz(sx);
        o[24 * i + 3] = rotate(sx, (int)n);
        o[24 * i + 4] = popcount(x); o[24 * i + 5] = clz(x); o[24 * i + 6] = ctz(x); o[24 * i + 7] = rotate(x, n);
        o[24 * i + 8] = (uchar)popcount(c); o[24 * i + 9] = (uchar)clz(c); o[24 * i + 10] = (uchar)ctz(c);
        o[24 * i + 11] = (uchar)rotate(c, (char)n);
        o[24 * i + 12] = popcount(uc); o[24 * i + 13] = clz(uc); o[24 * i + 14] = ctz(uc);
        o[24 * i + 15] = rotate(uc, (uchar)n);
        o[24 * i + 16] = (ushort)popcount(s); o[24 * i + 17] = (ushort)clz(s); o[24 * i + 18] = (ushort)ctz(s);
        o[24 * i + 19] = (ushort)rotate(s, (short)n);
        o[24 * i + 20] = popcount(us); o[24 * i + 21] = clz(us); o[24 * i + 22] = ctz(us);
        o[24 * i + 23] = rotate(us, (ushort)n);
    }";
    let xs = [
        0u32,
        0xffff_ffff,
        0x8000_0000,
        0x8000,
        0x80,
        1,
        0x7f,
        0xff00,
        0x7fff_ffff,
        0x0001_0000,
        0x1234_5678,
        0xdead_beef,
        0x0000_0100,
        0x00f0_0f00,
    ];
    let amounts = [0u32, 1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 0xffff_ffff, 0x8000_0005];
    let mut input = vec![];
    let mut cases = vec![];
    for (k, &x) in xs.iter().enumerate() {
        for j in 0..3 {
            let n = amounts[(k * 5 + j * 3) % amounts.len()];
            input.extend([x, n]);
            cases.push((x, n));
        }
    }
    let got = run1(src, &input, 24 * cases.len(), cases.len() as u32);
    for (i, &(x, n)) in cases.iter().enumerate() {
        let (c, s) = (x as u8, x as u16);
        let want = [
            x.count_ones(),
            x.leading_zeros(),
            x.trailing_zeros(),
            x.rotate_left(n & 31),
            x.count_ones(),
            x.leading_zeros(),
            x.trailing_zeros(),
            x.rotate_left(n & 31),
            c.count_ones(),
            c.leading_zeros(),
            c.trailing_zeros(),
            c.rotate_left(n & 7) as u32,
            c.count_ones(),
            c.leading_zeros(),
            c.trailing_zeros(),
            c.rotate_left(n & 7) as u32,
            s.count_ones(),
            s.leading_zeros(),
            s.trailing_zeros(),
            s.rotate_left(n & 15) as u32,
            s.count_ones(),
            s.leading_zeros(),
            s.trailing_zeros(),
            s.rotate_left(n & 15) as u32,
        ];
        assert_eq!(got[24 * i..24 * i + 24], want, "x = {x:#x}, n = {n:#x}");
    }
    // The bit counts are single instructions; no SWAR sequences remain.
    let dis = cl(src, None).disasm();
    assert!(dis.contains("popcount.b32") && dis.contains("clz.b32") && dis.contains("bitrev.b32"), "{dis}");
    assert!(!dis.contains("0x55555555") && !dis.contains("1431655765"), "{dis}");
}

#[test]
fn opencl_bit_builtins_on_vectors() {
    if !have_compiler() {
        return;
    }
    let src = "__kernel void k(__global uint *o, __global const uint *in) {
        uint x = in[0], n = in[1];
        uint4 v = (uint4)(x, ~x, x << 3, 0u);
        uint4 r = rotate(v, (uint4)(n, n + 1u, 31u, 5u));
        __global uint4 *o4 = (__global uint4 *)o;
        o4[0] = r; o4[1] = clz(v); o4[2] = ctz(v); o4[3] = popcount(v);
        uchar4 c = (uchar4)((uchar)x, (uchar)(x >> 8), 0, 0x80);
        uchar4 cr = rotate(c, (uchar4)(1, 2, 3, (uchar)n));
        uchar4 cz = ctz(c), cl = clz(c);
        o[16] = as_uint(cr); o[17] = as_uint(cz); o[18] = as_uint(cl);
        short2 s = (short2)((short)x, 0);
        short2 sr = rotate(s, (short2)(-1, 4)), sz = ctz(s);
        o[19] = (ushort)sr.x; o[20] = (ushort)sr.y; o[21] = (ushort)sz.x; o[22] = (ushort)sz.y;
    }";
    for (x, n) in [(0x8000_0001u32, 4u32), (0x1234_5600, 33), (0, 0), (0xffff_ffff, 0xffff_fff9)] {
        let got = run1(src, &[x, n], 23, 1);
        let v = [x, !x, x << 3, 0];
        let ra = [n, n.wrapping_add(1), 31, 5];
        let mut want = vec![];
        want.extend((0..4).map(|k| v[k].rotate_left(ra[k] & 31)));
        want.extend(v.iter().map(|e| e.leading_zeros()));
        want.extend(v.iter().map(|e| e.trailing_zeros()));
        want.extend(v.iter().map(|e| e.count_ones()));
        let c = [x as u8, (x >> 8) as u8, 0, 0x80];
        let cra = [1u32, 2, 3, n & 0xff];
        let pack = |f: &dyn Fn(usize) -> u8| u32::from_le_bytes([f(0), f(1), f(2), f(3)]);
        want.push(pack(&|k| c[k].rotate_left(cra[k] & 7)));
        want.push(pack(&|k| c[k].trailing_zeros() as u8));
        want.push(pack(&|k| c[k].leading_zeros() as u8));
        let s = [x as u16, 0];
        want.push(s[0].rotate_left(15) as u32);
        want.push(s[1].rotate_left(4) as u32);
        want.push(s[0].trailing_zeros());
        want.push(16);
        assert_eq!(got, want, "x = {x:#x}, n = {n:#x}");
    }
}

/// Every sub-group function of the test kernel `sg`, per work-item.
const SG_FIELDS: usize = 52;

const SG_SRC: &str = "
#define SGT(T, v, base) \\
    o[base + 0] = as_uint(sub_group_reduce_add(v)); o[base + 1] = as_uint(sub_group_reduce_min(v)); \\
    o[base + 2] = as_uint(sub_group_reduce_max(v)); \\
    o[base + 3] = as_uint(sub_group_scan_inclusive_add(v)); o[base + 4] = as_uint(sub_group_scan_inclusive_min(v)); \\
    o[base + 5] = as_uint(sub_group_scan_inclusive_max(v)); \\
    o[base + 6] = as_uint(sub_group_scan_exclusive_add(v)); o[base + 7] = as_uint(sub_group_scan_exclusive_min(v)); \\
    o[base + 8] = as_uint(sub_group_scan_exclusive_max(v)); \\
    o[base + 9] = as_uint(sub_group_broadcast(v, b % size)); \\
    o[base + 10] = as_uint(sub_group_shuffle(v, (lane * 3u + 1u) % size)); \\
    o[base + 11] = as_uint(sub_group_shuffle_xor(v, 5u)); \\
    o[base + 12] = as_uint(sub_group_shuffle_up(v, 3u)); \\
    o[base + 13] = as_uint(sub_group_shuffle_down(v, 2u));

__kernel void sg(__global uint *out, __global const uint *in, uint b) {
    uint wg = get_local_size(0) * get_local_size(1) * get_local_size(2);
    uint l = get_local_id(0) + get_local_size(0) * (get_local_id(1) + get_local_size(1) * get_local_id(2));
    uint g = get_group_id(0) * wg + l;
    __global uint *o = out + 52 * g;
    uint size = get_sub_group_size(), lane = get_sub_group_local_id();
    o[0] = size; o[1] = get_max_sub_group_size(); o[2] = get_num_sub_groups(); o[3] = get_sub_group_id();
    o[4] = lane;
    uint u = in[g];
    int i = (int)u;
    float f = (float)(int)(u % 200001u) / 7.0f - 1000.0f;
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    SGT(int, i, 5)
    SGT(uint, u, 19)
    SGT(float, f, 33)
    o[47] = sub_group_any((int)(u % 5u == 0u)); o[48] = sub_group_all((int)(u % 5u != 0u));
    o[49] = sub_group_any(i & (int)b); o[50] = sub_group_all(1) + 2 * sub_group_any(0);
    o[51] = sub_group_all(lane < size);
}";

/// Reference results of `SG_SRC` for one work-group of `n` work-items
/// (values `v`, linear order) and sub-group size `ws`.
fn sg_reference(v: &[u32], ws: usize, b: u32) -> Vec<u32> {
    let n = v.len();
    let ff = |u: u32| (u % 200_001) as i32 as f32 / 7.0 - 1000.0;
    let mut out = vec![0u32; SG_FIELDS * n];
    for l in 0..n {
        let (sg, lane) = (l / ws, l % ws);
        let first = sg * ws;
        let size = ws.min(n - first);
        let mem = &v[first..first + size];
        let o = &mut out[SG_FIELDS * l..SG_FIELDS * (l + 1)];
        o[0] = size as u32;
        o[1] = ws.min(n) as u32;
        o[2] = n.div_ceil(ws) as u32;
        o[3] = sg as u32;
        o[4] = lane as u32;
        // Shuffles: an out-of-range source lane gives the caller's value.
        let src = |s: i64| if (0..size as i64).contains(&s) { s as usize } else { lane };
        let sources = [
            (b as usize) % size,
            (lane * 3 + 1) % size,
            src((lane ^ 5) as i64),
            src(lane as i64 - 3),
            src(lane as i64 + 2),
        ];
        // Integer collectives (as signed and unsigned) and float ones, in
        // lane order.
        let ints = |base: usize, o: &mut [u32], signed: bool| {
            let key = |x: u32| if signed { (x as i32 as i64, x) } else { (x as i64, x) };
            let min = |a: u32, c: u32| if key(c).0 < key(a).0 { c } else { a };
            let max = |a: u32, c: u32| if key(c).0 > key(a).0 { c } else { a };
            let (imin, imax) = if signed { (i32::MAX as u32, i32::MIN as u32) } else { (u32::MAX, 0) };
            o[base] = mem.iter().fold(0u32, |a, &x| a.wrapping_add(x));
            o[base + 1] = mem.iter().fold(imin, |a, &x| min(a, x));
            o[base + 2] = mem.iter().fold(imax, |a, &x| max(a, x));
            let pre = &mem[..lane];
            o[base + 6] = pre.iter().fold(0u32, |a, &x| a.wrapping_add(x));
            o[base + 7] = pre.iter().fold(imin, |a, &x| min(a, x));
            o[base + 8] = pre.iter().fold(imax, |a, &x| max(a, x));
            o[base + 3] = o[base + 6].wrapping_add(mem[lane]);
            o[base + 4] = min(o[base + 7], mem[lane]);
            o[base + 5] = max(o[base + 8], mem[lane]);
        };
        ints(5, o, true);
        ints(19, o, false);
        let fm: Vec<f32> = mem.iter().map(|&x| ff(x)).collect();
        let fold = |s: &[f32], op: &dyn Fn(f32, f32) -> f32| s[1..].iter().fold(s[0], |a, &x| op(a, x));
        let add = |a: f32, x: f32| a + x;
        let fmin = |a: f32, x: f32| a.min(x);
        let fmax = |a: f32, x: f32| a.max(x);
        let inc = &fm[..=lane];
        o[33] = fold(&fm, &add).to_bits();
        o[34] = fold(&fm, &fmin).to_bits();
        o[35] = fold(&fm, &fmax).to_bits();
        o[36] = fold(inc, &add).to_bits();
        o[37] = fold(inc, &fmin).to_bits();
        o[38] = fold(inc, &fmax).to_bits();
        let ex = |id: f32, op: &dyn Fn(f32, f32) -> f32| if lane == 0 { id } else { fold(&fm[..lane], op) };
        o[39] = ex(0.0, &add).to_bits();
        o[40] = ex(f32::INFINITY, &fmin).to_bits();
        o[41] = ex(f32::NEG_INFINITY, &fmax).to_bits();
        for (k, &s) in sources.iter().enumerate() {
            o[14 + k] = mem[s];
            o[28 + k] = mem[s];
            o[42 + k] = fm[s].to_bits();
        }
        o[47] = mem.iter().any(|x| x % 5 == 0) as u32;
        o[48] = mem.iter().all(|x| x % 5 != 0) as u32;
        o[49] = mem.iter().any(|x| x & b != 0) as u32;
        o[50] = 1;
        o[51] = 1;
    }
    out
}

/// Run `SG_SRC` on `groups` work-groups of shape `block` and compare every
/// result with the reference.
fn sg_check(cfg: &GpuConfig, k: &Kernel, groups: u32, block: [u32; 3]) {
    let wg = (block[0] * block[1] * block[2]) as usize;
    let n = wg * groups as usize;
    let ws = cfg.warp_size as usize;
    // Small values so some lanes are multiples of 5 and some are not.
    let input: Vec<u32> =
        rnd(n, 99 + n as u32).iter().enumerate().map(|(i, v)| if i % 3 == 0 { v % 40 } else { *v }).collect();
    let b = 0x40u32 | 6;
    let mut g = Gpu::new(cfg.clone()).unwrap();
    let (po, pi) = (g.alloc((4 * SG_FIELDS * n) as u64), g.alloc(4 * n as u64));
    g.write_u32s(pi, &input);
    g.launch(k, [groups, 1, 1], block, &[po as u32, pi as u32, b]).unwrap();
    let got = g.read_u32s(po, SG_FIELDS * n);
    for grp in 0..groups as usize {
        let want = sg_reference(&input[grp * wg..(grp + 1) * wg], ws, b);
        for l in 0..wg {
            let at = SG_FIELDS * (grp * wg + l);
            for f in 0..SG_FIELDS {
                assert_eq!(
                    got[at + f],
                    want[SG_FIELDS * l + f],
                    "{:?} SG size {ws}, block {block:?}, group {grp}, work-item {l}, field {f}",
                    cfg.exec_model
                );
            }
        }
    }
}

#[test]
fn opencl_sub_group_functions_match_reference() {
    if !have_compiler() {
        return;
    }
    let k = cl(SG_SRC, None);
    let dis = k.disasm();
    for m in [
        "sgreduce.add",
        "sgscan.excl.min",
        "sgshuffle.idx",
        "sgshuffle.xor",
        "sgshuffle.up",
        "sgshuffle.down",
        "sgvote.all",
    ] {
        assert!(dis.contains(m), "{m} missing:\n{dis}");
    }
    let mut c8 = config::preset("edu-small").unwrap();
    c8.warp_size = 8;
    for cfg in [config::preset("edu-small").unwrap(), c8] {
        // Full sub-groups, a partial last sub-group, 2-D and 3-D work-groups
        // (both with partial sub-groups for SG size 8 and 32).
        for block in [[64, 1, 1], [45, 1, 1], [6, 5, 1], [7, 3, 2], [3, 1, 1]] {
            sg_check(&cfg, &k, 2, block);
        }
    }
}

#[test]
fn opencl_sub_group_functions_under_its_and_mimd() {
    if !have_compiler() {
        return;
    }
    let k = cl(SG_SRC, None);
    for model in [ExecModel::Its, ExecModel::Mimd] {
        for ws in [32, 8] {
            let mut c = config::preset("edu-small").unwrap();
            c.exec_model = model;
            c.warp_size = ws;
            for block in [[64, 1, 1], [45, 1, 1], [6, 5, 1]] {
                sg_check(&c, &k, 2, block);
            }
        }
    }
}

#[test]
fn opencl_sub_group_barrier_orders_local_memory() {
    if !have_compiler() {
        return;
    }
    // Each work-item reads the value its sub-group neighbour wrote to local
    // memory before the sub-group barrier. Under MIMD the threads of a
    // sub-group run independently, so the barrier must make them wait.
    let src = "__kernel void k(__global uint *o, __global const uint *in) {
        __local uint t[128];
        uint l = get_local_id(0), lane = get_sub_group_local_id(), size = get_sub_group_size();
        uint v = in[l], m = (v & 7u) * 4u;
        for (uint j = 0; j < m; j++) v = v * 3u + j;
        t[l] = v;
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        o[l] = t[l - lane + (lane + 1u) % size];
        sub_group_barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);
    }";
    let k = cl(src, None);
    assert_eq!(k.disasm().matches("fence").count(), 1, "{}", k.disasm());
    let n = 100usize;
    let input = rnd(n, 5);
    let vals: Vec<u32> = input
        .iter()
        .map(|&x| {
            let mut v = x;
            for j in 0..(x & 7) * 4 {
                v = v.wrapping_mul(3).wrapping_add(j);
            }
            v
        })
        .collect();
    for model in [ExecModel::Simt, ExecModel::Its, ExecModel::Mimd] {
        for ws in [32usize, 8] {
            let mut c = config::preset("edu-small").unwrap();
            c.exec_model = model;
            c.warp_size = ws as u32;
            let mut g = Gpu::new(c).unwrap();
            let (po, pi) = (g.alloc(4 * n as u64), g.alloc(4 * n as u64));
            g.write_u32s(pi, &input);
            g.launch(&k, [1, 1, 1], [n as u32, 1, 1], &[po as u32, pi as u32]).unwrap();
            let got = g.read_u32s(po, n);
            for (l, v) in got.iter().enumerate() {
                let (first, lane) = (l - l % ws, l % ws);
                let size = ws.min(n - first);
                assert_eq!(*v, vals[first + (lane + 1) % size], "{model:?} SG size {ws}, work-item {l}");
            }
        }
    }
}

#[test]
fn opencl_sub_group_functions_reject_64_bit_values() {
    if !have_compiler() {
        return;
    }
    let e = Kernel::from_opencl(
        "__kernel void k(__global uint *o) { o[0] = sub_group_reduce_add(get_local_id(0)); }",
        None,
    )
    .unwrap_err()
    .to_string();
    assert!(e.contains("sub-group functions on `long`"), "{e}");
}

#[test]
fn opencl_spirv_group_instructions_written_directly() {
    if !have_compiler() {
        return;
    }
    // clang's SPIR-V backend turns `__spirv_*` calls into the instructions
    // other SPIR-V producers write: a control barrier at sub-group scope is
    // a sub-group barrier (a global-memory semantics bit adds a fence), at
    // work-group scope `barrier.wait`.
    let src = "void __attribute__((overloadable)) __spirv_ControlBarrier(int, int, int);
        __kernel void k(__global uint *o, __global const uint *in) {
            __local uint t[64];
            uint l = get_local_id(0);
            t[l] = in[l] * 7u;
            __spirv_ControlBarrier(3, 3, 0x100);
            uint a = t[l ^ 1u];
            __spirv_ControlBarrier(3, 3, 0x200 | 0x100);
            __spirv_ControlBarrier(2, 2, 0x100);
            o[l] = a + t[63u - l];
        }";
    let k = cl(src, None);
    let dis = k.disasm();
    assert_eq!(dis.matches("sgvote.any").count(), 2, "{dis}");
    assert_eq!(dis.matches("fence").count(), 1, "{dis}");
    assert_eq!(dis.matches("barrier.wait").count(), 1, "{dis}");
    let input = rnd(64, 11);
    for model in [ExecModel::Simt, ExecModel::Mimd] {
        let mut c = config::preset("edu-small").unwrap();
        c.exec_model = model;
        c.warp_size = 8;
        let mut g = Gpu::new(c).unwrap();
        let (po, pi) = (g.alloc(256), g.alloc(256));
        g.write_u32s(pi, &input);
        g.launch(&k, [1, 1, 1], [64, 1, 1], &[po as u32, pi as u32]).unwrap();
        let got = g.read_u32s(po, 64);
        for l in 0..64 {
            let want = input[l ^ 1].wrapping_mul(7).wrapping_add(input[63 - l].wrapping_mul(7));
            assert_eq!(got[l], want, "{model:?} work-item {l}");
        }
    }
    // Work-group scope is a WG collective; clustered reductions are
    // rejected clearly.
    let decl = "int __attribute__((overloadable)) __spirv_GroupIAdd(int, int, int);";
    let k = cl(&format!("{decl} __kernel void k(__global int *o) {{ o[0] = __spirv_GroupIAdd(2, 0, o[1]); }}"), None);
    assert!(k.disasm().contains("wgreduce.add.u32"), "{}", k.disasm());
    let e = Kernel::from_opencl(
        &format!("{decl} __kernel void k(__global int *o) {{ o[0] = __spirv_GroupIAdd(2, 3, o[1]); }}"),
        None,
    )
    .unwrap_err()
    .to_string();
    assert!(e.contains("work-group operation 3 is not supported"), "{e}");
    let e = Kernel::from_opencl(
        &format!("{decl} __kernel void k(__global int *o) {{ o[0] = __spirv_GroupIAdd(3, 3, o[1]); }}"),
        None,
    )
    .unwrap_err()
    .to_string();
    assert!(e.contains("clustered"), "{e}");
}

#[test]
fn opencl_sub_group_guide_example() {
    if !have_compiler() {
        return;
    }
    // The example of docs/guide/src/opencl.md.
    let src = "__kernel void wg_sum(__global const float *in, __global float *out) {
        __local float part[64];
        float s = sub_group_reduce_add(in[get_global_id(0)]);
        if (get_sub_group_local_id() == 0)
            part[get_sub_group_id()] = s;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (get_local_id(0) == 0) {
            float t = 0.0f;
            for (uint i = 0; i < get_num_sub_groups(); i++)
                t += part[i];
            out[get_group_id(0)] = t;
        }
    }";
    let k = cl(src, None);
    let (groups, wg) = (3usize, 200usize);
    let input: Vec<f32> = rnd(groups * wg, 3).iter().map(|v| (v % 1000) as f32 * 0.125).collect();
    for ws in [32usize, 8] {
        let mut c = config::preset("edu-small").unwrap();
        c.warp_size = ws as u32;
        let mut g = Gpu::new(c).unwrap();
        let (pi, po) = (g.alloc(4 * input.len() as u64), g.alloc(4 * groups as u64));
        g.write_f32s(pi, &input);
        g.launch(&k, [groups as u32, 1, 1], [wg as u32, 1, 1], &[pi as u32, po as u32]).unwrap();
        let got = g.read_f32s(po, groups);
        for (grp, out) in got.iter().enumerate() {
            let x = &input[grp * wg..(grp + 1) * wg];
            let want = x.chunks(ws).map(|c| c[1..].iter().fold(c[0], |a, &v| a + v)).fold(0.0f32, |a, s| a + s);
            assert_eq!(out.to_bits(), want.to_bits(), "SG size {ws}, group {grp}");
        }
    }
}

/// An early `return` inside a loop with per-work-item trip counts, then a
/// WG barrier: the work-items that stay reconverge and reach the barrier
/// together, under every execution model.
#[test]
fn early_return_in_a_loop_then_barrier() {
    if !have_compiler() {
        return;
    }
    let k = cl(
        "__kernel void loop_return(__global const int *in, __global int *out) {
            __local int tmp[64];
            int lid = get_local_id(0);
            int acc = 0;
            for (int k = 0; k < (lid & 3); k++) {
                int v = in[k * 64 + lid];
                if (v < 0)
                    return;
                acc += v;
            }
            tmp[lid] = lid + acc * 0;
            barrier(CLK_LOCAL_MEM_FENCE);
            out[lid] = tmp[(lid + 33) & 63];
        }",
        None,
    );
    for model in [ExecModel::Simt, ExecModel::Its, ExecModel::Mimd] {
        let mut cfg = config::preset("edu-small").unwrap();
        cfg.exec_model = model;
        let mut g = Gpu::new(cfg).unwrap();
        let (inp, out) = (g.alloc(4 * 256), g.alloc(4 * 64));
        g.write_u32s(inp, &[1; 256]);
        g.launch(&k, [1, 1, 1], [64, 1, 1], &[inp as u32, out as u32]).unwrap();
        let want: Vec<u32> = (0..64).map(|t| (t + 33) % 64).collect();
        assert_eq!(g.read_u32s(out, 64), want, "{model:?}");
    }
}

/// Edge values and random words, for the integer built-in tests.
fn int_inputs(n: usize, seed: u32) -> Vec<u32> {
    let mut v = vec![0, 1, 2, 0x7f, 0x80, 0xff, 0x100, 0x7fff, 0x8000, 0xffff, 0x1_0000, 0x7fff_ffff, 0x8000_0000];
    v.extend([0x8000_0001, 0xffff_ffff, 0xffff_fffe, 0xffff_ff80, 0xffff_ff7f, 0xffff_8000, 0xffff_7fff, 0x1234_5678]);
    v.extend(rnd(n - v.len(), seed));
    v
}

/// The C type of an integer test value, its width and signedness.
const ITYPES: [(&str, u32, bool); 6] = [
    ("char", 8, true),
    ("uchar", 8, false),
    ("short", 16, true),
    ("ushort", 16, false),
    ("int", 32, true),
    ("uint", 32, false),
];

/// The value of the low `w` bits of `x`, sign- or zero-extended.
fn ext(x: u32, w: u32, signed: bool) -> i64 {
    let m = if w == 32 { u32::MAX } else { (1 << w) - 1 };
    let v = x & m;
    if signed && w < 32 && v >> (w - 1) == 1 {
        v as i64 - (1i64 << w)
    } else if signed && w == 32 {
        v as i32 as i64
    } else {
        v as i64
    }
}

fn range(w: u32, signed: bool) -> (i64, i64) {
    if signed {
        (-(1i64 << (w - 1)), (1i64 << (w - 1)) - 1)
    } else {
        (0, (1i64 << w) - 1)
    }
}

/// `convert_D_sat(S)` between every pair of 8- to 32-bit integer types,
/// scalar and in vectors, and from and to 64-bit values, against the exact
/// clamped value. (clang's SPIR-V backend loses the source signedness of
/// these conversions; they used to be rejected.)
#[test]
fn opencl_saturating_integer_conversions_are_exact() {
    if !have_compiler() {
        return;
    }
    let mut body = String::new();
    let mut k = 0;
    for (d, _, _) in ITYPES {
        for (s, _, _) in ITYPES {
            body.push_str(&format!("r[{k}] = (uint)convert_{d}_sat(({s})a);\n"));
            k += 1;
        }
    }
    // Vectors, and 64-bit sources and destinations.
    body.push_str(&format!(
        "char4 v = convert_char4_sat((int4)((int)a, ~(int)a, (int)b, (int)(a ^ b)));
        r[{k}] = as_uint(v);
        ushort2 u = convert_ushort2_sat((uint2)(a, b));
        r[{}] = (uint)u.x | ((uint)u.y << 16);
        long l = (long)(int)a * 3L;
        r[{}] = (uint)convert_int_sat(l); r[{}] = convert_uint_sat(l);
        r[{}] = (uint)(convert_long_sat(a) >> 1); r[{}] = (uint)(convert_ulong_sat((int)a) >> 1);\n",
        k + 1,
        k + 2,
        k + 3,
        k + 4,
        k + 5
    ));
    let per = k + 6;
    let src = format!(
        "__kernel void k(__global uint *o, __global const uint *in) {{
        uint i = get_global_id(0); uint a = in[2 * i], b = in[2 * i + 1];
        __global uint *r = o + {per} * i;
        {body} }}"
    );
    let inp = int_inputs(2 * 64, 5);
    let n = inp.len() / 2;
    let got = run1(&src, &inp, per * n, n as u32);
    let sat = |v: i64, w: u32, s: bool| {
        let (lo, hi) = range(w, s);
        v.clamp(lo, hi)
    };
    for i in 0..n {
        let (a, b) = (inp[2 * i], inp[2 * i + 1]);
        let mut want = vec![];
        for (_, dw, ds) in ITYPES {
            for (_, sw, ss) in ITYPES {
                // The result widened to uint as C does: from its own type.
                want.push(sat(ext(a, sw, ss), dw, ds) as u32);
            }
        }
        let c = |v: i64| sat(v, 8, true) as u8 as u32;
        let sa = a as i32 as i64;
        want.push(c(sa) | c(!sa) << 8 | c(b as i32 as i64) << 16 | c((a ^ b) as i32 as i64) << 24);
        want.push(sat(a as i64, 16, false) as u32 | (sat(b as i64, 16, false) as u32) << 16);
        let l = sa * 3;
        want.push(l.clamp(i32::MIN as i64, i32::MAX as i64) as u32);
        want.push(l.clamp(0, u32::MAX as i64) as u32);
        want.push((a as i64 >> 1) as u32);
        want.push(((sa.max(0) as u64) >> 1) as u32);
        assert_eq!(&got[per * i..per * (i + 1)], &want[..], "a={a:#x} b={b:#x}");
    }
}

/// `add_sat`, `sub_sat`, `hadd`, `rhadd`, `mad_sat` and `upsample` on every
/// 8- to 32-bit integer type, against exact arithmetic. (They used to be
/// rejected as unsupported built-ins.)
#[test]
fn opencl_saturating_and_halving_integer_builtins() {
    if !have_compiler() {
        return;
    }
    let mut body = String::new();
    let mut k = 0;
    for (t, _, _) in ITYPES {
        for f in ["add_sat(x, y)", "sub_sat(x, y)", "hadd(x, y)", "rhadd(x, y)", "mad_sat(x, y, z)"] {
            body.push_str(&format!("{{ {t} x = ({t})a, y = ({t})b, z = ({t})c; r[{k}] = (uint){f}; }}\n"));
            k += 1;
        }
    }
    body.push_str(&format!(
        "r[{k}] = (uint)(int)upsample((char)a, (uchar)b); r[{}] = (uint)upsample((ushort)a, (ushort)b);
        long u = upsample((int)a, b); r[{}] = (uint)u; r[{}] = (uint)(u >> 32);
        r[{}] = (uint)(upsample(a, b) >> 16);\n",
        k + 1,
        k + 2,
        k + 3,
        k + 4
    ));
    let per = k + 5;
    let src = format!(
        "__kernel void k(__global uint *o, __global const uint *in) {{
        uint i = get_global_id(0); uint a = in[3 * i], b = in[3 * i + 1], c = in[3 * i + 2];
        __global uint *r = o + {per} * i;
        {body} }}"
    );
    let mut inp = int_inputs(3 * 64, 9);
    inp.extend(int_inputs(21, 1).iter().rev());
    inp.truncate(inp.len() / 3 * 3);
    let n = inp.len() / 3;
    let got = run1(&src, &inp, per * n, n as u32);
    for i in 0..n {
        let (a, b, c) = (inp[3 * i], inp[3 * i + 1], inp[3 * i + 2]);
        let mut want = vec![];
        for (_, w, s) in ITYPES {
            let (x, y, z) = (ext(a, w, s), ext(b, w, s), ext(c, w, s));
            let (lo, hi) = range(w, s);
            // As the result's type widened to uint.
            let wrap = |v: i64| ext(v as u32, w, s) as u32;
            want.push(wrap((x + y).clamp(lo, hi)));
            want.push(wrap((x - y).clamp(lo, hi)));
            want.push(wrap((x + y) >> 1));
            want.push(wrap((x + y + 1) >> 1));
            want.push(wrap((x as i128 * y as i128 + z as i128).clamp(lo as i128, hi as i128) as i64));
        }
        want.push(((a as u8 as i8 as i32) << 8 | b as u8 as i32) as i16 as i32 as u32);
        want.push((a & 0xffff) << 16 | (b & 0xffff));
        let u = ((a as i32 as i64) << 32) | b as i64;
        want.push(u as u32);
        want.push((u >> 32) as u32);
        want.push(((((a as u64) << 32) | b as u64) >> 16) as u32);
        assert_eq!(&got[per * i..per * (i + 1)], &want[..], "a={a:#x} b={b:#x} c={c:#x}");
    }
}

/// `select` and `bitselect` on scalars and vectors; `isinf`, `isfinite`,
/// `isnan`, `isnormal` and `signbit` (1 or 0 on scalars, -1 or 0 per
/// component on vectors); `fdim`, `step`, `sign` and `ldexp`, bit-exact
/// against the host. (They used to be rejected.)
#[test]
fn opencl_select_float_classification_and_float_builtins() {
    if !have_compiler() {
        return;
    }
    let src = "__kernel void k(__global uint *o, __global const uint *in) {
        uint i = get_global_id(0);
        uint a = in[2 * i], b = in[2 * i + 1];
        float x = as_float(a), y = as_float(b);
        int sa = (int)a, sb = (int)b;
        __global uint *r = o + 20 * i;
        r[0] = (uint)select(sa, sb, sa < sb);
        r[1] = select(a, b, (uint)(a & 0x100));
        r[2] = as_uint(select(x, y, (int)(b >> 31)));
        int4 m = select((int4)(sa, sb, 1, 2), (int4)(sb, sa, 3, 4), (int4)(sa, sb, 0, -1));
        r[3] = (uint)(m.x ^ (m.y * 3) ^ (m.z * 5) ^ (m.w * 7));
        r[4] = bitselect(a, b, a ^ 0x0f0f0f0fu);
        r[5] = as_uint(bitselect(x, y, as_float(0x807fffffu)));
        r[6] = isinf(x) | isfinite(x) << 1 | isnan(x) << 2 | isnormal(x) << 3 | signbit(x) << 4;
        int4 c = isinf((float4)(x, y, x, y)) & (int4)(1, 2, 4, 8);
        int4 d = signbit((float4)(x, y, -x, -y)) & (int4)(1, 2, 4, 8);
        r[7] = (uint)(c.x | c.y | c.z | c.w) | (uint)(d.x | d.y | d.z | d.w) << 4;
        r[8] = as_uint(fdim(x, y));
        r[9] = as_uint(step(x, y));
        r[10] = as_uint(sign(x));
        r[11] = as_uint(ldexp(x, sb % 300));
        r[12] = as_uint(ldexp(y, -(int)(a & 255)));
        float4 l = ldexp((float4)(x, y, x, y), (int4)(1, -1, 127, -149));
        r[13] = as_uint(l.x); r[14] = as_uint(l.y); r[15] = as_uint(l.z); r[16] = as_uint(l.w);
        r[17] = as_uint(sign((float4)(y, x, y, x)).x);
        r[18] = as_uint(fdim((float2)(x, y), (float2)(y, x)).y);
        r[19] = as_uint(step(0.5f, x));
    }";
    let fl: Vec<f32> = vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        1.5,
        -2.5,
        3e9,
        -3e9,
        1e30,
        -1e30,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -f32::NAN,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        1e-40,
        -1e-40,
        f32::MAX,
        -f32::MAX,
        1e-45,
        0.1,
        7.25,
    ];
    let mut inp: Vec<u32> = vec![];
    for (j, x) in fl.iter().enumerate() {
        inp.push(x.to_bits());
        inp.push(fl[(j * 7 + 3) % fl.len()].to_bits());
    }
    inp.extend(int_inputs(2 * 40, 3).into_iter().take(2 * 40));
    let n = inp.len() / 2;
    let got = run1(src, &inp, 20 * n, n as u32);
    // NaN results compare as NaN, whatever their payload.
    let same = |g: u32, w: f32| if w.is_nan() { f32::from_bits(g).is_nan() } else { g == w.to_bits() };
    let fdim = |x: f32, y: f32| {
        if x.is_nan() || y.is_nan() {
            f32::NAN
        } else if x > y {
            x - y
        } else {
            0.0
        }
    };
    let step = |e: f32, x: f32| if x < e { 0.0f32 } else { 1.0 };
    let sign = |x: f32| {
        if x.is_nan() {
            0.0
        } else if x > 0.0 {
            1.0
        } else if x < 0.0 {
            -1.0
        } else {
            x
        }
    };
    let ldexp = |x: f32, k: i32| (x as f64 * 2f64.powi(k)) as f32;
    for i in 0..n {
        let (a, b) = (inp[2 * i], inp[2 * i + 1]);
        let (x, y) = (f32::from_bits(a), f32::from_bits(b));
        let (sa, sb) = (a as i32, b as i32);
        let msb = |v: i32| v < 0;
        let m = [if msb(sa) { sb } else { sa }, if msb(sb) { sa } else { sb }, 1, if msb(-1) { 4 } else { 2 }];
        let class = |x: f32| {
            x.is_infinite() as u32
                | (x.is_finite() as u32) << 1
                | (x.is_nan() as u32) << 2
                | (x.is_normal() as u32) << 3
                | (x.is_sign_negative() as u32) << 4
        };
        let inf = (x.is_infinite() as u32) | (y.is_infinite() as u32) << 1 | (x.is_infinite() as u32) << 2;
        let inf = inf | (y.is_infinite() as u32) << 3;
        let sg = |v: f32| v.is_sign_negative() as u32;
        let sgn = sg(x) | sg(y) << 1 | sg(-x) << 2 | sg(-y) << 3;
        let r = &got[20 * i..20 * i + 20];
        let ctx = format!("x={x:e} ({a:#x}) y={y:e} ({b:#x})");
        assert_eq!(r[0], if sa < sb { sb } else { sa } as u32, "{ctx}");
        assert_eq!(r[1], if a & 0x100 != 0 { b } else { a }, "{ctx}");
        assert_eq!(r[2], if b >> 31 != 0 { b } else { a }, "{ctx}");
        assert_eq!(r[3], (m[0] ^ m[1].wrapping_mul(3) ^ (m[2] * 5) ^ (m[3] * 7)) as u32, "{ctx}");
        let c = a ^ 0x0f0f_0f0f;
        assert_eq!(r[4], (a & !c) | (b & c), "{ctx}");
        assert_eq!(r[5], (a & !0x807f_ffff) | (b & 0x807f_ffff), "{ctx}");
        assert_eq!(r[6], class(x), "{ctx}");
        assert_eq!(r[7], inf | sgn << 4, "{ctx}");
        assert!(same(r[8], fdim(x, y)), "fdim {ctx}: {:#x}", r[8]);
        assert!(same(r[9], step(x, y)), "step {ctx}: {:#x}", r[9]);
        assert!(same(r[10], sign(x)), "sign {ctx}: {:#x}", r[10]);
        assert!(same(r[11], ldexp(x, sb % 300)), "ldexp {ctx} k={}: {:#x}", sb % 300, r[11]);
        assert!(same(r[12], ldexp(y, -((a & 255) as i32))), "ldexp {ctx}: {:#x}", r[12]);
        for (j, k) in [1, -1, 127, -149].into_iter().enumerate() {
            let v = if j % 2 == 0 { x } else { y };
            assert!(same(r[13 + j], ldexp(v, k)), "ldexp {ctx} k={k}: {:#x}", r[13 + j]);
        }
        assert!(same(r[17], sign(y)), "{ctx}");
        assert!(same(r[18], fdim(y, x)), "{ctx}");
        assert!(same(r[19], step(0.5, x)), "{ctx}");
    }
}

/// `get_work_dim`: the highest dimension with more than one work-item (it
/// used to be rejected as "SPIR-V BuiltIn 30").
#[test]
fn opencl_work_dim() {
    if !have_compiler() {
        return;
    }
    let k = cl(
        "__kernel void k(__global uint *o) {
        size_t l = (get_global_id(2) * get_global_size(1) + get_global_id(1)) * get_global_size(0) + get_global_id(0);
        o[l] = get_work_dim() * 100000 + (uint)l + get_global_offset(0); }",
        None,
    );
    for (grid, block, dim) in [([2, 1, 1], [8, 1, 1], 1), ([2, 3, 1], [4, 2, 1], 2), ([1, 2, 2], [2, 1, 3], 3)] {
        let mut g = dev();
        let n: u32 = grid.iter().zip(&block).map(|(g, b)| g * b).product();
        let o = g.alloc(4 * n as u64);
        g.launch(&k, grid, block, &[o as u32]).unwrap();
        let want: Vec<u32> = (0..n).map(|l| dim * 100000 + l).collect();
        assert_eq!(g.read_u32s(o, n as usize), want, "grid {grid:?} block {block:?}");
    }
}

/// clang turns a `switch` that picks constants into a lookup in a
/// program-scope constant array; loads from it select among its values.
/// (Such kernels used to be rejected.)
#[test]
fn opencl_switch_lookup_tables() {
    if !have_compiler() {
        return;
    }
    let src = "__kernel void k(__global uint *o, __global const uint *in) {
        uint i = get_global_id(0); uint a = in[i];
        uint r; switch (a & 7) { case 0: r = 11; break; case 1: r = 22; break; case 2: r = 33; break;
            case 5: r = 55; break; default: r = 77; }
        float f; switch ((a >> 3) & 3) { case 0: f = 0.5f; break; case 1: f = -1.25f; break; case 2: f = 3.0f; break;
            default: f = 1e10f; }
        uchar c; switch ((a >> 5) & 7) { case 0: c = 200; break; case 1: c = 3; break; case 2: c = 7; break;
            case 3: c = 90; break; case 4: c = 1; break; default: c = 255; }
        o[3 * i] = r; o[3 * i + 1] = as_uint(f); o[3 * i + 2] = c; }";
    let simt = opencl::to_simt(src, None).unwrap();
    assert!(!simt.contains("ld.global.u32 r") || simt.matches("ld.global").count() == 1, "{simt}");
    let inp: Vec<u32> = (0..256).collect();
    let got = run1(src, &inp, 3 * 256, 256);
    for (i, &a) in inp.iter().enumerate() {
        let r = match a & 7 {
            0 => 11,
            1 => 22,
            2 => 33,
            5 => 55,
            _ => 77,
        };
        let f: f32 = match (a >> 3) & 3 {
            0 => 0.5,
            1 => -1.25,
            2 => 3.0,
            _ => 1e10,
        };
        let c = match (a >> 5) & 7 {
            0 => 200,
            1 => 3,
            2 => 7,
            3 => 90,
            4 => 1,
            _ => 255,
        };
        assert_eq!(&got[3 * i..3 * i + 3], &[r, f.to_bits(), c], "a={a}");
    }
}

/// `long` sums, differences and negations of `int` and `uint` values cast
/// to 64 bits are exact, also where the result needs 33 bits; they used to
/// be computed in 32 bits.
#[test]
fn opencl_64_bit_sums_of_extended_values_are_exact() {
    if !have_compiler() {
        return;
    }
    let src = "__kernel void k(__global uint *o, __global const uint *in) {
        uint i = get_global_id(0); uint a = in[2 * i], b = in[2 * i + 1];
        int sa = (int)a, sb = (int)b;
        __global uint *r = o + 9 * i;
        r[0] = (uint)(((long)sa + (long)sb) >> 32);
        r[1] = (uint)(((long)sa - (long)sb) >> 32);
        r[2] = (uint)(((long)sa + (long)b) >> 32);
        r[3] = (uint)(((long)sa + 1) >> 31);
        r[4] = (uint)((-(long)sa) >> 31);
        r[5] = (uint)(((long)sa - 7) >> 32);
        r[6] = (uint)((long)sa + (long)sb > 0L);
        r[7] = (uint)((long)sa + 1 > (long)sa);
        r[8] = (uint)(((long)sa - (long)b) >> 33); }";
    let inp = int_inputs(2 * 64, 13);
    let n = inp.len() / 2;
    let got = run1(src, &inp, 9 * n, n as u32);
    for i in 0..n {
        let (a, b) = (inp[2 * i], inp[2 * i + 1]);
        let (sa, sb) = (a as i32 as i64, b as i32 as i64);
        let want = [
            ((sa + sb) >> 32) as u32,
            ((sa - sb) >> 32) as u32,
            ((sa + b as i64) >> 32) as u32,
            ((sa + 1) >> 31) as u32,
            ((-sa) >> 31) as u32,
            ((sa - 7) >> 32) as u32,
            (sa + sb > 0) as u32,
            1,
            ((sa - b as i64) >> 33) as u32,
        ];
        assert_eq!(&got[9 * i..9 * i + 9], &want, "a={a:#x} b={b:#x}");
    }
}

/// size_t index arithmetic with a small constant (`get_global_id(0) + 1`)
/// takes a 64-bit remainder by a work-item function: computed as 32-bit.
#[test]
fn opencl_size_t_remainder_of_a_bumped_id() {
    if !have_compiler() {
        return;
    }
    let src = "__kernel void k(__global uint *o, __global const uint *in) {
        size_t i = get_global_id(0);
        o[i] = (get_global_id(0) + 1) % get_local_size(0) + (i + 3) / 2;
    }";
    let got = run1(src, &[0], 64, 64);
    let want: Vec<u32> = (0..64u32).map(|i| (i + 1) % 64 + (i + 3) / 2).collect();
    assert_eq!(got, want);
}

/// Half-precision loads and stores are rejected by name, with a workaround.
#[test]
fn opencl_half_loads_are_rejected_clearly() {
    if !have_compiler() {
        return;
    }
    let src = "__kernel void k(__global float *o, __global const half *p) {
        o[get_global_id(0)] = vload_half(get_global_id(0), p);
    }";
    let e = Kernel::from_opencl(src, None).unwrap_err().to_string();
    assert!(e.contains("`vload_half` (half-precision loads and stores) is not supported"), "{e}");
}

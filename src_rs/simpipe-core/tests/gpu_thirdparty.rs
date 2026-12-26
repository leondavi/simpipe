//! The third-party GPU benchmarks in `examples/gpu/thirdparty` (Rodinia,
//! SHOC, Parboil and the Khronos OpenCL SDK), run through their launch plans
//! `examples/gpu/plans/tp-*.toml`.
//!
//! Every plan runs the committed `.simt` translation of its OpenCL C source,
//! so these tests need no compiler. The outputs are checked against
//! references computed here from the plan's own host data: integer results
//! exactly, float results within the tolerances given (the GPU works in
//! single precision and may fuse multiplies and adds; the references use
//! f64). With a SPIR-V capable clang (`SIMPIPE_CLANG`, or `pip install
//! ziglang`), `opencl_sources_match` also compiles the `.cl` sources and
//! checks their results the same way; without one it is skipped.
//! `examples/gpu/thirdparty/check.py` has the same checks with NumPy.

use simpipe_core::gpu::config::ExecModel;
use simpipe_core::gpu::plan::PlanFile;
use simpipe_core::gpu::{opencl, preset, Gpu};
use std::collections::HashMap;

const PLANS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/gpu/plans");

const ALL: [&str; 11] =
    ["hotspot", "bfs", "pathfinder", "lud", "reduction", "scan", "md", "spmv", "tpacf", "mri_q", "convolution"];

/// What a benchmark's run left behind: the host data of every buffer, the
/// downloaded buffers by name and the launch arguments of the plan.
struct Run {
    host: HashMap<String, Vec<u32>>,
    out: HashMap<String, Vec<u32>>,
    launches: Vec<toml::Table>,
    cycles: u64,
}

impl Run {
    fn f32s(&self, name: &str) -> Vec<f64> {
        self.host[name].iter().map(|&w| f32::from_bits(w) as f64).collect()
    }

    fn i32s(&self, name: &str) -> Vec<i64> {
        self.host[name].iter().map(|&w| w as i32 as i64).collect()
    }

    /// Launch argument `i` of launch `l`.
    fn arg(&self, l: usize, i: usize) -> f64 {
        match &self.launches[l]["args"].as_array().unwrap()[i] {
            toml::Value::Integer(v) => *v as f64,
            toml::Value::Float(v) => *v as f32 as f64,
            v => panic!("argument {i} of launch {l} is {v}"),
        }
    }

    fn int_arg(&self, l: usize, i: usize) -> usize {
        self.arg(l, i) as usize
    }
}

/// Run plan `tp-<name>.toml` on `preset` under `model`; `opencl_sources`
/// replaces the `.simt` kernels with their `.cl` sources.
fn run(name: &str, preset_name: &str, model: ExecModel, opencl_sources: bool) -> Run {
    let path = format!("{PLANS}/tp-{name}.toml");
    let mut text = std::fs::read_to_string(&path).unwrap();
    if opencl_sources {
        text = text.replace(".simt\"", ".cl\"");
    }
    let plan = PlanFile::parse(&text, Some(std::path::Path::new(PLANS))).unwrap_or_else(|e| panic!("{name}: {e}"));
    let mut cfg = preset(preset_name).unwrap();
    cfg.exec_model = model;
    cfg.host_threads = 2;
    let mut gpu = Gpu::new(cfg).unwrap();
    let (res, bufs) = plan.run(&mut gpu).unwrap_or_else(|e| panic!("{name}: {e}"));
    let doc: toml::Table = text.parse().unwrap();
    let commands = doc["command"].as_array().unwrap();
    let mut out = HashMap::new();
    let downloads = commands.iter().filter_map(|c| c.get("download").and_then(|d| d.as_str()));
    for (n, data) in downloads.zip(&res.downloads) {
        let words = data.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        out.insert(n.to_string(), words);
    }
    assert_eq!(out.len(), res.downloads.len(), "{name}: downloads");
    let launches =
        commands.iter().filter(|c| c.get("launch").is_some()).map(|c| c.as_table().unwrap().clone()).collect();
    let host = bufs.iter().map(|b| (b.name.clone(), b.host.clone())).collect();
    Run { host, out, launches, cycles: res.kernels.iter().map(|k| k.cycles).sum() }
}

fn exact_i32(r: &Run, buf: &str, want: &[i64]) {
    let got: Vec<i64> = r.out[buf].iter().map(|&w| w as i32 as i64).collect();
    assert_eq!(got.len(), want.len(), "{buf}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(g, w, "{buf}[{i}]");
    }
}

/// `|got - want| <= atol[i] + rtol * |want|` for every element.
fn close(r: &Run, buf: &str, want: &[f64], rtol: f64, atol: &dyn Fn(usize) -> f64) {
    let got: Vec<f64> = r.out[buf].iter().map(|&w| f32::from_bits(w) as f64).collect();
    assert_eq!(got.len(), want.len(), "{buf}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let lim = atol(i) + rtol * w.abs();
        assert!((g - w).abs() <= lim, "{buf}[{i}]: got {g}, want {w} (tolerance {lim})");
    }
}

// --------------------------------------------------------------- references

fn check_hotspot(r: &Run) {
    let (rows, cols) = (64usize, 64usize);
    let (cap, rx, ry, rz, step) = (r.arg(0, 8), r.arg(0, 9), r.arg(0, 10), r.arg(0, 11), r.arg(0, 12));
    let steps: usize = (0..r.launches.len()).map(|l| r.int_arg(l, 3)).sum();
    let mut t = r.f32s("temp_a");
    let p = r.f32s("power");
    for _ in 0..steps {
        let mut n = t.clone();
        for y in 0..rows {
            for x in 0..cols {
                let at = |yy: usize, xx: usize| t[yy * cols + xx];
                let c = at(y, x);
                let (nn, s) = (at(y.saturating_sub(1), x), at((y + 1).min(rows - 1), x));
                let (w, e) = (at(y, x.saturating_sub(1)), at(y, (x + 1).min(cols - 1)));
                n[y * cols + x] = c + step / cap
                    * (p[y * cols + x] + (s + nn - 2.0 * c) / ry + (e + w - 2.0 * c) / rx + (80.0 - c) / rz);
            }
        }
        t = n;
    }
    let out = if r.out.contains_key("temp_a") { "temp_a" } else { "temp_b" };
    close(r, out, &t, 1e-6, &|_| 0.0);
}

fn check_bfs(r: &Run) {
    let nodes = r.i32s("nodes");
    let edges = r.i32s("edges");
    let mut cost = r.i32s("cost");
    let mut front = vec![0usize];
    while !front.is_empty() {
        let mut next = Vec::new();
        for v in front {
            let (s, k) = (nodes[2 * v] as usize, nodes[2 * v + 1] as usize);
            for &u in &edges[s..s + k] {
                if cost[u as usize] < 0 {
                    cost[u as usize] = cost[v] + 1;
                    next.push(u as usize);
                }
            }
        }
        front = next;
    }
    exact_i32(r, "cost", &cost);
}

fn check_pathfinder(r: &Run) {
    let cols = r.int_arg(0, 4);
    let wall = r.i32s("wall");
    let mut cur = r.i32s("src_a");
    for row in wall.chunks(cols) {
        cur =
            (0..cols).map(|c| cur[c.saturating_sub(1)].min(cur[c]).min(cur[(c + 1).min(cols - 1)]) + row[c]).collect();
    }
    let out = r.out.keys().next().unwrap().clone();
    exact_i32(r, &out, &cur);
}

fn check_lud(r: &Run) {
    let mut a = r.f32s("m");
    let n = (a.len() as f64).sqrt() as usize;
    for k in 0..n {
        for i in k + 1..n {
            a[i * n + k] /= a[k * n + k];
            for j in k + 1..n {
                a[i * n + j] -= a[i * n + k] * a[k * n + j];
            }
        }
    }
    close(r, "m", &a, 1e-5, &|_| 1e-6);
}

fn check_reduction(r: &Run) {
    let d = r.f32s("data");
    let groups = r.launches[0]["grid"].as_integer().unwrap() as usize;
    let grid = 512 * groups;
    let want: Vec<f64> = (0..groups)
        .map(|g| {
            (0..d.len()).step_by(grid).flat_map(|b| b + g * 512..(b + g * 512 + 512).min(d.len())).map(|i| d[i]).sum()
        })
        .collect();
    close(r, "partial", &want, 1e-5, &|_| 0.0);
}

fn check_scan(r: &Run) {
    let d = r.f32s("data");
    let want: Vec<f64> = d
        .iter()
        .scan(0.0, |s, v| {
            *s += v;
            Some(*s)
        })
        .collect();
    close(r, "out", &want, 1e-5, &|_| 1e-3);
}

fn check_md(r: &Run) {
    let (neigh, cutsq, lj1, lj2, atoms) = (r.int_arg(0, 3), r.arg(0, 4), r.arg(0, 5), r.arg(0, 6), r.int_arg(0, 7));
    let pos = r.f32s("position");
    let nl = r.i32s("neighbors");
    let mut f = vec![0.0; 4 * atoms];
    let mut mag = vec![0.0; 4 * atoms];
    for i in 0..atoms {
        for j in 0..neigh {
            let o = nl[j * atoms + i] as usize;
            let d = [pos[4 * i] - pos[4 * o], pos[4 * i + 1] - pos[4 * o + 1], pos[4 * i + 2] - pos[4 * o + 2]];
            let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            if r2 < cutsq {
                let r2i = 1.0 / r2;
                let r6 = r2i * r2i * r2i;
                let fc = r2i * r6 * (lj1 * r6 - lj2);
                for c in 0..3 {
                    f[4 * i + c] += d[c] * fc;
                    mag[4 * i + c] += (d[c] * fc).abs();
                }
            }
        }
    }
    close(r, "force", &f, 0.0, &|i| 2e-5 * mag[i] + 1e-6);
}

fn check_spmv(r: &Run) {
    let n = r.int_arg(0, 7);
    let (data, index, perm) = (r.f32s("data"), r.i32s("index"), r.i32s("perm"));
    let (ptr, zcnt, x) = (r.i32s("jds_ptr"), r.i32s("zcnt"), r.f32s("x"));
    let mut y = vec![0.0; n];
    for ix in 0..n {
        y[perm[ix] as usize] = ptr[..zcnt[ix / 32] as usize]
            .iter()
            .map(|&p| p as usize + ix)
            .map(|j| data[j] * x[index[j] as usize])
            .sum();
    }
    // Integer-valued inputs: the sums are exact in f32.
    close(r, "y", &y, 0.0, &|_| 0.0);
}

fn check_tpacf(r: &Run) {
    let (sets, elems) = (r.int_arg(0, 3), r.int_arg(0, 4));
    let binb: Vec<f32> = r.host["binb"].iter().map(|&w| f32::from_bits(w)).collect();
    let nb = binb.len() - 1;
    let pts: Vec<f32> = r.host["points"].iter().map(|&w| f32::from_bits(w)).collect();
    let at = |c: usize, s: usize, e: usize| pts[(c * (sets + 1) + s) * elems + e];
    let mut want = Vec::new();
    for bx in 0..2 * sets + 1 {
        let (a, b, self_pairs) = if bx < sets + 1 { (bx, bx, true) } else { (0, bx - sets, false) };
        let mut h = vec![0i64; nb];
        for k in 0..elems {
            for t in 0..elems {
                if self_pairs && k >= t {
                    continue;
                }
                // Exact for these inputs (coordinates are multiples of 1/16).
                let d = at(0, a, k) * at(0, b, t) + at(1, a, k) * at(1, b, t) + at(2, a, k) * at(2, b, t);
                let (mut lo, mut hi) = (0, nb);
                while hi > lo + 1 {
                    let k2 = (lo + hi) / 2;
                    if d >= binb[k2] {
                        hi = k2;
                    } else {
                        lo = k2;
                    }
                }
                if d < binb[lo] && d >= binb[hi] {
                    h[hi - 1] += 1;
                }
            }
        }
        want.extend(h);
    }
    exact_i32(r, "hist", &want);
}

fn check_mri_q(r: &Run) {
    let (pr, pi) = (r.f32s("phi_r"), r.f32s("phi_i"));
    let mag: Vec<f64> = pr.iter().zip(&pi).map(|(a, b)| a * a + b * b).collect();
    close(r, "phi_mag", &mag, 1e-6, &|_| 0.0);
    let ck = r.f32s("ck");
    let (x, y, z) = (r.f32s("x"), r.f32s("y"), r.f32s("z"));
    let (mut qr, mut qi) = (vec![0.0; x.len()], vec![0.0; x.len()]);
    for v in 0..x.len() {
        for k in ck.chunks(4) {
            let arg = 2.0 * std::f64::consts::PI * (k[0] * x[v] + k[1] * y[v] + k[2] * z[v]);
            qr[v] += k[3] * arg.cos();
            qi[v] += k[3] * arg.sin();
        }
    }
    let tol = 2e-6 * ck.chunks(4).map(|k| k[3]).sum::<f64>();
    close(r, "qr", &qr, 0.0, &|_| tol);
    close(r, "qi", &qi, 0.0, &|_| tol);
}

fn check_convolution(r: &Run) {
    let (w, h) = (r.int_arg(0, 3), r.int_arg(0, 4));
    let (img, m) = (r.f32s("input"), r.f32s("mask"));
    let mut out = vec![0.0; w * h];
    for y in 0..h {
        for x in 0..w {
            out[y * w + x] = (0..9).map(|k| m[k] * img[(y + k / 3) * (w + 2) + x + k % 3]).sum();
        }
    }
    close(r, "output", &out, 1e-6, &|_| 1e-7);
}

fn check(name: &str, r: &Run) {
    match name {
        "hotspot" => check_hotspot(r),
        "bfs" => check_bfs(r),
        "pathfinder" => check_pathfinder(r),
        "lud" => check_lud(r),
        "reduction" => check_reduction(r),
        "scan" => check_scan(r),
        "md" => check_md(r),
        "spmv" => check_spmv(r),
        "tpacf" => check_tpacf(r),
        "mri_q" => check_mri_q(r),
        "convolution" => check_convolution(r),
        _ => unreachable!(),
    }
}

fn simt(name: &str) {
    let r = run(name, "edu-small", ExecModel::Simt, false);
    check(name, &r);
    assert!(r.cycles > 0);
    eprintln!("{name}: {} kernel cycles on edu-small", r.cycles);
}

#[test]
fn rodinia_hotspot() {
    simt("hotspot");
}

#[test]
fn rodinia_bfs() {
    simt("bfs");
}

#[test]
fn rodinia_pathfinder() {
    simt("pathfinder");
}

#[test]
fn rodinia_lud() {
    simt("lud");
}

#[test]
fn shoc_reduction() {
    simt("reduction");
}

#[test]
fn shoc_scan() {
    simt("scan");
}

#[test]
fn shoc_md() {
    simt("md");
}

#[test]
fn parboil_spmv() {
    simt("spmv");
}

#[test]
fn parboil_tpacf() {
    simt("tpacf");
}

#[test]
fn parboil_mri_q() {
    simt("mri_q");
}

#[test]
fn khronos_convolution() {
    simt("convolution");
}

/// The same results under independent thread scheduling and MIMD; the
/// integer kernels match bit for bit, the float kernels within tolerance.
#[test]
fn its_and_mimd_models() {
    for name in ALL {
        for model in [ExecModel::Its, ExecModel::Mimd] {
            check(name, &run(name, "edu-small", model, false));
        }
    }
}

/// The OpenCL C sources give correct results too (with a compiler).
#[test]
fn opencl_sources_match() {
    if !opencl::compiler_available() {
        eprintln!("skipping: no SPIR-V capable clang (pip install ziglang or set SIMPIPE_CLANG)");
        return;
    }
    for name in ALL {
        check(name, &run(name, "edu-small", ExecModel::Simt, true));
    }
}

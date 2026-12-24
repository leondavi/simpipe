//! The example kernels under every GPU execution model.
//!
//! Each case launches one of the `examples/gpu` kernels (hand-written SIMT
//! or OpenCL C) with fixed inputs. The architectural results (every buffer
//! after the launch) must not depend on the execution model.

use simpipe_core::gpu::{self, ExecModel, Gpu, GpuConfig, Kernel, LaunchStats};

const EX: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/gpu");

#[derive(Clone, Copy)]
enum P {
    /// Address of buffer `i`.
    Buf(usize),
    Val(u32),
}

struct Case {
    name: &'static str,
    kernel: Kernel,
    /// Initial contents of each buffer (u32 words).
    buffers: Vec<Vec<u32>>,
    params: Vec<P>,
    grid: [u32; 3],
    block: [u32; 3],
}

fn lcg(seed: &mut u64) -> u32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (*seed >> 33) as u32
}

fn f32s(v: impl Iterator<Item = f32>) -> Vec<u32> {
    v.map(f32::to_bits).collect()
}

fn simt(file: &str) -> Kernel {
    Kernel::from_file(&format!("{EX}/{file}"), None).unwrap().0
}

/// OpenCL kernels, when a SPIR-V capable clang is available.
fn opencl(file: &str, name: Option<&str>) -> Option<Kernel> {
    if !gpu::opencl::compiler_available() {
        return None;
    }
    Some(Kernel::from_file(&format!("{EX}/opencl/{file}"), name).unwrap().0)
}

fn cases() -> Vec<Case> {
    let mut seed = 11u64;
    let mut rnd = |n: usize, m: u32| (0..n).map(|_| lcg(&mut seed) % m).collect::<Vec<u32>>();
    let mut v = vec![];
    let n = 1000u32;
    v.push(Case {
        name: "vector_add",
        kernel: simt("vector_add.simt"),
        buffers: vec![
            f32s((0..n).map(|i| i as f32 * 0.5)),
            f32s((0..n).map(|i| 1000.0 - i as f32)),
            vec![0; n as usize],
        ],
        params: vec![P::Buf(0), P::Buf(1), P::Buf(2), P::Val(n)],
        grid: [4, 1, 1],
        block: [256, 1, 1],
    });
    let n = 2048u32;
    v.push(Case {
        name: "saxpy",
        kernel: simt("saxpy.simt"),
        buffers: vec![f32s((0..n).map(|i| (i % 97) as f32 * 0.25)), f32s((0..n).map(|i| (i % 13) as f32 - 6.0))],
        params: vec![P::Val(n), P::Val(2.5f32.to_bits()), P::Buf(0), P::Buf(1)],
        grid: [n / 256, 1, 1],
        block: [256, 1, 1],
    });
    let n = 5000u32;
    v.push(Case {
        name: "reduce_shared",
        kernel: simt("reduce_shared.simt"),
        buffers: vec![rnd(n as usize, 1000), vec![0]],
        params: vec![P::Buf(0), P::Buf(1), P::Val(n)],
        grid: [n.div_ceil(256), 1, 1],
        block: [256, 1, 1],
    });
    let mm = |k: Kernel, name: &'static str| {
        let n = 32u32;
        Case {
            name,
            kernel: k,
            buffers: vec![
                f32s((0..n * n).map(|i| ((i * 7) % 11) as f32 - 5.0)),
                f32s((0..n * n).map(|i| ((i * 3) % 5) as f32 * 0.5)),
                vec![0; (n * n) as usize],
            ],
            params: vec![P::Buf(0), P::Buf(1), P::Buf(2), P::Val(n)],
            grid: [n / 16, n / 16, 1],
            block: [16, 16, 1],
        }
    };
    v.push(mm(simt("matmul_naive.simt"), "matmul_naive"));
    v.push(mm(simt("matmul_tiled.simt"), "matmul_tiled"));
    let n = 3000u32;
    v.push(Case {
        name: "histogram_atomic",
        kernel: simt("histogram_atomic.simt"),
        buffers: vec![rnd(n as usize, u32::MAX), vec![0; 16]],
        params: vec![P::Buf(0), P::Buf(1), P::Val(n), P::Val(16)],
        grid: [n.div_ceil(256), 1, 1],
        block: [256, 1, 1],
    });
    v.push(Case {
        name: "divergence_demo",
        kernel: simt("divergence_demo.simt"),
        buffers: vec![vec![0; 256]],
        params: vec![P::Buf(0)],
        grid: [2, 1, 1],
        block: [128, 1, 1],
    });
    let n = 3000u32;
    v.push(Case {
        name: "warp_shuffle_reduce",
        kernel: simt("warp_shuffle_reduce.simt"),
        buffers: vec![(0..n).map(|i| i % 17).collect(), vec![0]],
        params: vec![P::Buf(0), P::Buf(1), P::Val(n)],
        grid: [n.div_ceil(256), 1, 1],
        block: [256, 1, 1],
    });
    // OpenCL C versions.
    let n = 1000u32;
    if let Some(k) = opencl("vector_add.cl", None) {
        v.push(Case {
            name: "cl_vector_add",
            kernel: k,
            buffers: vec![
                f32s((0..n).map(|i| i as f32 * 0.5)),
                f32s((0..n).map(|i| 3.0 - i as f32)),
                vec![0; n as usize],
            ],
            params: vec![P::Buf(0), P::Buf(1), P::Buf(2), P::Val(n)],
            grid: [4, 1, 1],
            block: [256, 1, 1],
        });
    }
    let n = 777u32;
    if let Some(k) = opencl("saxpy.cl", None) {
        v.push(Case {
            name: "cl_saxpy",
            kernel: k,
            buffers: vec![f32s((0..n).map(|i| i as f32 * 0.25 - 7.0)), f32s((0..n).map(|i| (i % 13) as f32))],
            params: vec![P::Val(n), P::Val(2.5f32.to_bits()), P::Buf(0), P::Buf(1)],
            grid: [n.div_ceil(128), 1, 1],
            block: [128, 1, 1],
        });
    }
    let n = 3000u32;
    if let Some(k) = opencl("reduce_local.cl", None) {
        v.push(Case {
            name: "cl_reduce_local",
            kernel: k,
            buffers: vec![f32s((0..n).map(|i| (i % 7) as f32 * 0.5)), vec![0; n.div_ceil(256) as usize]],
            params: vec![P::Buf(0), P::Buf(1), P::Val(n)],
            grid: [n.div_ceil(256), 1, 1],
            block: [256, 1, 1],
        });
    }
    if let Some(k) = opencl("divergence.cl", None) {
        v.push(Case {
            name: "cl_divergence",
            kernel: k,
            buffers: vec![vec![0; 128]],
            params: vec![P::Buf(0), P::Val(20)],
            grid: [1, 1, 1],
            block: [128, 1, 1],
        });
    }
    if let Some(k) = opencl("matmul_tiled.cl", Some("matmul_tiled")) {
        v.push(mm(k, "cl_matmul_tiled"));
    }
    if let Some(k) = opencl("matmul_tiled.cl", Some("matmul_naive")) {
        v.push(mm(k, "cl_matmul_naive"));
    }
    let n = 2048u32;
    if let Some(k) = opencl("histogram.cl", None) {
        v.push(Case {
            name: "cl_histogram",
            kernel: k,
            buffers: vec![rnd(n as usize / 4, u32::MAX), vec![0; 64]],
            params: vec![P::Buf(0), P::Buf(1), P::Val(n)],
            grid: [n / 256, 1, 1],
            block: [256, 1, 1],
        });
    }
    v
}

/// Run one case; returns the statistics and every buffer afterwards.
fn run(cfg: &GpuConfig, c: &Case) -> (LaunchStats, Vec<Vec<u32>>) {
    try_run(cfg, c).unwrap_or_else(|e| panic!("{}: {e}", c.name))
}

fn try_run(cfg: &GpuConfig, c: &Case) -> Result<(LaunchStats, Vec<Vec<u32>>), String> {
    let mut g = Gpu::new(cfg.clone()).unwrap();
    let addrs: Vec<u64> = c
        .buffers
        .iter()
        .map(|b| {
            let a = g.alloc(4 * b.len() as u64);
            g.write_u32s(a, b);
            a
        })
        .collect();
    let params: Vec<u32> = c
        .params
        .iter()
        .map(|p| match *p {
            P::Buf(i) => addrs[i] as u32,
            P::Val(v) => v,
        })
        .collect();
    let st = g.launch(&c.kernel, c.grid, c.block, &params).map_err(|e| e.to_string())?;
    let mem = addrs.iter().zip(&c.buffers).map(|(&a, b)| g.read_u32s(a, b.len())).collect();
    Ok((st, mem))
}

/// Write the statistics of every case under the default model as JSON to
/// `$SIMPIPE_STATS_DUMP` (used to compare the timing model before and after
/// a change): `cargo test --release --test exec_models -- --ignored dump`.
#[test]
#[ignore]
fn dump_default_model_stats() {
    let path = std::env::var("SIMPIPE_STATS_DUMP").expect("set SIMPIPE_STATS_DUMP");
    let mut out = serde_json::Map::new();
    let mut configs = vec![];
    for preset in ["edu-tiny", "edu-small", "research-medium"] {
        configs.push((preset.to_string(), gpu::preset(preset).unwrap()));
    }
    // Scheduler policies, issue width, timeline sampling and host threads.
    let small = gpu::preset("edu-small").unwrap();
    let mut variants = vec![];
    for (name, json) in [
        ("lrr", r#"{"scheduler": "lrr"}"#),
        ("two_level", r#"{"scheduler": "two_level", "two_level_active": 2}"#),
        ("width2_timeline", r#"{"issue_width": 2, "timeline_interval": 100}"#),
        ("threads3", r#"{"host_threads": 3, "num_sms": 16}"#),
    ] {
        let mut v = serde_json::to_value(&small).unwrap();
        for (k, x) in serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(json).unwrap() {
            v[k] = x;
        }
        variants.push((format!("edu-small-{name}"), serde_json::from_value(v).unwrap()));
    }
    configs.extend(variants);
    for (name, cfg) in &configs {
        for c in cases() {
            let v = match try_run(cfg, &c) {
                Ok((st, mem)) => {
                    let mut v = serde_json::to_value(&st).unwrap();
                    v["buffers"] = serde_json::to_value(&mem).unwrap();
                    v
                }
                Err(e) => serde_json::json!({ "error": e }),
            };
            out.insert(format!("{name}/{}", c.name), v);
        }
    }
    std::fs::write(&path, serde_json::to_string_pretty(&out).unwrap()).unwrap();
}

fn with_model(preset: &str, model: ExecModel) -> GpuConfig {
    let mut cfg = gpu::preset(preset).unwrap();
    cfg.exec_model = model;
    cfg
}

#[test]
fn architectural_results_do_not_depend_on_the_execution_model() {
    for preset in ["edu-tiny", "edu-small"] {
        for c in cases() {
            // How many registers an OpenCL kernel needs depends on the
            // compiler (clang 21 allocates more for matmul_tiled than zig's
            // clang), and a work-group that does not fit on a small preset's
            // CU is a valid outcome, the same under every model; skip it.
            let (ref_st, reference) = match try_run(&with_model(preset, ExecModel::Simt), &c) {
                Ok(r) => r,
                Err(e) if e.contains("does not fit on a CU") => {
                    eprintln!("{preset:<10} {:<20} skipped: {e}", c.name);
                    continue;
                }
                Err(e) => panic!("{}: {e}", c.name),
            };
            for model in [ExecModel::Its, ExecModel::Mimd] {
                let (st, mem) = run(&with_model(preset, model), &c);
                assert!(mem == reference, "{preset}/{}: {model:?} changed the results", c.name);
                eprintln!(
                    "{preset:<10} {:<20} {:<5} cycles {:>8} (simt {:>8})  thread-insts {:>8} (simt {:>8})",
                    c.name,
                    model.name(),
                    st.cycles,
                    ref_st.cycles,
                    st.thread_insts,
                    ref_st.thread_insts
                );
            }
        }
    }
}

//! The delegation client against the real `python -m simpipe delegate`.
//!
//! Needs an interpreter with this version's simpipe package: set
//! `SIMPIPE_TEST_PYTHON` to it (for example a `maturin develop` venv).
//! Skipped otherwise (the Rust CI job has no Python package).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use simpipe_core::pymode::{
    self, DelegateEvent, DelegateGpu, DelegateKernel, DelegateKind, DelegateProgram, DelegateRequest, GpuPlan,
    PlanBuffer, PlanParam,
};
use simpipe_core::stats::SimStats;

fn python() -> Option<PathBuf> {
    let p = PathBuf::from(std::env::var_os("SIMPIPE_TEST_PYTHON")?);
    p.exists().then_some(p)
}

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
}

fn cpu_request(max_insts: u64) -> DelegateRequest {
    let c = simpipe_core::config::preset("inorder-scalar").unwrap();
    let mut r = DelegateRequest {
        config: serde_json::to_value(&c).unwrap(),
        args: vec!["dhrystone".into()],
        max_insts,
        progress_ms: 20,
        stats_every_ms: 50,
        ..Default::default()
    };
    r.program =
        DelegateProgram::Path { path: repo().join("examples/bin/riscv/dhrystone").to_string_lossy().into_owned() };
    r
}

#[test]
fn cpu_run_matches_a_local_run() {
    let Some(py) = python() else { return eprintln!("skipped: SIMPIPE_TEST_PYTHON is not set") };
    let mut events = Vec::new();
    let r =
        pymode::delegate_with(&py, &cpu_request(300_000), &mut |e| events.push(e), &AtomicBool::new(false)).unwrap();
    assert!(matches!(events.first(), Some(DelegateEvent::Hello { protocol: 1, .. })));
    assert!(events.iter().any(|e| matches!(e, DelegateEvent::Progress { .. })));
    assert!(matches!(events.last(), Some(DelegateEvent::Done { .. })));
    let st: SimStats = serde_json::from_value(r.stats).unwrap();
    // The same simulation in-process.
    let c = simpipe_core::config::preset("inorder-scalar").unwrap();
    let mut c2 = c.clone();
    c2.sim.max_insts = 300_000;
    let prog =
        simpipe_core::sim::Program::from_file(repo().join("examples/bin/riscv/dhrystone").to_str().unwrap()).unwrap();
    let mut sim = simpipe_core::sim::Simulation::new(c2, &prog, &["dhrystone".to_string()]).unwrap();
    let local = sim.run().unwrap();
    assert_eq!((st.cycles, st.insts), (local.cycles, local.insts));
}

#[test]
fn gpu_launch_returns_stats_and_buffers() {
    let Some(py) = python() else { return eprintln!("skipped: SIMPIPE_TEST_PYTHON is not set") };
    let n = 64usize;
    let a: Vec<u8> = (0..n).flat_map(|i| (i as f32).to_le_bytes()).collect();
    let g = simpipe_core::gpu::preset("edu-small").unwrap();
    let buf =
        |init: &[u8], download| PlanBuffer { bytes: 4 * n as u64, init_b64: pymode::util::b64_encode(init), download };
    let req = DelegateRequest {
        kind: DelegateKind::Gpu,
        config: serde_json::to_value(&g).unwrap(),
        gpu: Some(DelegateGpu {
            kernel: DelegateKernel::Path {
                path: repo().join("examples/gpu/vector_add.simt").to_string_lossy().into_owned(),
            },
            name: None,
            cooperative: false,
            grid: [1, 1, 1],
            block: [64, 1, 1],
            plan: GpuPlan {
                buffers: vec![buf(&a, false), buf(&a, false), buf(&[], true)],
                params: vec![
                    PlanParam::Buffer { buffer: 0 },
                    PlanParam::Buffer { buffer: 1 },
                    PlanParam::Buffer { buffer: 2 },
                    PlanParam::U32 { u32: n as u32 },
                ],
            },
        }),
        ..Default::default()
    };
    let r = pymode::delegate_with(&py, &req, &mut |_| {}, &AtomicBool::new(false)).unwrap();
    let st: simpipe_core::gpu::LaunchStats = serde_json::from_value(r.stats.clone()).unwrap();
    assert!(st.cycles > 0);
    let c = &r.buffer(2);
    assert_eq!(c.len(), 4 * n);
    for i in 0..n {
        let v = f32::from_le_bytes([c[4 * i], c[4 * i + 1], c[4 * i + 2], c[4 * i + 3]]);
        assert_eq!(v, 2.0 * i as f32);
    }
}

#[test]
fn errors_and_cancel_from_the_real_child() {
    let Some(py) = python() else { return eprintln!("skipped: SIMPIPE_TEST_PYTHON is not set") };
    // A missing program is a load error, not a crash.
    let mut r = cpu_request(1000);
    r.program = DelegateProgram::Path { path: "/no/such/program".into() };
    let e = pymode::delegate_with(&py, &r, &mut |_| {}, &AtomicBool::new(false)).unwrap_err();
    assert!(e.to_string().contains("/no/such/program"), "{e}");
    // A version mismatch is refused by the child.
    let mut r = cpu_request(1000);
    r.simpipe = "0.0.1".into();
    let e = pymode::delegate_with(&py, &r, &mut |_| {}, &AtomicBool::new(false)).unwrap_err();
    assert!(e.to_string().contains("--upgrade"), "{e}");
    // Cancel after the first progress: partial stats, then done.
    let cancel = AtomicBool::new(false);
    let res = pymode::delegate_with(
        &py,
        &cpu_request(0),
        &mut |e| {
            if matches!(e, DelegateEvent::Progress { .. }) {
                cancel.store(true, Ordering::Relaxed);
            }
        },
        &cancel,
    )
    .unwrap();
    assert!(res.cancelled);
    let st: SimStats = serde_json::from_value(res.stats).unwrap();
    assert!(st.insts > 0);
}

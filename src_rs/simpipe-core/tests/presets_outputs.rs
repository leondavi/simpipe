//! Every CPU preset on both ISAs runs a few short bundled programs exactly:
//! the output and exit code of the functional run, and its instruction count
//! once per hardware thread (each thread of `simpipe-mt` runs its own copy).
//! The timing models may change; what they compute must not.

use simpipe_core::config::{preset, CoreModel, PRESETS};
use simpipe_core::isa::run_functional;
use simpipe_core::sim::{Program, Simulation};

const BIN: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/bin");

/// Short programs whose output does not depend on the time they read: an
/// FP n-body integration, an LU decomposition and a text generator
/// (integer arithmetic and buffered output).
const PROGRAMS: &[&str] = &["bg-nbody", "loop-lu", "bg-fasta"];

/// (exit code, output, instructions) of the functional run.
fn functional(prog: &Program, name: &str) -> (Option<i64>, String, u64) {
    let (mut fe, _) = prog.frontend(&[name.to_string()], &[], false).unwrap();
    let n = run_functional(fe.as_mut(), 200_000_000).unwrap_or_else(|e| panic!("{name}: {e}"));
    (fe.exit_code(), String::from_utf8_lossy(fe.output()).into_owned(), n)
}

#[test]
fn every_preset_on_both_isas_matches_the_functional_run() {
    let mut cases = Vec::new();
    for isa in ["riscv", "x86"] {
        for name in PROGRAMS {
            let path = format!("{BIN}/{isa}/{name}");
            let prog = Program::from_file(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
            let want = functional(&prog, name);
            assert_eq!(want.0, Some(0), "{isa}/{name} failed its self-check: {}", want.1);
            cases.push((isa, *name, prog, want));
        }
    }
    assert_eq!(PRESETS.len(), 7, "a preset was added or removed: keep this test covering all of them");
    // One thread per preset: the runs are independent.
    std::thread::scope(|s| {
        for (preset_name, _) in PRESETS {
            let cases = &cases;
            s.spawn(move || {
                let cfg = preset(preset_name).unwrap();
                let threads = match cfg.model {
                    CoreModel::Ooo => cfg.ooo.threads,
                    CoreModel::InOrder => cfg.inorder.threads,
                } as u64
                    * cfg.cores as u64;
                for (isa, name, prog, (code, out, n)) in cases {
                    let what = format!("{preset_name} {isa}/{name}");
                    let mut sim = Simulation::new(cfg.clone(), prog, &[name.to_string()]).unwrap();
                    let st = sim.run().unwrap_or_else(|e| panic!("{what}: {e}"));
                    assert_eq!(st.stop_reason, "program exited", "{what}");
                    assert_eq!(st.exit_code, *code, "{what}: exit code");
                    assert_eq!(&sim.output(), out, "{what}: output");
                    assert_eq!(st.insts, n * threads, "{what}: {threads} hardware threads of {n} instructions");
                    assert!(st.cycles > 0 && st.ipc > 0.0, "{what}: {} cycles", st.cycles);
                }
            });
        }
    });
}

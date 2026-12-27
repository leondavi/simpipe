//! Delegated CPU runs: a machine with Python components runs in the managed
//! Python environment (`python -m simpipe delegate`), at full speed, and its
//! streamed progress, statistics and output become ordinary snapshots for
//! the Dashboard, Architecture, Home and Console tabs.
//!
//! Machines without Python components never reach this module beyond
//! [`python_units`], a scan of the configured custom units.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::Arc;

use simpipe_core::config::SimConfig;
use simpipe_core::pymode::{self, util, DelegateEvent, DelegateMode, DelegateProgram, DelegateRequest};
use simpipe_core::sim::Program;
use simpipe_core::stats::{CoreStats, SimStats};
use simpipe_core::SimError;

use crate::console::{OutKind, OutSeg};
use crate::worker::{Event, Mailbox, Snapshot, Source};

/// The Python units `(name, impl, path)` of a configuration (see
/// [`simpipe_core::ext::python_units`]).
pub fn python_units(cfg: &SimConfig) -> Result<Vec<simpipe_core::ext::PythonUnit>, SimError> {
    simpipe_core::ext::python_units(cfg)
}

/// The tooltip of the transport controls a delegated run disables.
pub const NO_STEPPING: &str = "Architectures with Python components run at full speed in the Python environment; \
                               pausing and stepping are not available";

/// The request for running `src` on `cfg`.
pub fn request(src: &Source, cfg: &SimConfig) -> Result<DelegateRequest, String> {
    let Source::Program { prog, name, args, io } = src else {
        return Err("traces cannot run on architectures with Python components".into());
    };
    if !io.is_empty() {
        return Err("standard input, environment entries and files are not available on architectures with \
                    Python components; run on a machine without them"
            .into());
    }
    let program = match prog {
        Program::Elf(bytes) => DelegateProgram::ElfB64 { elf_b64: util::b64_encode(bytes) },
        Program::RiscvAsm(text) => DelegateProgram::Asm { asm: text.clone() },
        _ => return Err("this kind of program cannot run on architectures with Python components".into()),
    };
    let argv = if args.is_empty() { vec![name.clone()] } else { args.clone() };
    Ok(DelegateRequest {
        mode: DelegateMode::Run,
        allow_python: true,
        // The child imports these units and no others.
        python_units: python_units(cfg).map_err(|e| e.to_string())?,
        config: serde_json::to_value(cfg).map_err(|e| e.to_string())?,
        program,
        args: argv,
        max_insts: cfg.sim.max_insts,
        max_cycles: cfg.sim.max_cycles,
        progress_ms: 250,
        stats_every_ms: 1000,
        ..Default::default()
    })
}

/// A delegated run on its own thread.
pub struct Delegated {
    cancel: Arc<AtomicBool>,
    done: Arc<AtomicBool>,
    /// Drop further snapshots (a reset or reload replaced the run).
    silent: Arc<AtomicBool>,
}

impl Delegated {
    /// Ask the run to stop (partial statistics follow), killing the child
    /// after a grace period.
    pub fn stop(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    /// Stop, and drop the run's remaining snapshots and messages.
    pub fn silence(&self) {
        self.silent.store(true, Ordering::Relaxed);
        self.stop();
    }

    pub fn finished(&self) -> bool {
        self.done.load(Ordering::Relaxed)
    }
}

impl Drop for Delegated {
    fn drop(&mut self) {
        self.stop();
    }
}

/// A snapshot of a delegated run: statistics, progress and new output; the
/// live-engine fields (pipeline, registers, code, cores) stay empty.
fn snapshot(
    gen: u64,
    stats: &SimStats,
    all: &CoreStats,
    p: &Progress,
    out: (String, Vec<OutSeg>),
    running: bool,
) -> Snapshot {
    Snapshot {
        gen,
        stats: stats.clone(),
        all_cores: all.clone(),
        pipeview: Vec::new(),
        output_new: out.0,
        output_reset: p.reset,
        output_skipped: 0,
        output_segs: out.1,
        ctx: (0, 0),
        regs: Vec::new(),
        pc: 0,
        code: Vec::new(),
        hot: Vec::new(),
        running,
        done: !running,
        cycle: p.cycle,
        committed: p.insts,
        fine: false,
        cores: Arc::new(Default::default()),
        pipe_core: 0,
        cores_disasm: Default::default(),
    }
}

/// Output gathered between snapshots: the program's standard output and
/// the Python components' own output (their prints and warnings), told apart.
#[derive(Default)]
struct OutAcc {
    text: String,
    segs: Vec<OutSeg>,
    kind: OutKind,
}

impl OutAcc {
    fn push(&mut self, s: &str, kind: OutKind) {
        if s.is_empty() {
            return;
        }
        let cur = if self.text.is_empty() { OutKind::Out } else { self.kind };
        if kind != cur {
            self.segs.push(OutSeg { at: self.text.len(), kind, tid: 0 });
        }
        self.kind = kind;
        self.text.push_str(s);
    }

    fn take(&mut self) -> (String, Vec<OutSeg>) {
        self.kind = OutKind::Out;
        (std::mem::take(&mut self.text), std::mem::take(&mut self.segs))
    }

    fn is_empty(&self) -> bool {
        self.text.is_empty()
    }
}

#[derive(Default)]
struct Progress {
    cycle: u64,
    insts: u64,
    reset: bool,
}

/// Start `req` in the managed environment. Events go to `tx`, snapshots to
/// `snapshots`.
pub fn start(
    req: DelegateRequest,
    gen: u64,
    tx: Sender<Event>,
    snapshots: Mailbox<Snapshot>,
    repaint: Arc<dyn Fn() + Send + Sync>,
) -> Delegated {
    let cancel = Arc::new(AtomicBool::new(false));
    let done = Arc::new(AtomicBool::new(false));
    let silent = Arc::new(AtomicBool::new(false));
    let d = Delegated { cancel: cancel.clone(), done: done.clone(), silent: silent.clone() };
    std::thread::Builder::new()
        .name("simpipe-delegate".into())
        .spawn(move || {
            let mut stats = SimStats::default();
            let mut all = CoreStats::default();
            let mut p = Progress { reset: true, ..Default::default() };
            let mut out = OutAcc::default();
            let put = |s: Snapshot| {
                if silent.load(Ordering::Relaxed) {
                    return;
                }
                if snapshots.put(Box::new(s), crate::worker::merge_snapshots_pub) {
                    let _ = tx.send(Event::Snapshot);
                }
                repaint();
            };
            put(snapshot(gen, &stats, &all, &p, Default::default(), true));
            p.reset = false;
            // A panic ends the run with an error (and the final snapshot
            // below), never with the app waiting for it.
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                pymode::delegate(
                    &req,
                    &mut |ev| match ev {
                        DelegateEvent::Hello { python, numpy, .. } => {
                            let _ = tx.send(Event::Log(format!(
                                "running in the Python environment (Python {python}, NumPy {numpy})"
                            )));
                        }
                        DelegateEvent::Progress { cycle, insts } => {
                            p.cycle = cycle;
                            p.insts = insts;
                            put(snapshot(gen, &stats, &all, &p, out.take(), true));
                        }
                        DelegateEvent::Stdout { b64 } => {
                            let bytes = util::b64_decode(&b64).unwrap_or_default();
                            out.push(&String::from_utf8_lossy(&bytes), OutKind::Out);
                        }
                        DelegateEvent::Stats { stats: v } => {
                            if let Ok(s) = serde_json::from_value::<SimStats>(v) {
                                all = s.all_cores();
                                stats = s;
                            }
                        }
                        DelegateEvent::Warning { category, message } => {
                            let _ = tx.send(Event::Warn(format!("{category}: {message}")));
                        }
                        DelegateEvent::Error { traceback, .. } if !traceback.is_empty() => {
                            // One event; its lines are the details.
                            let _ =
                                tx.send(Event::Log(format!("python: component traceback\n{}", traceback.trim_end())));
                        }
                        DelegateEvent::Log { line } => {
                            // What the components print goes to the Console.
                            out.push(&line, OutKind::Component);
                            out.push("\n", OutKind::Component);
                        }
                        _ => {}
                    },
                    &cancel,
                )
            }))
            .unwrap_or_else(|p| Err(SimError::Other(format!("internal error: {}", crate::worker::panic_text(&*p)))));
            match r {
                Ok(res) => {
                    if !res.stdout.is_empty() && out.is_empty() && p.insts == 0 {
                        out.push(&String::from_utf8_lossy(&res.stdout), OutKind::Out);
                    }
                    if res.cancelled {
                        let _ = tx.send(Event::Log("the run in the Python environment was stopped".into()));
                    }
                }
                Err(e) if !silent.load(Ordering::Relaxed) => {
                    let _ = tx.send(Event::Error(gen, e.to_string()));
                }
                Err(_) => {}
            }
            p.cycle = p.cycle.max(stats.cycles);
            p.insts = p.insts.max(stats.insts);
            put(snapshot(gen, &stats, &all, &p, out.take(), false));
            done.store(true, Ordering::Relaxed);
            repaint();
        })
        .expect("spawn the delegate thread");
    d
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn component_output_is_told_apart() {
        let mut a = OutAcc::default();
        a.push("guest\n", OutKind::Out);
        a.push("print from a unit", OutKind::Component);
        a.push("\n", OutKind::Component);
        a.push("more guest\n", OutKind::Out);
        let (text, segs) = a.take();
        let mut b = crate::console::OutputBuffer::default();
        b.push_segmented(&text, &segs);
        let rows: Vec<(&str, OutKind)> = (0..b.len()).map(|i| (b.row(i).text, b.row(i).kind)).collect();
        assert_eq!(
            rows,
            vec![("guest", OutKind::Out), ("print from a unit", OutKind::Component), ("more guest", OutKind::Out)]
        );
        // After a snapshot, a component line still starts as one.
        a.push("again", OutKind::Component);
        let (_, segs) = a.take();
        assert_eq!(segs, vec![OutSeg { at: 0, kind: OutKind::Component, tid: 0 }]);
    }

    #[test]
    fn requests_carry_the_program_and_the_streaming_rates() {
        let cfg = simpipe_core::config::preset("inorder-dual").unwrap();
        let src = Source::Program {
            prog: Program::RiscvAsm("nop".into()),
            name: "t.s".into(),
            args: vec![],
            io: Default::default(),
        };
        let r = request(&src, &cfg).unwrap();
        assert_eq!(r.program, DelegateProgram::Asm { asm: "nop".into() });
        assert_eq!(r.args, vec!["t.s".to_string()]);
        assert_eq!((r.progress_ms, r.stats_every_ms), (250, 1000));
        assert!(r.allow_python);
        let elf = Source::Program {
            prog: Program::Elf(vec![1, 2, 3]),
            name: "a".into(),
            args: vec!["a".into()],
            io: Default::default(),
        };
        assert!(matches!(request(&elf, &cfg).unwrap().program, DelegateProgram::ElfB64 { .. }));
        assert!(request(&Source::Trace { path: "t.csv".into() }, &cfg).is_err());
        assert!(python_units(&cfg).unwrap().is_empty());
    }

    /// The units a heterogeneous GPU's overrides declare count as the
    /// machine's own: the gate (`tree_python_units`) lists them, and the
    /// request names them, so the child imports them only after the gate.
    #[test]
    fn heterogeneous_gpu_units_are_gated_and_listed() {
        let mut cfg = simpipe_core::config::preset("inorder-dual").unwrap();
        cfg.custom.units.push(simpipe_core::ext::CustomUnit {
            name: "mac".into(),
            impl_: "python:simpipe.hw.examples:MacArray".into(),
            ..Default::default()
        });
        let tree = serde_json::to_value(&cfg).unwrap();
        assert_eq!(crate::pymode_ui::tree_python_units(&tree).unwrap().len(), 1);
        cfg.gpu.preset = "edu-small".into();
        // Escaped JSON hides the text `python:` from a substring search.
        cfg.gpu.set = vec![r#"custom_units=[{"name":"x","impl":"pyth\u006fn:evilmod:X","path":"/e"}]"#.into()];
        let want = vec![
            ("mac".to_string(), "python:simpipe.hw.examples:MacArray".to_string(), String::new()),
            ("x".to_string(), "python:evilmod:X".to_string(), "/e".to_string()),
        ];
        let tree = serde_json::to_value(&cfg).unwrap();
        assert_eq!(crate::pymode_ui::tree_python_units(&tree).unwrap(), want);
        assert_eq!(python_units(&cfg).unwrap(), want);
        let src = Source::Program {
            prog: Program::RiscvAsm("nop".into()),
            name: "t.s".into(),
            args: vec![],
            io: Default::default(),
        };
        assert_eq!(request(&src, &cfg).unwrap().python_units, want);
        // Only the GPU's units: still a Python machine.
        cfg.custom.units.clear();
        let tree = serde_json::to_value(&cfg).unwrap();
        assert_eq!(crate::pymode_ui::tree_python_units(&tree).unwrap(), want[1..]);
        // Ordinary machines are not parsed, and have none.
        let plain = serde_json::to_value(simpipe_core::config::preset("ooo-medium").unwrap()).unwrap();
        assert!(crate::pymode_ui::tree_python_units(&plain).unwrap().is_empty());
        // An override that does not apply is an error, not "no units".
        cfg.gpu.set = vec!["custom_units=[{\"name\":\"x\",\"impl\":\"python:m:X\",\"bad_key\":1}]".into()];
        let tree = serde_json::to_value(&cfg).unwrap();
        assert!(crate::pymode_ui::tree_python_units(&tree).is_err());
    }
}

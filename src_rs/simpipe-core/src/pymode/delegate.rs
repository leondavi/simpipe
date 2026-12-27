//! Delegation: run an architecture with Python components through the
//! managed environment's `python -m simpipe delegate`.
//!
//! Protocol (version [`PROTOCOL`]), one JSON object per line:
//! - the client writes one [`DelegateRequest`] line on the child's stdin and
//!   keeps stdin open; later it may write `{"t":"cancel"}`. Closing stdin
//!   (the parent died) makes the child exit at once;
//! - the child answers with [`DelegateEvent`] lines on its protocol stream
//!   (its original stdout; everything printed by user code goes to stderr),
//!   starting with `hello` and ending with `done`;
//! - the client reads the child's stderr on a thread and forwards each line
//!   as a [`DelegateEvent::Log`].
//!
//! Exit status of the child: 0 success, 2 simulation error, 3 protocol or
//! version error, 130 interrupted.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use super::util::{self, Line};
use crate::types::{SimError, SimResult};

/// The protocol version both sides speak.
pub const PROTOCOL: u32 = 1;

/// How long the child may take to say `hello` (importing PyTorch is slow).
pub const HELLO_TIMEOUT: Duration = Duration::from_secs(60);

/// After a cancel, how long the child gets to stop cleanly before it is killed.
const CANCEL_GRACE: Duration = Duration::from_secs(2);

/// After `done`, how long the child may take to exit before it is killed
/// (everything has arrived; a user `atexit` handler or thread that never
/// returns must not hold the run up).
const EXIT_GRACE: Duration = Duration::from_secs(10);

/// Lines of the child's stderr kept for a crash message.
const KEEP_LOG: usize = 50;

/// CPU or GPU request.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DelegateKind {
    #[default]
    Cpu,
    Gpu,
}

/// Timed run or functional execution (CPU only).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DelegateMode {
    #[default]
    Run,
    Exec,
}

/// The program of a request: a host file (ELF, x86-64 object, assembly) or
/// bundled program name, RISC-V assembly text, or ELF bytes (base64).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum DelegateProgram {
    Path { path: String },
    Asm { asm: String },
    ElfB64 { elf_b64: String },
}

impl Default for DelegateProgram {
    fn default() -> Self {
        DelegateProgram::Path { path: String::new() }
    }
}

/// The kernel of a GPU request: a file, or SIMT assembly text.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum DelegateKernel {
    Path { path: String },
    Text { text: String },
}

/// One device buffer of a resolved GPU plan.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct PlanBuffer {
    pub bytes: u64,
    /// Initial contents (base64; empty: zeros).
    pub init_b64: String,
    /// Send the contents back at the end (`buffers` event).
    pub download: bool,
}

/// One kernel parameter of a resolved GPU plan: a buffer's address, or a
/// 32-bit value.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum PlanParam {
    Buffer { buffer: usize },
    U32 { u32: u32 },
}

/// Buffers and parameters, resolved by the CLI or app (so random initial
/// data is identical to a local run).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct GpuPlan {
    pub buffers: Vec<PlanBuffer>,
    pub params: Vec<PlanParam>,
}

/// The GPU part of a request.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DelegateGpu {
    pub kernel: DelegateKernel,
    /// The kernel to run when the file defines several.
    #[serde(default)]
    pub name: Option<String>,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    /// Launch cooperatively (`--cooperative`).
    #[serde(default)]
    pub cooperative: bool,
    #[serde(default)]
    pub plan: GpuPlan,
}

/// The request line.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DelegateRequest {
    pub protocol: u32,
    /// The client's simpipe version; the child's must be equal.
    pub simpipe: String,
    pub kind: DelegateKind,
    pub mode: DelegateMode,
    /// Run Python components (the per-process opt-in, applied by the child).
    pub allow_python: bool,
    /// The Python units `(name, impl, path)` the client found in `config`
    /// ([`crate::ext::python_units`]) and checked (the gate): the child
    /// refuses to import any other.
    pub python_units: Vec<crate::ext::PythonUnit>,
    /// The complete, normalized configuration tree (Python unit paths absolute).
    pub config: serde_json::Value,
    pub program: DelegateProgram,
    /// The full guest argv.
    pub args: Vec<String>,
    pub stdin_b64: String,
    /// Guest environment entries `KEY=VALUE`.
    pub env: Vec<String>,
    /// Guest path -> host path of read-only guest files.
    pub files: BTreeMap<String, String>,
    pub max_insts: u64,
    pub max_cycles: u64,
    /// Write the files the program created or changed here (`--out-dir`).
    pub out_dir: Option<String>,
    /// Host time between `progress` events.
    pub progress_ms: u64,
    /// Host time between periodic `stats` events (0: only the final one).
    pub stats_every_ms: u64,
    pub gpu: Option<DelegateGpu>,
}

impl Default for DelegateRequest {
    fn default() -> Self {
        DelegateRequest {
            protocol: PROTOCOL,
            simpipe: super::VERSION.to_string(),
            kind: DelegateKind::Cpu,
            mode: DelegateMode::Run,
            allow_python: true,
            python_units: Vec::new(),
            config: serde_json::Value::Null,
            program: DelegateProgram::default(),
            args: Vec::new(),
            stdin_b64: String::new(),
            env: Vec::new(),
            files: BTreeMap::new(),
            max_insts: 0,
            max_cycles: 0,
            out_dir: None,
            progress_ms: 250,
            stats_every_ms: 0,
            gpu: None,
        }
    }
}

/// One downloaded device buffer.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct BufferData {
    pub index: usize,
    pub b64: String,
}

/// One event of the child (or, for `Log`, a line of its stderr).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "t", rename_all = "lowercase")]
pub enum DelegateEvent {
    /// First line: the child's versions.
    Hello {
        #[serde(default)]
        protocol: u32,
        #[serde(default)]
        simpipe: String,
        #[serde(default)]
        python: String,
        #[serde(default)]
        numpy: String,
    },
    /// Cycles simulated and instructions committed so far.
    Progress {
        #[serde(default)]
        cycle: u64,
        #[serde(default)]
        insts: u64,
    },
    /// Guest output, the next increment (base64).
    Stdout {
        #[serde(default)]
        b64: String,
    },
    /// A Python warning (usually `PythonComponentWarning`).
    Warning {
        #[serde(default)]
        category: String,
        #[serde(default)]
        message: String,
    },
    /// Statistics: `SimStats` (CPU), a `LaunchStats` (GPU), or
    /// `{"insts": N, "seconds": S}` (exec). Periodic, and always at the end.
    Stats {
        #[serde(default)]
        stats: serde_json::Value,
    },
    /// Downloaded GPU buffers (at the end).
    Buffers {
        #[serde(default)]
        data: Vec<BufferData>,
    },
    /// Files written to `out_dir`.
    Files {
        #[serde(default)]
        written: Vec<String>,
    },
    /// The run failed. `kind`: component, config, program, protocol or internal.
    Error {
        #[serde(default)]
        kind: String,
        #[serde(default)]
        message: String,
        #[serde(default)]
        traceback: String,
    },
    /// Last line. `exit_code`: the guest's, if it exited.
    Done {
        #[serde(default)]
        exit_code: Option<i64>,
    },
    /// A line of the child's stderr (the client makes these; the child may
    /// also send them).
    Log {
        #[serde(default)]
        line: String,
    },
}

/// What a finished delegated run returns.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DelegateResult {
    /// The guest's exit code.
    pub exit_code: Option<i64>,
    /// The final `stats` event (`null` if none came).
    pub stats: serde_json::Value,
    /// Downloaded GPU buffers.
    pub buffers: Vec<BufferData>,
    /// Files written to `out_dir`.
    pub written: Vec<String>,
    /// `(category, message)` of every warning.
    pub warnings: Vec<(String, String)>,
    /// The child's Python and NumPy versions (from `hello`).
    pub python: String,
    pub numpy: String,
    /// All guest output.
    pub stdout: Vec<u8>,
    /// Whether the run was stopped by a cancel (its stats are partial).
    pub cancelled: bool,
}

impl DelegateResult {
    /// The contents of downloaded buffer `index` (empty if not downloaded).
    pub fn buffer(&self, index: usize) -> Vec<u8> {
        self.buffers.iter().find(|b| b.index == index).and_then(|b| util::b64_decode(&b.b64).ok()).unwrap_or_default()
    }
}

/// Run `req` in the managed environment ([`super::python_exe`]).
pub fn delegate(
    req: &DelegateRequest,
    on: &mut dyn FnMut(DelegateEvent),
    cancel: &AtomicBool,
) -> SimResult<DelegateResult> {
    if let Some((env, bin)) = super::needs_upgrade() {
        return Err(SimError::Config(super::upgrade_message(&env, &bin)));
    }
    let py = super::python_exe().ok_or_else(|| {
        SimError::Config(
            "Python mode is off or its environment is missing; turn it on with `simpipe python enable` \
             (or Settings > Python components in the app)"
                .into(),
        )
    })?;
    delegate_with(&py, req, on, cancel)
}

fn internal(msg: impl Into<String>) -> SimError {
    SimError::Other(msg.into())
}

/// Run `req` with interpreter `python` (which must have the simpipe
/// package). `on` sees every event as it arrives, stderr lines as `Log`.
/// Setting `cancel` asks the child to stop (partial stats follow), and
/// kills it after a grace period.
pub fn delegate_with(
    python: &Path,
    req: &DelegateRequest,
    on: &mut dyn FnMut(DelegateEvent),
    cancel: &AtomicBool,
) -> SimResult<DelegateResult> {
    delegate_inner(python, req, on, cancel, EXIT_GRACE)
}

fn delegate_inner(
    python: &Path,
    req: &DelegateRequest,
    on: &mut dyn FnMut(DelegateEvent),
    cancel: &AtomicBool,
    exit_grace: Duration,
) -> SimResult<DelegateResult> {
    // Ctrl-C reaches the caller only, which sends the cancel below.
    let mut cmd = util::command_without_ctrl_c(python);
    cmd.args(["-I", "-m", "simpipe", "delegate"]).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
    for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"] {
        if std::env::var_os(v).is_none() {
            cmd.env(v, "1");
        }
    }
    cmd.env("PYTHONUTF8", "1").env("PYTHONIOENCODING", "utf-8");
    let mut child = cmd
        .spawn()
        .map_err(|e| internal(format!("cannot start the Python environment ({}): {e}", python.display())))?;

    // stdin: a writer thread owns it, so a large request never blocks the
    // loop below, and stdin stays open until this function returns.
    let (wtx, wrx) = mpsc::channel::<Vec<u8>>();
    let mut stdin = child.stdin.take().unwrap();
    let writer = std::thread::spawn(move || {
        for chunk in wrx {
            if stdin.write_all(&chunk).and_then(|_| stdin.flush()).is_err() {
                break;
            }
        }
    });
    let mut line = serde_json::to_vec(req).map_err(|e| internal(e.to_string()))?;
    line.push(b'\n');
    let _ = wtx.send(line);

    let (tx, rx) = mpsc::channel();
    let t_out = util::pump_lines(child.stdout.take().unwrap(), false, tx.clone());
    let t_err = util::pump_lines(child.stderr.take().unwrap(), true, tx);

    let start = Instant::now();
    let mut res = DelegateResult::default();
    let mut log: Vec<String> = Vec::new();
    let mut hello = false;
    let mut done = false;
    let mut done_at: Option<Instant> = None;
    let mut error: Option<(String, String, String)> = None;
    let mut cancel_sent: Option<Instant> = None;
    let mut killed: Option<&'static str> = None;
    let mut status: Option<std::process::ExitStatus> = None;
    let mut exited: Option<Instant> = None;
    let mut disconnected = false;
    loop {
        match rx.recv_timeout(Duration::from_millis(20)) {
            Ok(Line::Err(s)) => {
                if log.len() == KEEP_LOG {
                    log.remove(0);
                }
                log.push(s.clone());
                on(DelegateEvent::Log { line: s });
            }
            Ok(Line::Out(s)) => {
                if s.trim().is_empty() {
                    continue;
                }
                let ev: DelegateEvent = match serde_json::from_str::<serde_json::Value>(&s) {
                    Ok(v) => match serde_json::from_value(v) {
                        Ok(ev) => ev,
                        // An event type from a newer protocol: ignore it.
                        Err(_) => continue,
                    },
                    Err(_) => {
                        // Not protocol output; keep it as a log line.
                        on(DelegateEvent::Log { line: s });
                        continue;
                    }
                };
                match &ev {
                    DelegateEvent::Hello { protocol, simpipe, python, numpy } => {
                        hello = true;
                        res.python = python.clone();
                        res.numpy = numpy.clone();
                        if *protocol != PROTOCOL || simpipe != &req.simpipe {
                            error = Some((
                                "protocol".into(),
                                format!(
                                    "the Python environment has simpipe {simpipe} (protocol {protocol}), but this is \
                                     simpipe {} (protocol {PROTOCOL}): update it with `simpipe python enable --upgrade`",
                                    req.simpipe
                                ),
                                String::new(),
                            ));
                        }
                    }
                    DelegateEvent::Stdout { b64 } => {
                        res.stdout.extend(util::b64_decode(b64).unwrap_or_default());
                    }
                    DelegateEvent::Warning { category, message } => {
                        res.warnings.push((category.clone(), message.clone()));
                    }
                    DelegateEvent::Stats { stats } => res.stats = stats.clone(),
                    DelegateEvent::Buffers { data } => res.buffers.extend(data.iter().cloned()),
                    DelegateEvent::Files { written } => res.written.extend(written.iter().cloned()),
                    DelegateEvent::Error { kind, message, traceback } => {
                        if error.is_none() {
                            error = Some((kind.clone(), message.clone(), traceback.clone()));
                        }
                    }
                    DelegateEvent::Done { exit_code } => {
                        done = true;
                        done_at = Some(Instant::now());
                        res.exit_code = *exit_code;
                    }
                    DelegateEvent::Progress { .. } | DelegateEvent::Log { .. } => {}
                }
                on(ev);
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                disconnected = true;
                break;
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
        }
        // The child has exited: read what is left, but don't wait forever
        // for pipes a grandchild may hold open.
        if exited.is_none() {
            if let Ok(Some(st)) = child.try_wait() {
                status = Some(st);
                exited = Some(Instant::now());
            }
        }
        if exited.is_some_and(|t| t.elapsed() > Duration::from_secs(1)) {
            break;
        }
        if exited.is_none() && done_at.is_some_and(|t| t.elapsed() > exit_grace) {
            // Finished, but the process does not end: stop it (the results
            // are complete).
            util::kill_and_wait(&mut child);
            status = child.try_wait().ok().flatten();
            exited = Some(Instant::now());
            continue;
        }
        if killed.is_some() {
            continue;
        }
        if !hello && start.elapsed() > HELLO_TIMEOUT {
            util::kill_and_wait(&mut child);
            killed = Some("timeout");
            exited = Some(Instant::now());
            continue;
        }
        if cancel.load(Ordering::Relaxed) {
            match cancel_sent {
                None => {
                    let _ = wtx.send(b"{\"t\":\"cancel\"}\n".to_vec());
                    cancel_sent = Some(Instant::now());
                    res.cancelled = true;
                }
                Some(t) if t.elapsed() > CANCEL_GRACE && !done => {
                    util::kill_and_wait(&mut child);
                    killed = Some("cancel");
                    exited = Some(Instant::now());
                }
                _ => {}
            }
        }
    }
    if status.is_none() {
        status = child.wait().ok();
    }
    drop(wtx);
    if disconnected {
        let _ = (t_out.join(), t_err.join());
    }
    let _ = writer.join();

    match killed {
        Some("timeout") => {
            return Err(internal(format!(
                "the Python environment did not start within {} s ({}){}",
                HELLO_TIMEOUT.as_secs(),
                python.display(),
                log_tail(&log)
            )))
        }
        Some(_) => {
            res.cancelled = true;
            return Ok(res);
        }
        None => {}
    }
    if let Some((kind, message, traceback)) = error {
        let mut text = message;
        if !traceback.is_empty() && matches!(kind.as_str(), "component" | "internal") {
            text = format!("{text}\n{}", traceback.trim_end());
        }
        // The child's error kinds: a simulation error (an illegal
        // instruction, a fault) is reported as the engine reports it.
        return Err(match kind.as_str() {
            "config" | "protocol" => SimError::Config(text),
            "program" => SimError::Load(text),
            _ => SimError::Other(text),
        });
    }
    if !done {
        let how = match status {
            Some(st) => describe_status(st),
            None => "unknown status".into(),
        };
        if res.cancelled {
            return Ok(res);
        }
        return Err(internal(format!("the Python environment process exited unexpectedly ({how}){}", log_tail(&log))));
    }
    Ok(res)
}

fn log_tail(log: &[String]) -> String {
    if log.is_empty() {
        String::new()
    } else {
        format!(":\n{}", log.join("\n"))
    }
}

fn describe_status(st: std::process::ExitStatus) -> String {
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(sig) = st.signal() {
            return format!("signal {sig}");
        }
    }
    match st.code() {
        Some(c) => format!("exit status {c}"),
        None => st.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_wire_format() {
        let mut r = DelegateRequest {
            config: serde_json::json!({"preset": "x"}),
            program: DelegateProgram::Path { path: "p.elf".into() },
            ..Default::default()
        };
        r.files.insert("/in".into(), "/host/in".into());
        r.python_units = vec![("mac".into(), "python:m:Mac".into(), "/c".into())];
        r.gpu = Some(DelegateGpu {
            kernel: DelegateKernel::Path { path: "k.simt".into() },
            name: None,
            grid: [1, 1, 1],
            block: [32, 1, 1],
            cooperative: false,
            plan: GpuPlan {
                buffers: vec![PlanBuffer { bytes: 8, init_b64: util::b64_encode(&[1, 2]), download: true }],
                params: vec![PlanParam::Buffer { buffer: 0 }, PlanParam::U32 { u32: 7 }],
            },
        });
        let v = serde_json::to_value(&r).unwrap();
        assert_eq!(v["protocol"], 1);
        assert_eq!(v["kind"], "cpu");
        assert_eq!(v["mode"], "run");
        assert_eq!(v["program"], serde_json::json!({"path": "p.elf"}));
        assert_eq!(v["python_units"], serde_json::json!([["mac", "python:m:Mac", "/c"]]));
        assert_eq!(v["gpu"]["kernel"], serde_json::json!({"path": "k.simt"}));
        assert_eq!(v["gpu"]["plan"]["params"], serde_json::json!([{"buffer": 0}, {"u32": 7}]));
        let back: DelegateRequest = serde_json::from_value(v).unwrap();
        assert_eq!(back, r);
        let asm = serde_json::to_value(DelegateProgram::Asm { asm: "nop".into() }).unwrap();
        assert_eq!(asm, serde_json::json!({"asm": "nop"}));
    }

    #[test]
    fn events_parse_from_the_wire() {
        let ev: DelegateEvent =
            serde_json::from_str(r#"{"t":"hello","protocol":1,"simpipe":"0.1.7","python":"3.12.1","numpy":"2.1.0"}"#)
                .unwrap();
        assert!(matches!(ev, DelegateEvent::Hello { protocol: 1, .. }));
        let ev: DelegateEvent = serde_json::from_str(r#"{"t":"done","exit_code":null}"#).unwrap();
        assert_eq!(ev, DelegateEvent::Done { exit_code: None });
        let ev: DelegateEvent = serde_json::from_str(r#"{"t":"progress","cycle":5,"insts":3}"#).unwrap();
        assert_eq!(ev, DelegateEvent::Progress { cycle: 5, insts: 3 });
        assert!(serde_json::from_str::<DelegateEvent>(r#"{"t":"future"}"#).is_err());
    }

    /// A fake child (a shell script) exercises the client without Python.
    #[cfg(unix)]
    fn fake(dir: &Path, body: &str) -> std::path::PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let p = dir.join("python");
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(&p, format!("#!/bin/sh\n{body}\n")).unwrap();
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
        p
    }

    #[cfg(unix)]
    fn tmp(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("simpipe-deleg-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    #[cfg(unix)]
    #[test]
    fn client_handles_a_well_behaved_child() {
        let v = super::super::VERSION;
        let py = fake(
            &tmp("ok"),
            &format!(
                r#"read req
echo '{{"t":"hello","protocol":1,"simpipe":"{v}","python":"3.12","numpy":"2.0"}}'
echo 'user noise on stderr' >&2
printf '{{"t":"stdout","b64":"aGk="}}\r\n'
echo '{{"t":"progress","cycle":10,"insts":4}}'
echo '{{"t":"warning","category":"PythonComponentWarning","message":"slow"}}'
echo '{{"t":"stats","stats":{{"cycles":10}}}}'
echo '{{"t":"buffers","data":[{{"index":1,"b64":"AQI="}}]}}'
echo '{{"t":"done","exit_code":0}}'"#
            ),
        );
        let mut events = Vec::new();
        let r =
            delegate_with(&py, &DelegateRequest::default(), &mut |e| events.push(e), &AtomicBool::new(false)).unwrap();
        assert_eq!(r.stdout, b"hi");
        assert_eq!(r.exit_code, Some(0));
        assert_eq!(r.stats, serde_json::json!({"cycles": 10}));
        assert_eq!(r.buffer(1), vec![1, 2]);
        assert!(r.buffer(0).is_empty());
        assert_eq!(r.warnings.len(), 1);
        assert!(events.iter().any(|e| matches!(e, DelegateEvent::Log { line } if line == "user noise on stderr")));
        assert!(events.iter().any(|e| matches!(e, DelegateEvent::Progress { cycle: 10, insts: 4 })));
    }

    #[cfg(unix)]
    #[test]
    fn client_reports_a_crash_with_the_log() {
        let py = fake(&tmp("crash"), "read req\necho 'Traceback: boom' >&2\nexit 7");
        let e = delegate_with(&py, &DelegateRequest::default(), &mut |_| {}, &AtomicBool::new(false)).unwrap_err();
        let msg = e.to_string();
        assert!(msg.contains("exited unexpectedly (exit status 7)"), "{msg}");
        assert!(msg.contains("Traceback: boom"), "{msg}");
    }

    #[cfg(unix)]
    #[test]
    fn client_rejects_a_version_mismatch_and_maps_errors() {
        let py = fake(
            &tmp("ver"),
            r#"read req
echo '{"t":"hello","protocol":1,"simpipe":"0.0.1","python":"3","numpy":""}'
echo '{"t":"done","exit_code":null}'
exit 3"#,
        );
        let e = delegate_with(&py, &DelegateRequest::default(), &mut |_| {}, &AtomicBool::new(false)).unwrap_err();
        assert!(matches!(e, SimError::Config(ref m) if m.contains("--upgrade")), "{e}");
        let v = super::super::VERSION;
        let py = fake(
            &tmp("err"),
            &format!(
                r#"read req
echo '{{"t":"hello","protocol":1,"simpipe":"{v}","python":"3","numpy":""}}'
echo '{{"t":"error","kind":"component","message":"mac failed","traceback":"Traceback (most recent call last)"}}'
echo '{{"t":"done","exit_code":null}}'
exit 2"#
            ),
        );
        let e = delegate_with(&py, &DelegateRequest::default(), &mut |_| {}, &AtomicBool::new(false)).unwrap_err();
        let m = e.to_string();
        assert!(m.contains("mac failed") && m.contains("Traceback"), "{m}");
        // A simulation error reads as it does in a local run.
        let py = fake(
            &tmp("simerr"),
            &format!(
                r#"read req
echo '{{"t":"hello","protocol":1,"simpipe":"{v}","python":"3","numpy":""}}'
echo '{{"t":"error","kind":"simulation","message":"illegal instruction 0x0 at pc 0x10078","traceback":"Traceback"}}'
echo '{{"t":"done","exit_code":null}}'
exit 2"#
            ),
        );
        let e = delegate_with(&py, &DelegateRequest::default(), &mut |_| {}, &AtomicBool::new(false)).unwrap_err();
        assert_eq!(e.to_string(), "illegal instruction 0x0 at pc 0x10078");
    }

    /// A child that sent `done` but never exits (an `atexit` handler that
    /// blocks) is stopped after the exit grace; its results stand.
    #[cfg(unix)]
    #[test]
    fn a_child_that_does_not_exit_after_done_is_stopped() {
        let v = super::super::VERSION;
        let py = fake(
            &tmp("noexit"),
            &format!(
                r#"read req
echo '{{"t":"hello","protocol":1,"simpipe":"{v}","python":"3","numpy":""}}'
echo '{{"t":"stats","stats":{{"cycles":5}}}}'
echo '{{"t":"done","exit_code":0}}'
exec sleep 30"#
            ),
        );
        let t = Instant::now();
        let r = delegate_inner(
            &py,
            &DelegateRequest::default(),
            &mut |_| {},
            &AtomicBool::new(false),
            Duration::from_millis(300),
        )
        .unwrap();
        assert!(t.elapsed() < Duration::from_secs(10), "{:?}", t.elapsed());
        assert_eq!((r.exit_code, r.cancelled), (Some(0), false));
        assert_eq!(r.stats, serde_json::json!({"cycles": 5}));
    }

    #[cfg(unix)]
    #[test]
    fn cancel_asks_then_kills() {
        let v = super::super::VERSION;
        // Ignores the cancel line: killed after the grace period.
        let py = fake(
            &tmp("cancel"),
            &format!(
                r#"read req
echo '{{"t":"hello","protocol":1,"simpipe":"{v}","python":"3","numpy":""}}'
sleep 30"#
            ),
        );
        let cancel = AtomicBool::new(false);
        let t = Instant::now();
        let r = delegate_with(
            &py,
            &DelegateRequest::default(),
            &mut |e| {
                if matches!(e, DelegateEvent::Hello { .. }) {
                    cancel.store(true, Ordering::Relaxed);
                }
            },
            &cancel,
        )
        .unwrap();
        assert!(r.cancelled);
        assert!(t.elapsed() < Duration::from_secs(10));
        // Honours it: partial stats, then done.
        let py = fake(
            &tmp("cancel2"),
            &format!(
                r#"read req
echo '{{"t":"hello","protocol":1,"simpipe":"{v}","python":"3","numpy":""}}'
read c
echo '{{"t":"stats","stats":{{"partial":true}}}}'
echo '{{"t":"done","exit_code":null}}'"#
            ),
        );
        let cancel = AtomicBool::new(true);
        let r = delegate_with(&py, &DelegateRequest::default(), &mut |_| {}, &cancel).unwrap();
        assert!(r.cancelled);
        assert_eq!(r.stats, serde_json::json!({"partial": true}));
    }
}

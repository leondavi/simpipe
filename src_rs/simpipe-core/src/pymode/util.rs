//! Small std-only helpers for Python mode: base64 and child processes.

use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

// ------------------------------------------------------------------ base64

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Standard base64 with padding.
pub fn b64_encode(data: &[u8]) -> String {
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b = [chunk[0], *chunk.get(1).unwrap_or(&0), *chunk.get(2).unwrap_or(&0)];
        let n = (b[0] as u32) << 16 | (b[1] as u32) << 8 | b[2] as u32;
        out.push(B64[(n >> 18) as usize & 63] as char);
        out.push(B64[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 { B64[(n >> 6) as usize & 63] as char } else { '=' });
        out.push(if chunk.len() > 2 { B64[n as usize & 63] as char } else { '=' });
    }
    out
}

/// Decode standard base64 (padding optional, whitespace ignored).
pub fn b64_decode(text: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(text.len() / 4 * 3);
    let (mut acc, mut bits) = (0u32, 0u32);
    for c in text.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' => break,
            b' ' | b'\n' | b'\r' | b'\t' => continue,
            _ => return Err(format!("invalid base64 character `{}`", c as char)),
        };
        acc = acc << 6 | v as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    Ok(out)
}

// --------------------------------------------------------- child processes

/// Spawn children without a console window (set by the desktop app on
/// Windows, where every console child would flash a window). The CLI leaves
/// it off: its children share its console, so Ctrl-C reaches them.
static NO_CONSOLE: AtomicBool = AtomicBool::new(false);

/// Spawn Python-mode children without a console window (Windows; no effect
/// elsewhere). The desktop app calls this once at start.
pub fn set_no_console_window(on: bool) {
    NO_CONSOLE.store(on, Ordering::Relaxed);
}

/// A `Command` for `program`, with the console rule applied.
pub fn command(program: &Path) -> Command {
    #[allow(unused_mut)]
    let mut c = Command::new(program);
    #[cfg(windows)]
    if NO_CONSOLE.load(Ordering::Relaxed) {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    c
}

/// [`command`] for a child that does not get the console's Ctrl-C: on Unix
/// it leads a process group of its own (the terminal signals the
/// foreground group only), on Windows it starts a new process group (which
/// has Ctrl-C disabled). The caller turns an interrupt into a request to
/// stop (the delegation protocol's cancel); a child whose parent dies still
/// sees the end of its standard input.
pub fn command_without_ctrl_c(program: &Path) -> Command {
    let mut c = command(program);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        c.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let no_window = if NO_CONSOLE.load(Ordering::Relaxed) { CREATE_NO_WINDOW } else { 0 };
        c.creation_flags(CREATE_NEW_PROCESS_GROUP | no_window);
    }
    c
}

/// A line of child output, from standard output or standard error.
pub enum Line {
    Out(String),
    Err(String),
}

/// Forward every line read from `r` into `tx` (a trailing `\r` trimmed),
/// tagged by `err`. Ends at EOF or when the receiver has gone.
pub fn pump_lines(r: impl Read + Send + 'static, err: bool, tx: mpsc::Sender<Line>) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let mut br = BufReader::new(r);
        let mut buf = Vec::new();
        loop {
            buf.clear();
            match br.read_until(b'\n', &mut buf) {
                Ok(0) | Err(_) => break,
                Ok(_) => {
                    while matches!(buf.last(), Some(b'\n' | b'\r')) {
                        buf.pop();
                    }
                    let s = String::from_utf8_lossy(&buf).into_owned();
                    if tx.send(if err { Line::Err(s) } else { Line::Out(s) }).is_err() {
                        break;
                    }
                }
            }
        }
    })
}

/// Why a child run stopped early.
#[derive(Debug, PartialEq, Eq)]
pub enum Stopped {
    Cancelled,
    TimedOut,
}

/// Kill a child and reap it (no zombies). Errors are ignored: it may have
/// exited already.
pub fn kill_and_wait(child: &mut Child) {
    let _ = child.kill();
    let _ = child.wait();
}

/// Put the child `cmd` starts at the head of a process group of its own
/// (Unix), so [`kill_tree`] can stop it together with the processes it
/// started (`python -m venv` runs `ensurepip` in a child of its own). The
/// child then no longer gets the terminal's Ctrl-C: the caller turns that
/// into a cancel (see `simpipe python enable`).
fn own_group(cmd: &mut Command) {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    #[cfg(not(unix))]
    let _ = cmd;
}

#[cfg(unix)]
extern "C" {
    fn kill(pid: i32, sig: i32) -> i32;
}

/// Kill a child started with [`own_group`] and everything it started, then
/// reap it (no zombies).
fn kill_tree(child: &mut Child) {
    #[cfg(unix)]
    if let Ok(pgid) = i32::try_from(child.id()) {
        // SAFETY: `kill` takes no pointers; a negative pid names the child's
        // process group, which exists at least until the child is reaped
        // below.
        unsafe {
            kill(-pgid, 9);
        }
    }
    #[cfg(windows)]
    {
        // The child's descendants first (taskkill walks the tree from it).
        let _ = command(Path::new("taskkill"))
            .args(["/T", "/F", "/PID", &child.id().to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    kill_and_wait(child);
}

/// After the child exits, how long to keep reading output that its own
/// children may still write before they are stopped.
const AFTER_EXIT: Duration = Duration::from_secs(2);

/// Run `cmd` with its output piped, calling `on_line` for every line of
/// standard output and standard error as it arrives. Stops (killing and
/// reaping the child and the processes it started) when `cancel` is set or
/// after `timeout`.
pub fn run_lines(
    cmd: &mut Command,
    timeout: Duration,
    cancel: &AtomicBool,
    on_line: &mut dyn FnMut(&Line),
) -> Result<Result<ExitStatus, Stopped>, String> {
    cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    own_group(cmd);
    let mut child = cmd.spawn().map_err(|e| format!("cannot start {:?}: {e}", cmd.get_program()))?;
    let (tx, rx) = mpsc::channel();
    let t_out = pump_lines(child.stdout.take().unwrap(), false, tx.clone());
    let t_err = pump_lines(child.stderr.take().unwrap(), true, tx);
    let start = Instant::now();
    let mut status = None;
    let mut exited: Option<Instant> = None;
    loop {
        match rx.recv_timeout(Duration::from_millis(25)) {
            Ok(line) => on_line(&line),
            // Both readers finished: the child closed its output.
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                if status.is_none() {
                    status = Some(child.wait().map_err(|e| e.to_string())?);
                }
                let _ = (t_out.join(), t_err.join());
                return Ok(Ok(status.unwrap()));
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
        }
        match exited {
            None => {
                if cancel.load(Ordering::Relaxed) {
                    kill_tree(&mut child);
                    return Ok(Err(Stopped::Cancelled));
                }
                if start.elapsed() > timeout {
                    kill_tree(&mut child);
                    return Ok(Err(Stopped::TimedOut));
                }
                if let Ok(Some(st)) = child.try_wait() {
                    status = Some(st);
                    exited = Some(Instant::now());
                }
            }
            Some(t) if t.elapsed() > AFTER_EXIT || cancel.load(Ordering::Relaxed) => {
                // Exited, but processes it started keep the pipes open:
                // stop them, and stop reading. The readers end with them
                // (or with the process); waiting for them could block.
                #[cfg(unix)]
                if let Ok(pgid) = i32::try_from(child.id()) {
                    // SAFETY: as in `kill_tree`; the group outlives its
                    // leader while members remain.
                    unsafe {
                        kill(-pgid, 9);
                    }
                }
                return Ok(Ok(status.unwrap()));
            }
            Some(_) => {}
        }
    }
}

/// Total size in bytes of the files below `dir` (links not followed).
pub fn dir_bytes(dir: &Path) -> u64 {
    let mut total = 0;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let Ok(md) = e.path().symlink_metadata() else { continue };
            if md.is_dir() {
                stack.push(e.path());
            } else {
                total += md.len();
            }
        }
    }
    total
}

/// Whether process `pid` is alive (best effort; unknown counts as alive).
pub fn pid_alive(pid: u32) -> bool {
    if pid == std::process::id() {
        return true;
    }
    #[cfg(unix)]
    {
        match Command::new("kill").args(["-0", &pid.to_string()]).stderr(Stdio::null()).status() {
            Ok(st) => st.success(),
            Err(_) => true,
        }
    }
    #[cfg(windows)]
    {
        let out = command(Path::new("tasklist"))
            .args(["/FI", &format!("PID eq {pid}"), "/NH", "/FO", "CSV"])
            .stderr(Stdio::null())
            .output();
        match out {
            Ok(o) => String::from_utf8_lossy(&o.stdout).contains(&format!("\"{pid}\"")),
            Err(_) => true,
        }
    }
    #[cfg(not(any(unix, windows)))]
    {
        true
    }
}

/// Seconds since the Unix epoch.
pub fn unix_now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_round_trips() {
        for (raw, enc) in [("", ""), ("f", "Zg=="), ("fo", "Zm8="), ("foo", "Zm9v"), ("foob", "Zm9vYg==")] {
            assert_eq!(b64_encode(raw.as_bytes()), enc);
            assert_eq!(b64_decode(enc).unwrap(), raw.as_bytes());
        }
        let all: Vec<u8> = (0..=255).collect();
        assert_eq!(b64_decode(&b64_encode(&all)).unwrap(), all);
        assert!(b64_decode("a*b").is_err());
    }

    #[cfg(unix)]
    fn sh(script: &str) -> Command {
        let mut c = Command::new("/bin/sh");
        c.args(["-c", script]);
        c
    }

    /// Whether process `pid` is gone (polled briefly: a killed process is
    /// reaped by its new parent).
    #[cfg(unix)]
    fn gone(pid: u32) -> bool {
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_secs(5) {
            // SAFETY: no pointers.
            if unsafe { kill(pid as i32, 0) } != 0 {
                return true;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        false
    }

    #[cfg(unix)]
    #[test]
    fn a_child_filling_both_pipes_does_not_block() {
        let never = AtomicBool::new(false);
        let (mut out, mut err) = (0, 0);
        let script = "i=0; while [ $i -lt 20000 ]; do echo out$i; echo err$i >&2; i=$((i+1)); done";
        let r = run_lines(&mut sh(script), Duration::from_secs(60), &never, &mut |l| match l {
            Line::Out(_) => out += 1,
            Line::Err(_) => err += 1,
        })
        .unwrap();
        assert!(r.unwrap().success());
        assert_eq!((out, err), (20000, 20000));
    }

    #[cfg(unix)]
    #[test]
    fn a_grandchild_holding_the_pipes_is_stopped_soon_after_the_child_exits() {
        let never = AtomicBool::new(false);
        let mut pid = 0;
        let t0 = Instant::now();
        let r = run_lines(&mut sh("sleep 30 & echo $!"), Duration::from_secs(600), &never, &mut |l| {
            if let Line::Out(s) = l {
                pid = s.trim().parse().unwrap();
            }
        })
        .unwrap();
        assert!(r.unwrap().success());
        assert!(t0.elapsed() < Duration::from_secs(10), "returned after {:?}", t0.elapsed());
        assert!(pid > 0 && gone(pid), "the grandchild {pid} still runs");
    }

    #[cfg(unix)]
    #[test]
    fn a_cancel_stops_the_child_and_its_children() {
        let cancel = AtomicBool::new(false);
        let mut pid = 0;
        let t0 = Instant::now();
        let r = run_lines(&mut sh("sleep 30 & echo $!; wait"), Duration::from_secs(600), &cancel, &mut |l| {
            if let Line::Out(s) = l {
                pid = s.trim().parse().unwrap();
                cancel.store(true, Ordering::Relaxed);
            }
        })
        .unwrap();
        assert_eq!(r, Err(Stopped::Cancelled));
        assert!(t0.elapsed() < Duration::from_secs(10), "returned after {:?}", t0.elapsed());
        assert!(pid > 0 && gone(pid), "the grandchild {pid} still runs");
    }

    #[cfg(unix)]
    #[test]
    fn a_timeout_stops_the_child() {
        let never = AtomicBool::new(false);
        let t0 = Instant::now();
        let r = run_lines(&mut sh("exec sleep 30"), Duration::from_millis(300), &never, &mut |_| {}).unwrap();
        assert_eq!(r, Err(Stopped::TimedOut));
        assert!(t0.elapsed() < Duration::from_secs(10));
    }
}

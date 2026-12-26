//! Ctrl-C, SIGTERM and SIGHUP (Windows: Ctrl-C, Ctrl-Break and closing the
//! console) during a step that owns child processes and half-made files,
//! such as `simpipe python enable` or a run delegated to the Python
//! environment: the first one sets [`CANCEL`], so the step stops its
//! children and removes what it made; a second one ends the process at
//! once. Local simulations keep the default behaviour (they own neither).

use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};

/// Set by the first interrupt while [`Guard`] is alive.
pub static CANCEL: AtomicBool = AtomicBool::new(false);
/// The signal that set [`CANCEL`] (Unix numbering; 2 for Ctrl-C).
static SIGNAL: AtomicI32 = AtomicI32::new(0);
/// The step has cleaned up (Windows: a console close waits for it).
static FINISHED: AtomicBool = AtomicBool::new(false);

/// Interrupts cancel instead of killing until this is dropped.
pub struct Guard(());

impl Guard {
    pub fn install() -> Guard {
        CANCEL.store(false, Ordering::SeqCst);
        FINISHED.store(false, Ordering::SeqCst);
        imp::install();
        Guard(())
    }

    /// The exit status for the interrupt that cancelled the step (128 plus
    /// the signal number, as a shell reports it), if one did.
    pub fn exit_status(&self) -> Option<u8> {
        CANCEL.load(Ordering::SeqCst).then(|| 128 + SIGNAL.load(Ordering::SeqCst).clamp(1, 127) as u8)
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        FINISHED.store(true, Ordering::SeqCst);
        imp::restore();
    }
}

#[cfg(unix)]
mod imp {
    use super::{CANCEL, SIGNAL};
    use std::sync::atomic::Ordering;

    const SIGHUP: i32 = 1;
    const SIGINT: i32 = 2;
    const SIGTERM: i32 = 15;
    const SIG_DFL: usize = 0;

    extern "C" {
        fn signal(sig: i32, handler: usize) -> usize;
        fn raise(sig: i32) -> i32;
    }

    /// Async-signal-safe: atomics, `signal` and `raise` only.
    extern "C" fn on_signal(sig: i32) {
        if CANCEL.swap(true, Ordering::SeqCst) {
            // The second interrupt: the default action (termination).
            // SAFETY: both are async-signal-safe and take no pointers.
            unsafe {
                signal(sig, SIG_DFL);
                raise(sig);
            }
            return;
        }
        SIGNAL.store(sig, Ordering::SeqCst);
    }

    pub fn install() {
        for s in [SIGHUP, SIGINT, SIGTERM] {
            // SAFETY: `on_signal` has the handler signature and does only
            // async-signal-safe work.
            unsafe {
                signal(s, on_signal as extern "C" fn(i32) as usize);
            }
        }
    }

    pub fn restore() {
        for s in [SIGHUP, SIGINT, SIGTERM] {
            // SAFETY: restores the default action.
            unsafe {
                signal(s, SIG_DFL);
            }
        }
    }
}

#[cfg(windows)]
mod imp {
    use super::{CANCEL, FINISHED, SIGNAL};
    use std::sync::atomic::Ordering;
    use std::time::{Duration, Instant};

    const CTRL_C_EVENT: u32 = 0;
    const CTRL_BREAK_EVENT: u32 = 1;
    const CTRL_CLOSE_EVENT: u32 = 2;

    #[link(name = "kernel32")]
    extern "system" {
        fn SetConsoleCtrlHandler(handler: Option<unsafe extern "system" fn(u32) -> i32>, add: i32) -> i32;
    }

    /// Runs on a thread of its own, which the system creates for the event.
    unsafe extern "system" fn on_event(ev: u32) -> i32 {
        match ev {
            CTRL_C_EVENT | CTRL_BREAK_EVENT => {
                if CANCEL.swap(true, Ordering::SeqCst) {
                    return 0; // the second one: the default handler ends the process
                }
                SIGNAL.store(if ev == CTRL_C_EVENT { 2 } else { 21 }, Ordering::SeqCst);
                1
            }
            CTRL_CLOSE_EVENT => {
                // The process ends when this returns (or after about 5 s):
                // give the step a moment to stop its children and clean up.
                CANCEL.store(true, Ordering::SeqCst);
                SIGNAL.store(1, Ordering::SeqCst);
                let t0 = Instant::now();
                while !FINISHED.load(Ordering::SeqCst) && t0.elapsed() < Duration::from_secs(4) {
                    std::thread::sleep(Duration::from_millis(20));
                }
                0
            }
            _ => 0,
        }
    }

    pub fn install() {
        // SAFETY: registers a handler with the right signature.
        unsafe {
            SetConsoleCtrlHandler(Some(on_event), 1);
        }
    }

    pub fn restore() {
        // SAFETY: removes the handler registered by `install`.
        unsafe {
            SetConsoleCtrlHandler(Some(on_event), 0);
        }
    }
}

#[cfg(not(any(unix, windows)))]
mod imp {
    pub fn install() {}
    pub fn restore() {}
}

//! Simulated time as a guest program sees it.
//!
//! Programs read time through the cycle and time counters (RISC-V `cycle`,
//! `mcycle`, `time`; x86 `rdtsc`) and through the time system calls
//! (`clock_gettime`, `gettimeofday`, `time`, `times`, `sysinfo`). All of them
//! come from one [`GuestClock`] per process, which counts *core cycles*:
//!
//! * In a timing simulation the clock follows the simulated core clock while
//!   the instruction stream feeds the timing model. An instruction observes
//!   the cycle in which the core's fetch stage first asks the functional
//!   frontend for it (the frontend executes an instruction at that moment;
//!   see [`crate::cpu::ThreadCtx`]). That is before an instruction-cache
//!   miss on the instruction is served, and earlier than the cycle the
//!   instruction commits by at most the fetch-to-commit latency of the
//!   pipeline, so two reads in program order never go backwards and the
//!   difference of two reads far apart is the simulated time between them.
//! * Phases of a timing run that are executed without the timing model
//!   (`sim.fast_forward_insts`, `sim.warmup_insts`, skipping to the region of
//!   interest, the functional warming between sampled windows, the rest of
//!   the program after `sim.roi_only`'s region) advance the clock by one cycle
//!   per instruction.
//! * A functional run (no timing model at all) also counts one cycle per
//!   instruction, at 1 GHz: 1 instruction = 1 ns, as before.
//! * The threads of a multithreaded process ([`crate::threads`]) share the
//!   process's clock: the global cycle at each reading's fetch when timed,
//!   the instructions of all threads when untimed (plus the time that passes
//!   while every thread waits for a timer). Futex timeouts and sleeps are
//!   measured against it.
//!
//! Wall-clock and CPU-time values are cycles divided by the core frequency
//! (`freq_ghz`), computed in integer arithmetic, so every run is
//! deterministic: the same binary and configuration read the same values on
//! any host. Instruction counters (`instret`) always count instructions.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// The current cycle of a timing simulation, shared by the simulation (which
/// advances it) and the guest clocks of the programs it runs.
#[derive(Clone, Debug, Default)]
pub struct SimClock(Arc<AtomicU64>);

impl SimClock {
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the current core cycle.
    #[inline]
    pub fn set(&self, cycle: u64) {
        self.0.store(cycle, Ordering::Relaxed);
    }

    /// The current core cycle.
    #[inline]
    pub fn get(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }
}

/// One kHz-resolution core clock of 1 GHz: the functional default.
const FUNCTIONAL_KHZ: u64 = 1_000_000;

/// A process's clock: core cycles, and nanoseconds derived from them.
///
/// Its state is the cycle count and nanosecond count reached so far plus the
/// core frequency; [`GuestClock::save`] and [`GuestClock::restore`] carry it
/// across checkpoints.
#[derive(Clone, Debug)]
pub struct GuestClock {
    /// The timing simulation's clock, once attached.
    sim: Option<SimClock>,
    /// Following `sim` (timed) or the instruction count (untimed).
    timed: bool,
    /// Cycles counted before the current phase began.
    base: u64,
    /// Start of the current phase: an instruction count (untimed) or a
    /// simulation cycle (timed).
    start: u64,
    /// Core frequency in kHz.
    khz: u64,
    /// Nanoseconds at cycle `ns_origin` (the last frequency change or restore),
    /// so that a new frequency never moves time backwards.
    ns_base: u64,
    ns_origin: u64,
    /// The instructions executed by all threads of a multithreaded process,
    /// counted in place of the reading thread's own (see
    /// [`GuestClock::set_process_insts`]).
    process_insts: Option<u64>,
}

impl Default for GuestClock {
    fn default() -> Self {
        GuestClock {
            sim: None,
            timed: false,
            base: 0,
            start: 0,
            khz: FUNCTIONAL_KHZ,
            ns_base: 0,
            ns_origin: 0,
            process_insts: None,
        }
    }
}

/// Saved state of a [`GuestClock`] (see [`GuestClock::save`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClockState {
    pub cycles: u64,
    pub ns: u64,
    pub khz: u64,
}

impl GuestClock {
    /// Core cycles elapsed when the instruction after `instret` retired
    /// instructions reads the clock.
    #[inline]
    pub fn cycles(&self, instret: u64) -> u64 {
        let instret = self.process_insts.unwrap_or(instret);
        let run = match (&self.sim, self.timed) {
            (Some(s), true) => s.get().saturating_sub(self.start),
            _ => instret.saturating_sub(self.start),
        };
        self.base.saturating_add(run)
    }

    /// Nanoseconds elapsed (cycles divided by the core frequency), capped at
    /// the kernel's KTIME_MAX (2^63 - 1 ns).
    #[inline]
    pub fn ns(&self, instret: u64) -> u64 {
        let d = self.cycles(instret).saturating_sub(self.ns_origin) as u128;
        let ns = self.ns_base as u128 + d * 1_000_000 / self.khz as u128;
        ns.min(i64::MAX as u128) as u64
    }

    /// In a multithreaded process the threads share one clock: untimed
    /// phases count the instructions of all threads (`n` so far), set by the
    /// process before each instruction, instead of the reading thread's.
    pub fn set_process_insts(&mut self, n: Option<u64>) {
        self.process_insts = n;
    }

    /// Core frequency in kHz (the clock converts cycles to nanoseconds as
    /// `cycles * 10^6 / khz`).
    pub fn khz(&self) -> u64 {
        self.khz
    }

    /// The simulation cycle at which this clock reads `cycles`, while it
    /// follows the simulation clock (`None` when untimed).
    pub fn sim_cycle_of(&self, cycles: u64) -> Option<u64> {
        match (&self.sim, self.timed) {
            (Some(_), true) => Some(self.start.saturating_add(cycles.saturating_sub(self.base))),
            _ => None,
        }
    }

    /// Core frequency in GHz.
    pub fn freq_ghz(&self) -> f64 {
        self.khz as f64 / 1e6
    }

    /// Use a core clock of `ghz` from now on (time already elapsed is kept).
    pub fn set_freq_ghz(&mut self, ghz: f64, instret: u64) {
        self.ns_base = self.ns(instret);
        self.ns_origin = self.cycles(instret);
        self.khz = ((ghz * 1e6).round() as u64).max(1);
    }

    /// Attach a timing simulation's clock. The clock follows it once
    /// [`GuestClock::set_timed`] turns timing on.
    pub fn attach(&mut self, sim: SimClock, instret: u64) {
        self.set_timed(false, instret);
        self.sim = Some(sim);
    }

    /// Whether the clock follows the attached simulation clock.
    pub fn is_timed(&self) -> bool {
        self.timed
    }

    /// Follow the simulation clock (`on`) or count one cycle per instruction
    /// from now on. Turning timing on without an attached clock does nothing.
    pub fn set_timed(&mut self, on: bool, instret: u64) {
        let on = on && self.sim.is_some();
        if on == self.timed {
            return;
        }
        self.base = self.cycles(instret);
        self.timed = on;
        self.start = match &self.sim {
            Some(s) if on => s.get(),
            _ => instret,
        };
    }

    /// The clock's state after `instret` instructions.
    pub fn save(&self, instret: u64) -> ClockState {
        ClockState { cycles: self.cycles(instret), ns: self.ns(instret), khz: self.khz }
    }

    /// Continue from a saved state, untimed and detached, at `instret`
    /// instructions.
    pub fn restore(&mut self, st: ClockState, instret: u64) {
        *self = GuestClock {
            sim: None,
            timed: false,
            base: st.cycles,
            start: instret,
            khz: st.khz.max(1),
            ns_base: st.ns,
            ns_origin: st.cycles,
            process_insts: None,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn functional_clock_is_one_ns_per_instruction() {
        let c = GuestClock::default();
        assert_eq!((c.cycles(0), c.ns(0)), (0, 0));
        assert_eq!((c.cycles(123_456_789_012), c.ns(123_456_789_012)), (123_456_789_012, 123_456_789_012));
        assert_eq!(c.ns(u64::MAX), i64::MAX as u64);
    }

    #[test]
    fn timed_phases_follow_the_simulation_clock() {
        let sim = SimClock::new();
        let mut c = GuestClock::default();
        c.set_freq_ghz(2.0, 0);
        // 1000 untimed instructions: 1000 cycles = 500 ns at 2 GHz.
        c.attach(sim.clone(), 0);
        assert_eq!((c.cycles(1000), c.ns(1000)), (1000, 500));
        // Timed from instruction 1000, at simulation cycle 0.
        c.set_timed(true, 1000);
        assert!(c.is_timed());
        assert_eq!(c.cycles(1000), 1000);
        sim.set(3000);
        // The instruction count no longer matters, the core clock does.
        assert_eq!((c.cycles(1001), c.cycles(5000)), (4000, 4000));
        assert_eq!(c.ns(1), 2000);
        // Untimed again at instruction 5000: one cycle per instruction.
        c.set_timed(false, 5000);
        sim.set(9999);
        assert_eq!(c.cycles(5000), 4000);
        assert_eq!(c.cycles(5010), 4010);
        // Timed again: continues from the current simulation cycle.
        c.set_timed(true, 5010);
        sim.set(10_009);
        assert_eq!(c.cycles(0), 4020);
    }

    #[test]
    fn time_never_goes_backwards_across_frequency_changes_and_restores() {
        let mut c = GuestClock::default();
        assert_eq!(c.ns(3000), 3000);
        c.set_freq_ghz(3.0, 3000);
        assert_eq!(c.ns(3000), 3000);
        assert_eq!(c.ns(3003), 3001);
        let st = c.save(6000);
        assert_eq!(st, ClockState { cycles: 6000, ns: 4000, khz: 3_000_000 });
        let mut d = GuestClock::default();
        d.restore(st, 6000);
        assert_eq!((d.cycles(6000), d.ns(6000), d.freq_ghz()), (6000, 4000, 3.0));
        d.set_freq_ghz(1.5, 6000);
        assert_eq!(d.ns(6003), 4002);
        // Turning timing on without a simulation clock keeps counting instructions.
        d.set_timed(true, 6003);
        assert!(!d.is_timed());
        assert_eq!(d.cycles(6010), 6010);
    }

    #[test]
    fn timed_cycles_map_back_to_simulation_cycles() {
        let sim = SimClock::new();
        let mut c = GuestClock::default();
        c.attach(sim.clone(), 0);
        assert_eq!(c.sim_cycle_of(10), None, "untimed");
        // 500 untimed instructions, then timed from simulation cycle 200.
        sim.set(200);
        c.set_timed(true, 500);
        sim.set(260);
        assert_eq!(c.cycles(0), 560);
        assert_eq!(c.sim_cycle_of(560), Some(260));
        assert_eq!(c.sim_cycle_of(1000), Some(700));
        assert_eq!(c.khz(), 1_000_000);
    }

    #[test]
    fn nanoseconds_use_exact_integer_division() {
        let mut c = GuestClock::default();
        c.set_freq_ghz(3.0, 0);
        // 10^9 cycles at 3 GHz: 333,333,333 ns (floor), on every host.
        assert_eq!(c.ns(1_000_000_000), 333_333_333);
        c = GuestClock::default();
        c.set_freq_ghz(0.0001, 0);
        assert_eq!(c.ns(1), 10_000);
    }
}

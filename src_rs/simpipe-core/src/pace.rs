//! Steps of a long run sized by host time.
//!
//! A caller that runs a simulation in steps, to check for an interrupt (or
//! to let another thread look at the simulation) between them, wants the
//! steps to take about the same host time whatever the configuration: a
//! fixed number of cycles takes microseconds on a small core and seconds on
//! a large multi-core or GPU. [`Pacer`] sizes each step from the host time
//! the last one took. The results of a simulation never depend on its step
//! sizes, so pacing changes only how often the caller gets control back.

use std::time::Duration;

/// Host time a paced step aims at.
pub const STEP_TARGET: Duration = Duration::from_millis(50);

/// Step sizes (in cycles) adapted to the host time steps take.
#[derive(Clone, Debug)]
pub struct Pacer {
    cycles: u64,
    min: u64,
    max: u64,
    target: Duration,
}

impl Pacer {
    /// Steps of `start` cycles at first, then sized to take about `target`,
    /// between `min` and `max` cycles (`min` at least 1).
    pub fn new(start: u64, min: u64, max: u64, target: Duration) -> Pacer {
        let min = min.max(1);
        let max = max.max(min);
        Pacer { cycles: start.clamp(min, max), min, max, target }
    }

    /// Steps of exactly `cycles` cycles (for tests).
    pub fn fixed(cycles: u64) -> Pacer {
        Pacer::new(cycles, cycles, cycles, STEP_TARGET)
    }

    /// For a CPU simulation: starts at 2^14 cycles (a few milliseconds on a
    /// large multi-core), at most 2^32.
    pub fn cpu() -> Pacer {
        Pacer::new(1 << 14, 1 << 10, 1 << 32, STEP_TARGET)
    }

    /// For a GPU launch or plan: starts at 256 cycles (the shortest step
    /// that uses host threads), at most 2^32.
    pub fn gpu() -> Pacer {
        Pacer::new(256, 256, 1 << 32, STEP_TARGET)
    }

    /// The size of the next step.
    pub fn cycles(&self) -> u64 {
        self.cycles
    }

    /// The last step took `took`: size the next one so that it takes about
    /// the target time, changing by at most a factor of 8 per step.
    pub fn took(&mut self, took: Duration) {
        let ratio =
            if took.is_zero() { 8.0 } else { (self.target.as_secs_f64() / took.as_secs_f64()).clamp(0.125, 8.0) };
        let next = (self.cycles as f64 * ratio) as u64;
        self.cycles = next.clamp(self.min, self.max);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steps_grow_when_fast_and_shrink_when_slow() {
        let mut p = Pacer::new(1000, 10, 1_000_000, Duration::from_millis(50));
        p.took(Duration::from_micros(10));
        assert_eq!(p.cycles(), 8000, "at most 8x larger");
        p.took(Duration::from_millis(25));
        assert_eq!(p.cycles(), 16000);
        p.took(Duration::from_secs(10));
        assert_eq!(p.cycles(), 2000, "at most 8x smaller");
        for _ in 0..20 {
            p.took(Duration::from_secs(10));
        }
        assert_eq!(p.cycles(), 10, "never below the minimum");
        for _ in 0..20 {
            p.took(Duration::ZERO);
        }
        assert_eq!(p.cycles(), 1_000_000, "never above the maximum");
    }

    #[test]
    fn fixed_steps_stay_fixed() {
        let mut p = Pacer::fixed(17);
        p.took(Duration::ZERO);
        p.took(Duration::from_secs(1));
        assert_eq!(p.cycles(), 17);
        assert_eq!(Pacer::new(5, 0, 0, STEP_TARGET).cycles(), 1);
    }
}

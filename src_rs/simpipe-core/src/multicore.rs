//! Multicore views of a run's results: the region of interest of a
//! multithreaded run ([`RoiStats`]) and the multicore section of the text
//! report ([`report_section`]).
//!
//! The section reads the per-thread records through their JSON form, so
//! optional per-thread fields (core history, blocked time) appear when the
//! engine records them and are left out otherwise.

use serde::{Deserialize, Serialize};
use std::fmt::Write;

use crate::stats::SimStats;

/// Rows of the per-core and per-thread tables in the compact report; runs
/// with more cores or threads show the busiest rows and a summary line.
pub const COMPACT_ROWS: usize = 8;

/// The region of interest of a multithreaded run: the simulated cycles from
/// the first `simpipe_roi(1)` marker to the first `simpipe_roi(0)` after it,
/// read from the process's clock when each marker is executed.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct RoiStats {
    /// Cycle of the begin marker.
    pub begin_cycle: u64,
    /// Cycle of the end marker.
    pub end_cycle: u64,
    /// `end_cycle - begin_cycle`.
    pub cycles: u64,
}

impl RoiStats {
    /// The region from markers `(cycle, begin, timed)` in execution order:
    /// the first begin marker and the first end marker after it, both
    /// executed while the clock followed the timing simulation. `None`
    /// without such a pair.
    pub fn from_marks(marks: &[(u64, bool, bool)]) -> Option<Self> {
        let b = marks.iter().position(|m| m.1)?;
        let e = b + 1 + marks[b + 1..].iter().position(|m| !m.1)?;
        let ((begin, _, t0), (end, _, t1)) = (marks[b], marks[e]);
        (t0 && t1 && end >= begin).then_some(Self { begin_cycle: begin, end_cycle: end, cycles: end - begin })
    }
}

/// Context `ctx` runs on core `ctx mod cores` (contexts spread over the
/// cores first; see [`crate::threads`]).
fn core_of(ctx: u64, cores: usize) -> u64 {
    ctx % cores.max(1) as u64
}

/// The cores a thread ran on, in first-use order: from its recorded stays
/// on hardware contexts, then any other context it used (older stays drop
/// out of the history).
fn core_history(th: &crate::threads::SwThreadStats, cores: usize) -> Vec<u64> {
    let mut seen = Vec::new();
    let ctxs = th.history.iter().map(|r| r.ctx as u64);
    let used = th.context_cycles.iter().enumerate().filter(|(_, &c)| c > 0).map(|(k, _)| k as u64);
    for c in ctxs.chain(used).map(|x| core_of(x, cores)) {
        if !seen.contains(&c) {
            seen.push(c);
        }
    }
    seen
}

fn history_text(h: &[u64]) -> String {
    const SHOWN: usize = 4;
    let mut s: Vec<String> = h.iter().take(SHOWN).map(|c| c.to_string()).collect();
    if h.len() > SHOWN {
        s.push(format!("+{}", h.len() - SHOWN));
    }
    if s.is_empty() {
        "-".into()
    } else {
        s.join(",")
    }
}

fn pct(part: u64, whole: u64) -> String {
    if whole == 0 {
        "-".into()
    } else {
        format!("{:.1}%", part as f64 * 100.0 / whole as f64)
    }
}

/// Minimum, mean and maximum.
fn spread(xs: impl Iterator<Item = f64>) -> Option<(f64, f64, f64)> {
    let (mut lo, mut hi, mut sum, mut n) = (f64::INFINITY, f64::NEG_INFINITY, 0.0, 0usize);
    for x in xs {
        lo = lo.min(x);
        hi = hi.max(x);
        sum += x;
        n += 1;
    }
    (n > 0).then_some((lo, sum / n.max(1) as f64, hi))
}

/// The multicore section of the report for a multithreaded run (empty for
/// other runs): the region of interest, the scheduler's counters, one line
/// per core (IPC, instructions, L1D miss rate, coherence misses) and one
/// line per software thread (instructions, IPC while on a context, the cores
/// it ran on, dispatches, migrations, futex waits and the share of its
/// lifetime running, ready, preempted, blocked on futexes, joining, asleep
/// and paying operating-system cycles).
///
/// With `full` every core and thread gets a line; otherwise runs with more
/// than [`COMPACT_ROWS`] cores or threads show the busiest ones and a
/// summary line.
pub fn report_section(st: &SimStats, full: bool) -> String {
    let Some(t) = &st.threading else { return String::new() };
    let mut s = String::new();
    let ncores = st.cores.len();
    let hw = st.cores.first().map(|c| c.threads.len()).unwrap_or(1).max(1);
    let _ = writeln!(
        s,
        "--- multicore: {ncores} {} x {hw} hardware thread{}, {} software threads ({} created) on {} contexts",
        if ncores == 1 { "core" } else { "cores" },
        if hw == 1 { "" } else { "s" },
        t.threads.len(),
        t.threads_created,
        t.contexts
    );
    if let Some(r) = &st.roi {
        let _ = writeln!(
            s,
            "  region of interest: {} cycles (cycle {} to {}, {} of the run)",
            r.cycles,
            r.begin_cycle,
            r.end_cycle,
            pct(r.cycles, st.cycles)
        );
    }
    let mut extra = String::new();
    for (name, v) in [("timeouts", t.futex_timeouts), ("sleeps", t.sleeps), ("os cycles", t.os_cycles)] {
        if v > 0 {
            let _ = write!(extra, "  {name} {v}");
        }
    }
    let _ = writeln!(
        s,
        "  scheduling: switches {}  preemptions {}  migrations {}  futex waits {}  wakeups {}{extra}",
        t.context_switches, t.preemptions, t.migrations, t.futex_waits, t.futex_wakeups
    );

    // Per core.
    let coh = st.coherence.as_ref();
    let core_coh = |k: usize| coh.and_then(|c| c.core_coherence_misses.get(k).copied());
    let l1d = |k: usize| {
        let name = if ncores == 1 { "l1d".to_string() } else { format!("l1d.{k}") };
        st.caches.iter().find(|c| c.name == name).map(|c| c.miss_rate)
    };
    let mut order: Vec<usize> = (0..ncores).collect();
    let compact_cores = !full && ncores > COMPACT_ROWS;
    if compact_cores {
        // The cores with the most coherence misses, then the busiest.
        order.sort_by_key(|&k| (std::cmp::Reverse(core_coh(k).unwrap_or(0)), std::cmp::Reverse(st.cores[k].insts), k));
        order.truncate(COMPACT_ROWS);
    }
    let _ = writeln!(
        s,
        "  {:>4}  {:>6}  {:>12}  {:>6}  {:>8}  {:>11}",
        "core", "IPC", "insts", "share", "L1D miss", "coh. misses"
    );
    for &k in &order {
        let c = &st.cores[k];
        let _ = writeln!(
            s,
            "  {:>4}  {:>6.3}  {:>12}  {:>6}  {:>8}  {:>11}",
            c.core,
            c.ipc,
            c.insts,
            pct(c.insts, st.insts),
            l1d(k).map(|m| format!("{:.2}%", m * 100.0)).unwrap_or_else(|| "-".into()),
            core_coh(k).map(|m| m.to_string()).unwrap_or_else(|| "-".into())
        );
        // The simultaneous threads of an out-of-order core, under it.
        for th in &c.smt_threads {
            let _ = writeln!(
                s,
                "  {:>4}  {:>6.3}  {:>12}  {:>6}  {:>8}  {:>11}",
                format!("T{}", th.thread),
                th.ipc,
                th.insts,
                pct(th.insts, st.insts),
                "",
                ""
            );
        }
    }
    let busy: Vec<&crate::stats::CoreStats> = st.cores.iter().filter(|c| c.insts > 0).collect();
    if let (Some((lo, mean, hi)), Some((_, imean, imax))) =
        (spread(busy.iter().map(|c| c.ipc)), spread(busy.iter().map(|c| c.insts as f64)))
    {
        let _ = writeln!(
            s,
            "  {}{} busy cores: IPC min {lo:.3} mean {mean:.3} max {hi:.3}  load imbalance (max/mean insts) {:.2}",
            if compact_cores {
                format!("{} of {ncores} cores shown (most coherence misses first); ", order.len())
            } else {
                String::new()
            },
            busy.len(),
            if imean > 0.0 { imax / imean } else { 0.0 }
        );
    }

    // Per software thread: where it ran, and how it spent its lifetime.
    let mut torder: Vec<usize> = (0..t.threads.len()).collect();
    let compact_threads = !full && t.threads.len() > COMPACT_ROWS;
    if compact_threads {
        torder.sort_by_key(|&i| (std::cmp::Reverse(t.threads[i].insts), i));
        torder.truncate(COMPACT_ROWS);
        torder.sort_unstable();
    }
    let _ =
        writeln!(
        s,
        "  {:>6}  {:>12}  {:>6}  {:>6}  {:<11}  {:>5}  {:>5}  {:>6}  {:>6}  {:>6}  {:>6}  {:>6}  {:>6}  {:>6}  {:>6}",
        "thread", "insts", "share", "IPC", "cores", "disp", "migr", "waits", "run", "ready", "preem", "futex", "join",
        "sleep", "os"
    );
    for &i in &torder {
        let th = &t.threads[i];
        let life = th.lifetime();
        let tm = &th.time;
        let _ = writeln!(
            s,
            "  {:>6}  {:>12}  {:>6}  {:>6.3}  {:<11}  {:>5}  {:>5}  {:>6}  {:>6}  {:>6}  {:>6}  {:>6}  {:>6}  {:>6}  {:>6}",
            th.tid,
            th.insts,
            pct(th.insts, st.insts),
            th.ipc(),
            history_text(&core_history(th, ncores)),
            th.dispatches,
            th.migrations,
            th.futex_waits,
            pct(tm.running, life),
            pct(tm.ready, life),
            pct(tm.preempted, life),
            pct(tm.futex, life),
            pct(tm.join, life),
            pct(tm.sleep, life),
            pct(tm.os, life)
        );
    }
    if compact_threads {
        if let Some((lo, mean, hi)) = spread(t.threads.iter().map(|th| th.insts as f64)) {
            let _ = writeln!(
                s,
                "  {} of {} threads shown (most instructions first); insts min {lo:.0} mean {mean:.0} max {hi:.0}; \
                 --threads-report for every core and thread",
                torder.len(),
                t.threads.len()
            );
        }
    } else if compact_cores {
        let _ = writeln!(s, "  --threads-report for every core");
    }
    s
}

/// Whether the report of `st` replaces the per-core blocks and private
/// cache lines with the multicore section's tables and per-level totals: a
/// multithreaded run on more than [`COMPACT_ROWS`] cores, unless `full`.
pub fn compact(st: &SimStats, full: bool) -> bool {
    !full && st.threading.is_some() && st.cores.len() > COMPACT_ROWS
}

/// One line per cache level of a compact report: private caches (`l1d.0`,
/// `l1d.1`, ...) summed over the cores, shared caches as they are.
pub fn cache_summary(st: &SimStats) -> String {
    let mut levels: Vec<(String, usize, crate::mem::cache::CacheStats)> = Vec::new();
    for c in &st.caches {
        let level = match c.name.split_once('.') {
            Some((l, n)) if n.chars().all(|ch| ch.is_ascii_digit()) => l.to_string(),
            _ => c.name.clone(),
        };
        let e = match levels.iter_mut().find(|l| l.0 == level) {
            Some(e) => e,
            None => {
                levels.push((level, 0, Default::default()));
                levels.last_mut().unwrap()
            }
        };
        e.1 += 1;
        let (a, b) = (&mut e.2, &c.stats);
        a.accesses += b.accesses;
        a.misses += b.misses;
        a.mshr_merges += b.mshr_merges;
        a.prefetches += b.prefetches;
        a.useful_prefetches += b.useful_prefetches;
    }
    let mut s = String::new();
    for (name, n, c) in levels {
        let label = if n > 1 { format!("{name} x{n}") } else { name };
        let _ = writeln!(
            s,
            "{:<8} accesses {:>10}  miss rate {:>6.2}%  MPKI {:>7.2}  mshr-merge {}  prefetch {}/{} useful",
            label,
            c.accesses,
            if c.accesses > 0 { c.misses as f64 * 100.0 / c.accesses as f64 } else { 0.0 },
            if st.insts > 0 { c.misses as f64 * 1000.0 / st.insts as f64 } else { 0.0 },
            c.mshr_merges,
            c.prefetches,
            c.useful_prefetches
        );
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stats::CoreStats;
    use crate::threads::{SwThreadStats, ThreadingStats};

    #[test]
    fn roi_pairs_the_first_begin_with_the_next_end() {
        assert_eq!(RoiStats::from_marks(&[]), None);
        assert_eq!(RoiStats::from_marks(&[(5, true, true)]), None);
        assert_eq!(RoiStats::from_marks(&[(5, false, true), (9, true, true)]), None);
        let r = RoiStats::from_marks(&[
            (1, false, true),
            (10, true, true),
            (12, true, true),
            (40, false, true),
            (50, false, true),
        ]);
        assert_eq!(r, Some(RoiStats { begin_cycle: 10, end_cycle: 40, cycles: 30 }));
        // A marker read while the clock counted instructions is not timed.
        assert_eq!(RoiStats::from_marks(&[(10, true, false), (40, false, true)]), None);
    }

    fn run(cores: usize, threads: usize) -> SimStats {
        let mut st = SimStats { cycles: 1000, ..Default::default() };
        for k in 0..cores {
            st.cores.push(CoreStats { core: k as u32, insts: 100 + k as u64, ipc: 0.5, ..Default::default() });
        }
        st.insts = st.cores.iter().map(|c| c.insts).sum();
        let mut t =
            ThreadingStats { contexts: cores as u32, threads_created: threads as u64 - 1, ..Default::default() };
        for i in 0..threads {
            t.threads.push(SwThreadStats { tid: 1000 + i as u32, insts: 10 * i as u64, ..Default::default() });
        }
        st.threading = Some(t);
        st
    }

    #[test]
    fn small_runs_list_every_core_and_thread() {
        let mut st = run(4, 5);
        st.roi = Some(RoiStats { begin_cycle: 100, end_cycle: 900, cycles: 800 });
        let s = report_section(&st, false);
        assert!(s.contains("4 cores x 1 hardware thread, 5 software threads (4 created) on 4 contexts"), "{s}");
        assert!(s.contains("region of interest: 800 cycles (cycle 100 to 900, 80.0% of the run)"), "{s}");
        for tid in 1000..1005 {
            assert!(s.contains(&format!("  {tid}  ")), "{s}");
        }
        assert!(!s.contains("shown"), "{s}");
        assert!(s.contains("  sleep") && !s.contains("timeouts"), "{s}");
        assert!(report_section(&SimStats::default(), false).is_empty());
    }

    /// A core or thread line (not a summary line).
    fn is_row(l: &str) -> bool {
        l.trim_start().starts_with(|c: char| c.is_ascii_digit()) && !l.contains("shown") && !l.contains("busy")
    }

    #[test]
    fn large_runs_show_the_busiest_rows_and_a_summary() {
        let st = run(64, 65);
        let s = report_section(&st, false);
        let rows = s.lines().filter(|l| is_row(l)).count();
        assert_eq!(rows, 2 * COMPACT_ROWS, "{s}");
        assert!(s.contains("8 of 64 cores shown"), "{s}");
        assert!(s.contains("8 of 65 threads shown"), "{s}");
        // The threads with the most instructions: tids 1057..=1064.
        assert!(s.contains("  1064  ") && s.contains("  1057  ") && !s.contains("  1056  "), "{s}");
        let full = report_section(&st, true);
        let rows = full.lines().filter(|l| is_row(l)).count();
        assert_eq!(rows, 64 + 65, "{full}");
        assert!(compact(&st, false) && !compact(&st, true) && !compact(&run(8, 8), false));
    }

    #[test]
    fn thread_rows_show_cores_and_time_by_state() {
        use crate::threads::{ThreadRun, ThreadTime};
        let mut st = run(4, 2);
        let th = &mut st.threading.as_mut().unwrap().threads[1];
        th.insts = 600;
        // Ran on contexts 1, 5 (core 1 again) and 2; context 3 is out of
        // the history but in the cycles per context.
        th.history = [1, 5, 2].iter().map(|&c| ThreadRun { ctx: c, start: 0, end: 0 }).collect();
        th.context_cycles = vec![0, 10, 10, 30, 0, 10];
        th.time =
            ThreadTime { running: 300, ready: 100, futex: 400, join: 100, sleep: 100, os: 30, ..Default::default() };
        assert_eq!(core_history(th, 4), [1, 2, 3]);
        st.threading.as_mut().unwrap().futex_timeouts = 3;
        let s = report_section(&st, false);
        let row = s.lines().find(|l| l.trim_start().starts_with("1001")).unwrap();
        let cells: Vec<&str> = row.split_whitespace().collect();
        assert_eq!(&cells[3..5], ["2.000", "1,2,3"], "{row}");
        assert_eq!(&cells[8..], ["30.0%", "10.0%", "0.0%", "40.0%", "10.0%", "10.0%", "3.0%"], "{row}");
        assert!(s.contains("wakeups 0  timeouts 3"), "{s}");
        assert_eq!(history_text(&[0, 1, 2, 3, 4, 5]), "0,1,2,3,+2");
    }

    #[test]
    fn cache_summary_sums_private_caches_per_level() {
        let mut st = run(2, 2);
        for (name, acc, miss) in [("l1d.0", 100, 10), ("l1d.1", 300, 30), ("l3", 50, 25)] {
            let mut c = crate::stats::NamedCacheStats { name: name.into(), ..Default::default() };
            c.stats.accesses = acc;
            c.stats.misses = miss;
            st.caches.push(c);
        }
        let s = cache_summary(&st);
        assert!(s.contains("l1d x2   accesses        400  miss rate  10.00%"), "{s}");
        assert!(s.contains("l3       accesses         50  miss rate  50.00%"), "{s}");
    }
}

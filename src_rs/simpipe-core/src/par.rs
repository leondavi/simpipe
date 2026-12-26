//! Host-side parallelism helpers.
//!
//! Simulated results never depend on the number of host threads: parallel
//! code paths only distribute work whose order does not matter, and merge
//! everything order-dependent sequentially in a fixed order.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};

/// Number of hardware threads available to this process.
pub fn available_threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

/// Resolve a `host_threads` setting: 0 means "all available cores".
pub fn resolve_threads(requested: u32) -> usize {
    match requested {
        0 => available_threads(),
        n => n as usize,
    }
}

/// Run `f(i)` for `i in 0..n` on up to `threads` threads and return the
/// results in index order. Work is handed out dynamically (one index at a
/// time), so uneven tasks balance well.
pub fn map_indexed<T: Send>(n: usize, threads: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let threads = threads.clamp(1, n.max(1));
    if threads == 1 {
        return (0..n).map(f).collect();
    }
    let next = AtomicUsize::new(0);
    let mut out: Vec<Option<T>> = (0..n).map(|_| None).collect();
    let slots: Vec<std::sync::Mutex<&mut Option<T>>> = out.iter_mut().map(std::sync::Mutex::new).collect();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= n {
                    break;
                }
                let r = f(i);
                **slots[i].lock().unwrap() = Some(r);
            });
        }
    });
    drop(slots);
    out.into_iter().map(|r| r.expect("every task ran")).collect()
}

/// Spin briefly, then yield the CPU.
#[inline]
fn backoff(spins: &mut u32) {
    *spins += 1;
    if *spins < 1 << 12 {
        std::hint::spin_loop();
    } else {
        std::thread::yield_now();
    }
}

/// Idle checks after which a rounds worker parks until the next round (the
/// spin and yield phase before it covers the gap between the rounds of
/// consecutive simulated cycles).
const IDLE_PARK_SPINS: u32 = 1 << 14;

const IDX_BITS: u32 = 20;
const IDX_MASK: u64 = (1 << IDX_BITS) - 1;

/// A cache-line aligned atomic (avoids false sharing between claim words).
#[repr(align(128))]
struct Padded(AtomicU64);

/// `remaining` on a cache line of its own: every finished item decrements
/// it, while idle workers poll `gen` and `stop`.
#[repr(align(128))]
struct PaddedCount(AtomicUsize);

struct RoundsState {
    /// Generation of the current round (its tag + 1; 0 = none yet).
    gen: AtomicU64,
    /// Items of the current round not yet finished.
    remaining: PaddedCount,
    /// Workers parked until the next round, and what they park on.
    parked: AtomicUsize,
    park: Mutex<()>,
    wake: Condvar,
    /// Per participant range: (generation << IDX_BITS) | next index.
    claims: Vec<Padded>,
    ranges: Vec<(usize, usize)>,
    stop: AtomicBool,
    panicked: AtomicBool,
}

impl RoundsState {
    /// Wake the workers parked since the last round (after `gen` or `stop`
    /// changed). A worker checks both under `park` before it waits, so none
    /// misses the change.
    fn wake_parked(&self) {
        if self.parked.load(Ordering::SeqCst) > 0 {
            let _g = self.park.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            self.wake.notify_all();
        }
    }

    /// Park the calling worker until a round newer than `seen` starts or
    /// the rounds stop.
    fn park_worker(&self, seen: u64) {
        let mut g = self.park.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        self.parked.fetch_add(1, Ordering::SeqCst);
        while self.gen.load(Ordering::SeqCst) == seen && !self.stop.load(Ordering::SeqCst) {
            g = self.wake.wait(g).unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        self.parked.fetch_sub(1, Ordering::SeqCst);
    }

    /// Claim the next unprocessed item of range `r` in generation `g`.
    #[inline]
    fn claim(&self, r: usize, g: u64) -> Option<usize> {
        let (lo, hi) = self.ranges[r];
        let c = &self.claims[r].0;
        let mut w = c.load(Ordering::Acquire);
        loop {
            let (wg, i) = (w >> IDX_BITS, (w & IDX_MASK) as usize);
            let i = match wg.cmp(&g) {
                std::cmp::Ordering::Equal => i,
                std::cmp::Ordering::Less => 0,
                // A newer round already started: this participant is late.
                std::cmp::Ordering::Greater => return None,
            };
            if lo + i >= hi {
                return None;
            }
            match c.compare_exchange_weak(w, (g << IDX_BITS) | (i as u64 + 1), Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return Some(lo + i),
                Err(cur) => w = cur,
            }
        }
    }

    /// Process items of round `g`: first this participant's own range (cache
    /// affinity), then whatever is left in the others (load balancing).
    fn work(&self, me: usize, g: u64, task: &(dyn Fn(usize, u64) + Sync)) {
        let n = self.ranges.len();
        for k in 0..n {
            let r = (me + k) % n;
            while let Some(i) = self.claim(r, g) {
                if catch_unwind(AssertUnwindSafe(|| task(i, g - 1))).is_err() {
                    self.panicked.store(true, Ordering::Relaxed);
                }
                self.remaining.0.fetch_sub(1, Ordering::Release);
            }
        }
    }
}

/// Persistent worker threads for short, frequent parallel rounds (for
/// example one per simulated cycle). Each round runs `task(item, tag)`
/// exactly once for every item. Every participant (the caller is
/// participant 0) owns a contiguous range of items, which keeps their data in
/// one core's cache, and steals unfinished items from the other ranges, so a
/// slow or descheduled thread does not hold the round up.
pub(crate) struct Rounds<'a> {
    state: &'a RoundsState,
    task: &'a (dyn Fn(usize, u64) + Sync),
    items: usize,
}

impl Rounds<'_> {
    /// Run one round tagged `tag`; tags must strictly increase.
    pub(crate) fn run(&self, tag: u64) {
        let st = self.state;
        let g = tag + 1;
        debug_assert!(g > st.gen.load(Ordering::Relaxed) && g <= u64::MAX >> IDX_BITS);
        st.remaining.0.store(self.items, Ordering::Relaxed);
        st.gen.store(g, Ordering::SeqCst);
        st.wake_parked();
        st.work(0, g, self.task);
        let mut spins = 0u32;
        while st.remaining.0.load(Ordering::Acquire) > 0 {
            backoff(&mut spins);
        }
        if st.panicked.load(Ordering::Relaxed) {
            panic!("a simulation worker thread panicked");
        }
    }
}

/// Start `workers` helper threads for rounds over `items` items; `body`
/// submits rounds through the [`Rounds`] it receives.
pub(crate) fn with_rounds<R>(
    workers: usize,
    items: usize,
    task: &(dyn Fn(usize, u64) + Sync),
    body: impl FnOnce(&Rounds) -> R,
) -> R {
    assert!((items as u64) < IDX_MASK, "too many items");
    let parts = workers + 1;
    let state = RoundsState {
        gen: AtomicU64::new(0),
        remaining: PaddedCount(AtomicUsize::new(0)),
        parked: AtomicUsize::new(0),
        park: Mutex::new(()),
        wake: Condvar::new(),
        claims: (0..parts).map(|_| Padded(AtomicU64::new(0))).collect(),
        ranges: (0..parts).map(|p| (p * items / parts, (p + 1) * items / parts)).collect(),
        stop: AtomicBool::new(false),
        panicked: AtomicBool::new(false),
    };
    std::thread::scope(|s| {
        for me in 1..parts {
            let state = &state;
            s.spawn(move || {
                let mut seen = 0u64;
                let mut spins = 0u32;
                loop {
                    let g = state.gen.load(Ordering::Acquire);
                    if g != seen {
                        seen = g;
                        spins = 0;
                        state.work(me, g, task);
                        continue;
                    }
                    if state.stop.load(Ordering::Acquire) {
                        return;
                    }
                    // A caller may go long without rounds (it can do small
                    // ones alone, or simulate serially for a while): stop
                    // using a core until the next round.
                    if spins >= IDLE_PARK_SPINS {
                        state.park_worker(seen);
                        spins = 0;
                    } else {
                        backoff(&mut spins);
                    }
                }
            });
        }
        // Stop the workers even if `body` panics.
        struct StopOnDrop<'a>(&'a RoundsState);
        impl Drop for StopOnDrop<'_> {
            fn drop(&mut self) {
                self.0.stop.store(true, Ordering::SeqCst);
                self.0.wake_parked();
            }
        }
        let _stop = StopOnDrop(&state);
        body(&Rounds { state: &state, task, items })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn map_indexed_keeps_order() {
        let v = map_indexed(100, 4, |i| i * i);
        assert_eq!(v, (0..100).map(|i| i * i).collect::<Vec<_>>());
    }

    #[test]
    fn rounds_run_every_item_once() {
        let hits: Vec<AtomicUsize> = (0..37).map(|_| AtomicUsize::new(0)).collect();
        let tags = AtomicU64::new(0);
        let task = |i: usize, tag: u64| {
            hits[i].fetch_add(1, Ordering::Relaxed);
            tags.fetch_max(tag, Ordering::Relaxed);
        };
        with_rounds(3, hits.len(), &task, |r| {
            for round in 0..20_000u64 {
                r.run(round * 3);
                for h in &hits {
                    assert_eq!(h.load(Ordering::Relaxed) as u64, round + 1);
                }
            }
        });
        assert_eq!(tags.load(Ordering::Relaxed), 19_999 * 3);
    }

    /// Workers park when the caller stops submitting rounds for a while and
    /// take part again in the next round.
    #[test]
    fn parked_workers_resume() {
        let hits: Vec<AtomicUsize> = (0..16).map(|_| AtomicUsize::new(0)).collect();
        let task = |i: usize, _tag: u64| {
            hits[i].fetch_add(1, Ordering::Relaxed);
        };
        with_rounds(3, hits.len(), &task, |r| {
            for round in 0..6u64 {
                r.run(round);
                // Wait (bounded) until every worker has parked.
                let t0 = std::time::Instant::now();
                while r.state.parked.load(Ordering::SeqCst) < 3 && t0.elapsed().as_secs() < 20 {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                assert_eq!(r.state.parked.load(Ordering::SeqCst), 3, "idle workers park");
            }
            r.run(6);
        });
        assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 7));
    }
}

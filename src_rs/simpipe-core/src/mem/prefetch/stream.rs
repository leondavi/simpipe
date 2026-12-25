//! Stream prefetcher.
//!
//! A small table of stream trackers watches the demand misses (and first
//! uses of prefetched lines). A miss near no tracker allocates one (the
//! least recently used); two further misses within [`TRAIN_WINDOW`] lines
//! that move the same way confirm an ascending or descending stream. A
//! confirmed stream then issues `degree` prefetches per trigger, continuing
//! from the furthest line it has prefetched, and never runs more than
//! `distance` lines ahead of the demand access that triggered it.

use super::{Access, Geometry, Params, PrefetchPolicy, Throttle};
use crate::types::Addr;

/// Lines around a training tracker's last miss that count as its stream.
pub const TRAIN_WINDOW: i64 = 16;
/// Misses in one direction that confirm a stream (after the first).
const CONFIRM: u8 = 2;

#[derive(Clone, Copy, Default)]
struct Tracker {
    valid: bool,
    /// Last line of the stream seen by a trigger.
    last: i64,
    /// +1 ascending, -1 descending, 0 unknown.
    dir: i64,
    confidence: u8,
    /// Furthest line prefetched (confirmed streams).
    front: i64,
    lru: u64,
}

#[derive(Clone)]
pub struct Stream {
    degree: i64,
    distance: i64,
    trackers: Vec<Tracker>,
    tick: u64,
}

pub fn build(p: &Params, _: &Geometry) -> Result<Box<dyn PrefetchPolicy>, String> {
    p.only(&["degree", "distance", "streams"])?;
    let degree = p.int("degree", 4, 1, 64)? as i64;
    let distance = p.int("distance", 16, 1, 1024)? as i64;
    if distance < degree {
        return Err(format!("distance ({distance}) must be >= degree ({degree}) for the stream prefetcher"));
    }
    let streams = p.int("streams", 16, 1, 1024)? as usize;
    Ok(Box::new(Stream { degree, distance, trackers: vec![Tracker::default(); streams], tick: 0 }))
}

impl Stream {
    /// The tracker whose stream `line` continues.
    fn matching(&self, line: i64) -> Option<usize> {
        self.trackers.iter().position(|t| {
            if !t.valid {
                return false;
            }
            let d = line - t.last;
            if t.confidence >= CONFIRM {
                // Within the prefetched region ahead, or a repeat.
                (0..=self.distance).contains(&(d * t.dir))
            } else {
                d.abs() <= TRAIN_WINDOW
            }
        })
    }
}

impl PrefetchPolicy for Stream {
    fn on_access(&mut self, a: &Access, _: &mut Throttle, out: &mut Vec<Addr>) {
        if !a.miss_or_tag {
            return;
        }
        self.tick += 1;
        let line = a.line as i64;
        let Some(i) = self.matching(line) else {
            let i = self.trackers.iter().position(|t| !t.valid).unwrap_or_else(|| {
                (0..self.trackers.len()).min_by_key(|&k| self.trackers[k].lru).unwrap_or(0)
            });
            self.trackers[i] =
                Tracker { valid: true, last: line, dir: 0, confidence: 0, front: line, lru: self.tick };
            return;
        };
        let (degree, distance) = (self.degree, self.distance);
        let t = &mut self.trackers[i];
        t.lru = self.tick;
        let d = line - t.last;
        if d == 0 {
            return;
        }
        if t.confidence < CONFIRM {
            let dir = d.signum();
            if dir == t.dir {
                t.confidence += 1;
            } else {
                (t.dir, t.confidence) = (dir, 1);
            }
            t.last = line;
            if t.confidence < CONFIRM {
                return;
            }
            t.front = line;
        }
        t.last = line;
        let dir = t.dir;
        let mut next = if (t.front - line) * dir > 0 { t.front } else { line };
        for _ in 0..degree {
            next += dir;
            if (next - line) * dir > distance || next < 0 {
                break;
            }
            out.push((next as u64).wrapping_mul(a.line_bytes as u64));
            t.front = next;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stream(degree: u32, distance: u32) -> Box<dyn PrefetchPolicy> {
        let m: serde_json::Map<String, serde_json::Value> =
            serde_json::from_str(&format!(r#"{{"degree":{degree},"distance":{distance},"streams":4}}"#)).unwrap();
        build(&Params::new("stream", &m), &Geometry { sets: 1, ways: 1, line_bytes: 64 }).unwrap()
    }

    fn trigger(p: &mut Box<dyn PrefetchPolicy>, line: u64) -> Vec<u64> {
        let mut out = vec![];
        let a = Access { addr: line * 64, line, pc: 0, now: 0, miss_or_tag: true, line_bytes: 64 };
        p.on_access(&a, &mut Throttle::new(false), &mut out);
        out.iter().map(|x| x / 64).collect()
    }

    #[test]
    fn confirms_then_runs_ahead_up_to_the_distance() {
        let mut p = stream(4, 8);
        assert!(trigger(&mut p, 100).is_empty());
        assert!(trigger(&mut p, 101).is_empty());
        assert_eq!(trigger(&mut p, 102), vec![103, 104, 105, 106]);
        assert_eq!(trigger(&mut p, 103), vec![107, 108, 109, 110]);
        // Never more than 8 lines ahead of the trigger.
        assert_eq!(trigger(&mut p, 104), vec![111, 112]);
        assert_eq!(trigger(&mut p, 105), vec![113]);
    }

    #[test]
    fn follows_descending_streams_and_ignores_scattered_misses() {
        let mut p = stream(2, 8);
        trigger(&mut p, 500);
        trigger(&mut p, 498);
        assert_eq!(trigger(&mut p, 497), vec![496, 495]);
        let mut q = stream(2, 8);
        for l in [10u64, 5000, 90_000, 7_000_000, 12, 300_000] {
            assert!(trigger(&mut q, l).is_empty(), "line {l}");
        }
    }
}

//! Per-instruction pipeline timelines ("pipeview"), kept in a bounded ring
//! and exportable to the Kanata log format understood by the Konata viewer.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

use crate::types::{Addr, Cycle, OpClass};

pub const STAGES: [&str; 6] = ["F", "Dc", "Rn", "Is", "Cm", "Rt"];
pub const STAGE_NAMES: [&str; 6] = ["fetch", "decode", "rename", "issue", "complete", "retire"];

/// Timeline of one micro-op.
///
/// `stages[i]` is the cycle at which stage `i` was entered (see [`STAGES`]):
/// fetch, decode (left the fetch pipeline), rename/dispatch into the issue
/// queue, issue to a functional unit, execution complete, retire. A stage
/// that was never reached is 0, except fetch: every recorded micro-op was
/// fetched, possibly in cycle 0 (see [`PipeRecord::reached`]). In-order cores
/// have no rename stage. For a squashed micro-op `stages[5]` is the cycle of
/// the flush, and stages it had not reached by then are 0.
///
/// Out-of-order cores reuse the id of a squashed micro-op for its replay, so
/// `id` alone is not unique within a window; `(id, stages[0])` is.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct PipeRecord {
    /// Global uop id.
    pub id: u64,
    pub tid: u32,
    pub seq: u64,
    pub pc: Addr,
    pub uop_idx: u8,
    pub class: String,
    /// Cycle at which each stage was entered (0 = not reached, except fetch).
    pub stages: [Cycle; 6],
    pub squashed: bool,
    pub mispredicted: bool,
    /// Mispredicted branches: the cycle the branch resolved and redirected
    /// fetch (0 otherwise, or if it was squashed before resolving).
    #[serde(default)]
    pub resolve: Cycle,
    /// Memory access latency observed (loads), 0 otherwise.
    pub mem_latency: u32,
    pub disasm: String,
}

impl PipeRecord {
    /// Was stage `i` reached? Fetch always was (its cycle may be 0).
    #[inline]
    pub fn reached(&self, i: usize) -> bool {
        i == 0 || self.stages[i] != 0
    }

    /// Stages reached, in order, as (stage index, cycle entered).
    pub fn reached_stages(&self) -> impl Iterator<Item = (usize, Cycle)> + '_ {
        self.stages.iter().copied().enumerate().filter(|&(i, _)| self.reached(i))
    }

    /// Identifies the record within a window (ids repeat for replays).
    #[inline]
    pub fn key(&self) -> (u64, Cycle) {
        (self.id, self.stages[0])
    }

    /// Kanata/Konata ordering: by fetch cycle, then program order.
    #[inline]
    pub fn fetch_order(&self) -> (Cycle, u32, u64, u8) {
        (self.stages[0], self.tid, self.seq, self.uop_idx)
    }
}

#[derive(Clone, Debug, Default)]
pub struct PipeView {
    pub capacity: usize,
    pub records: VecDeque<PipeRecord>,
}

impl PipeView {
    pub fn new(capacity: usize) -> Self {
        PipeView { capacity, records: VecDeque::with_capacity(capacity.min(1 << 20)) }
    }
    #[inline]
    pub fn enabled(&self) -> bool {
        self.capacity > 0
    }
    /// Record a micro-op. `mispredict` is `Some(resolve cycle)` for a
    /// mispredicted branch.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn push(
        &mut self,
        id: u64,
        tid: u32,
        seq: u64,
        pc: Addr,
        uop_idx: u8,
        class: OpClass,
        stages: [Cycle; 6],
        squashed: bool,
        mispredict: Option<Cycle>,
        mem_latency: u32,
    ) {
        if self.capacity == 0 {
            return;
        }
        // Recycle the oldest record (and its string buffers) once the ring is full.
        let mut r = if self.records.len() == self.capacity {
            self.records.pop_front().unwrap_or_default()
        } else {
            PipeRecord::default()
        };
        r.id = id;
        r.tid = tid;
        r.seq = seq;
        r.pc = pc;
        r.uop_idx = uop_idx;
        r.class.clear();
        r.class.push_str(class.name());
        r.stages = stages;
        r.squashed = squashed;
        r.mispredicted = mispredict.is_some();
        r.resolve = mispredict.unwrap_or(0);
        r.mem_latency = mem_latency;
        r.disasm.clear();
        self.records.push_back(r);
    }

    /// Export as a Kanata 0004 log (open with Konata).
    ///
    /// Instructions are numbered in fetch order (then program order), so
    /// Konata shows each replay after the squashed attempt it repeats.
    /// Committed micro-ops retire (`R ... 0`) at their retire cycle, squashed
    /// ones are flushed (`R ... 1`) at the flush.
    pub fn to_kanata(&self) -> String {
        use std::collections::HashSet;
        use std::fmt::Write;
        let mut order: Vec<&PipeRecord> = self.records.iter().collect();
        order.sort_by_key(|r| r.fetch_order());
        // Instructions cracked into several micro-ops label each one.
        let multi: HashSet<(u32, u64)> = order.iter().filter(|r| r.uop_idx > 0).map(|r| (r.tid, r.seq)).collect();
        let mut events: Vec<(Cycle, u8, usize, String)> = Vec::with_capacity(order.len() * 8);
        for (n, r) in order.iter().enumerate() {
            let start = r.stages[0];
            let text = if r.disasm.is_empty() { r.class.as_str() } else { r.disasm.as_str() };
            let mut label = format!("{:x}: {text}", r.pc);
            if multi.contains(&(r.tid, r.seq)) {
                let _ = write!(label, " [uop {}]", r.uop_idx);
            }
            events.push((start, 0, n, format!("I\t{n}\t{}\t{}", r.seq, r.tid)));
            events.push((start, 1, n, format!("L\t{n}\t0\t{label}")));
            let mut detail = format!("{} | {}", r.class, stage_summary(r));
            if r.mem_latency > 0 {
                let _ = write!(detail, " | memory {} cycles", r.mem_latency);
            }
            if r.mispredicted {
                detail.push_str(" | mispredicted branch");
                if r.resolve > 0 {
                    let _ = write!(detail, ", resolved at {}", r.resolve);
                }
            }
            if r.squashed {
                detail.push_str(" | squashed");
            }
            events.push((start, 1, n, format!("L\t{n}\t1\t{detail}")));
            let mut last = start;
            for (s, c) in r.reached_stages().take_while(|&(s, _)| s < 5) {
                events.push((c, 2, n, format!("S\t{n}\t0\t{}", STAGES[s])));
                last = c;
            }
            let end = if r.reached(5) { r.stages[5] } else { last + 1 };
            events.push((end, 3, n, format!("R\t{n}\t{n}\t{}", r.squashed as u8)));
        }
        // Stable: same-cycle events keep their per-instruction order.
        events.sort_by_key(|e| (e.0, e.1, e.2));
        let mut out = String::from("Kanata\t0004\n");
        let mut cur = events.first().map(|e| e.0).unwrap_or(0);
        let _ = writeln!(out, "C=\t{cur}");
        for (c, _, _, line) in events {
            if c > cur {
                let _ = writeln!(out, "C\t{}", c - cur);
                cur = c;
            }
            out.push_str(&line);
            out.push('\n');
        }
        out
    }
}

/// "F 10 Dc 11 ..." for the reached stages.
fn stage_summary(r: &PipeRecord) -> String {
    let mut s = String::new();
    for (i, c) in r.reached_stages() {
        if !s.is_empty() {
            s.push(' ');
        }
        s.push_str(STAGES[i]);
        s.push(' ');
        s.push_str(&c.to_string());
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push(pv: &mut PipeView, id: u64, stages: [Cycle; 6], squashed: bool) {
        pv.push(id, 0, id, 0x1000 + 4 * id, 0, OpClass::IntAlu, stages, squashed, None, 0);
    }

    #[test]
    fn ring_keeps_the_newest_records_in_order() {
        let mut pv = PipeView::new(4);
        for id in 0..10 {
            push(&mut pv, id, [id, id + 1, id + 2, id + 3, id + 4, id + 5], false);
        }
        let ids: Vec<u64> = pv.records.iter().map(|r| r.id).collect();
        assert_eq!(ids, [6, 7, 8, 9]);
        assert!(pv.records.iter().all(|r| r.stages[0] == r.id && r.pc == 0x1000 + 4 * r.id));
        let mut off = PipeView::new(0);
        push(&mut off, 1, [1; 6], false);
        assert!(off.records.is_empty());
    }

    #[test]
    fn kanata_keeps_cycle_zero_fetches_and_flushes() {
        let mut pv = PipeView::new(8);
        // Fetched in cycle 0 (an in-order core has no rename stage).
        push(&mut pv, 0, [0, 1, 0, 2, 3, 6], false);
        // Squashed before completing, then replayed.
        push(&mut pv, 1, [1, 2, 3, 4, 0, 5], true);
        push(&mut pv, 1, [8, 9, 10, 11, 12, 13], false);
        let k = pv.to_kanata();
        let lines: Vec<&str> = k.lines().collect();
        assert_eq!(&lines[..3], ["Kanata\t0004", "C=\t0", "I\t0\t0\t0"]);
        assert!(lines.contains(&"S\t0\t0\tF"), "{k}");
        assert!(lines.contains(&"R\t1\t1\t1") && lines.contains(&"R\t2\t2\t0"), "{k}");
        // The squashed attempt never completed.
        assert_eq!(k.matches("S\t1\t0\tCm").count(), 0, "{k}");
    }
}

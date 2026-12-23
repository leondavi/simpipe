//! Per-instruction pipeline timelines ("pipeview"), kept in a bounded ring
//! and exportable to the Kanata log format understood by the Konata viewer.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

use crate::types::{Addr, Cycle, OpClass};

pub const STAGES: [&str; 6] = ["F", "Dc", "Rn", "Is", "Cm", "Rt"];
pub const STAGE_NAMES: [&str; 6] = ["fetch", "decode", "rename", "issue", "complete", "retire"];

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct PipeRecord {
    /// Global uop id.
    pub id: u64,
    pub tid: u32,
    pub seq: u64,
    pub pc: Addr,
    pub uop_idx: u8,
    pub class: String,
    /// Cycle at which each stage was entered (0 = not reached).
    pub stages: [Cycle; 6],
    pub squashed: bool,
    pub mispredicted: bool,
    /// Memory access latency observed (loads), 0 otherwise.
    pub mem_latency: u32,
    pub disasm: String,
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
        mispredicted: bool,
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
        r.mispredicted = mispredicted;
        r.mem_latency = mem_latency;
        r.disasm.clear();
        self.records.push_back(r);
    }

    /// Export as a Kanata 0004 log (open with Konata).
    pub fn to_kanata(&self) -> String {
        use std::fmt::Write;
        let mut events: Vec<(Cycle, u8, String)> = Vec::new();
        for (n, r) in self.records.iter().enumerate() {
            let start = r.stages[0];
            let label = if r.disasm.is_empty() {
                format!("{:x}: {}", r.pc, r.class)
            } else {
                format!("{:x}: {}", r.pc, r.disasm)
            };
            events.push((start, 0, format!("I\t{n}\t{}\t{}", r.seq, r.tid)));
            events.push((start, 1, format!("L\t{n}\t0\t{label}")));
            if r.mispredicted {
                events.push((start, 1, format!("L\t{n}\t1\tmispredicted branch")));
            }
            let mut last = None;
            for (s, &c) in r.stages.iter().enumerate().take(5) {
                if c == 0 {
                    continue;
                }
                events.push((c, 2, format!("S\t{n}\t0\t{}", STAGES[s])));
                last = Some(c);
            }
            let end = if r.stages[5] != 0 { r.stages[5] } else { last.unwrap_or(start) + 1 };
            events.push((end, 3, format!("R\t{n}\t{}\t{}", r.id, r.squashed as u8)));
        }
        events.sort_by_key(|e| (e.0, e.1));
        let mut out = String::from("Kanata\t0004\n");
        let mut cur = events.first().map(|e| e.0).unwrap_or(0);
        let _ = writeln!(out, "C=\t{cur}");
        for (c, _, line) in events {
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

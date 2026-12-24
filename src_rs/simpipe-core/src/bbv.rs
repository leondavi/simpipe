//! Basic-block vectors for SimPoint.
//!
//! A functional run is cut into intervals of `interval` instructions. For
//! each interval one line lists, for every basic block executed in it, the
//! number of instructions it executed there, in the text format the SimPoint
//! tool reads (`.bb`, as written by other BBV generators):
//!
//! ```text
//! T:1:4032 :2:1500 :7:4468
//! ```
//!
//! `T` starts an interval, then `:id:count` pairs follow, separated by
//! spaces. Block ids are numbered from 1 in the order blocks are first
//! executed, so the file is identical on every host. A basic block starts at
//! the program's first instruction, after every branch or jump, and wherever
//! execution does not continue at the next instruction (system calls that do
//! not return, traps). The last line covers the instructions after the last
//! full interval, if any.

use std::collections::{BTreeMap, HashMap};
use std::io::Write;

use crate::isa::Frontend;
use crate::types::{Addr, SimError, SimResult};

/// Totals of a basic-block-vector run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BbvSummary {
    /// Instructions executed.
    pub insts: u64,
    /// Lines written (full intervals plus a partial last one).
    pub intervals: u64,
    /// Distinct basic blocks.
    pub blocks: u64,
}

/// Collects basic-block vectors from a stream of executed instructions.
pub struct BbvCollector {
    interval: u64,
    ids: HashMap<Addr, u32>,
    /// Instructions per block id in the current interval.
    counts: BTreeMap<u32, u64>,
    in_interval: u64,
    /// Block of the current instruction, and where the next one must be to
    /// stay in it (`None`: the next instruction starts a block).
    cur: u32,
    next_pc: Option<Addr>,
    summary: BbvSummary,
}

impl BbvCollector {
    /// `interval`: instructions per interval (at least 1).
    pub fn new(interval: u64) -> Self {
        BbvCollector {
            interval: interval.max(1),
            ids: HashMap::new(),
            counts: BTreeMap::new(),
            in_interval: 0,
            cur: 0,
            next_pc: None,
            summary: BbvSummary::default(),
        }
    }

    /// Account one executed instruction at `pc`, `len` bytes long; `ctrl`
    /// when it is a branch or jump. Returns a finished interval's line.
    pub fn instruction(&mut self, pc: Addr, len: u64, ctrl: bool) -> Option<String> {
        if self.next_pc != Some(pc) {
            let n = self.ids.len() as u32 + 1;
            self.cur = *self.ids.entry(pc).or_insert(n);
        }
        self.next_pc = if ctrl { None } else { Some(pc.wrapping_add(len)) };
        *self.counts.entry(self.cur).or_insert(0) += 1;
        self.summary.insts += 1;
        self.in_interval += 1;
        (self.in_interval == self.interval).then(|| self.flush())
    }

    /// The line of the current (partial) interval; empty if it has no
    /// instructions.
    pub fn flush(&mut self) -> String {
        if self.in_interval == 0 {
            return String::new();
        }
        let mut line = String::from("T");
        for (id, n) in std::mem::take(&mut self.counts) {
            line.push_str(&format!(":{id}:{n} "));
        }
        line.pop();
        line.push('\n');
        self.in_interval = 0;
        self.summary.intervals += 1;
        line
    }

    pub fn summary(&self) -> BbvSummary {
        BbvSummary { blocks: self.ids.len() as u64, ..self.summary }
    }
}

/// Run `fe` functionally for at most `max_insts` instructions, writing its
/// basic-block vectors (one line per `interval` instructions) to `out`.
pub fn run_bbv(fe: &mut dyn Frontend, interval: u64, max_insts: u64, out: &mut dyn Write) -> SimResult<BbvSummary> {
    if interval == 0 {
        return Err(SimError::Config("the basic-block-vector interval must be at least 1 instruction".into()));
    }
    let io = |e: std::io::Error| SimError::Other(format!("writing basic-block vectors: {e}"));
    let mut c = BbvCollector::new(interval);
    let mut buf = Vec::with_capacity(8);
    let mut n = 0;
    while n < max_insts {
        buf.clear();
        if !fe.step(&mut buf)? {
            break;
        }
        n += 1;
        let Some(first) = buf.first() else { continue };
        let ctrl = buf.iter().any(|u| u.class.is_ctrl());
        if let Some(line) = c.instruction(first.pc, first.inst_bytes as u64, ctrl) {
            out.write_all(line.as_bytes()).map_err(io)?;
        }
    }
    out.write_all(c.flush().as_bytes()).map_err(io)?;
    Ok(c.summary())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_split_at_control_flow_and_discontinuities() {
        let mut c = BbvCollector::new(5);
        // Block 1: 0x100, 0x104, branch at 0x108 (3 instructions).
        assert_eq!(c.instruction(0x100, 4, false), None);
        assert_eq!(c.instruction(0x104, 4, false), None);
        assert_eq!(c.instruction(0x108, 4, true), None);
        // Block 1 again (loop back), cut by the interval after 2.
        assert_eq!(c.instruction(0x100, 4, false), None);
        assert_eq!(c.instruction(0x104, 4, false).as_deref(), Some("T:1:5\n"));
        // A jump elsewhere without a control instruction (e.g. a trap).
        assert_eq!(c.instruction(0x200, 2, false), None);
        assert_eq!(c.instruction(0x202, 2, true), None);
        // Falling into 0x104 after a branch starts a block there (id 3).
        assert_eq!(c.instruction(0x104, 4, false), None);
        assert_eq!(c.flush(), "T:2:2 :3:1\n");
        assert_eq!(c.flush(), "");
        assert_eq!(c.summary(), BbvSummary { insts: 8, intervals: 2, blocks: 3 });
    }
}

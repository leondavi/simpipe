//! Trace-driven frontends.
//!
//! [`Gem5CsvTrace`] replays the CSV traces used by the original simpipe
//! (sampled from gem5's FlexCPU running RISC-V code). Columns:
//! `tick_rec,pc,dpc,pc_req_,dpc_req,m_inst,inst_grp,cname,br_taken[,anomaly]`.
//! Instructions are decoded from `m_inst`, so register dependencies and
//! operation classes are exact; memory addresses are not in the trace, so
//! loads/stores are timed as L1 hits.

use crate::isa::riscv::decode::{decode, Op};
use crate::isa::riscv::{disasm, jump_kind, op_class, uop_template};
use crate::isa::{Frontend, RegValue};
use crate::mem::GuestMemory;
use crate::types::*;

#[derive(Clone, Debug)]
pub struct TraceRow {
    pub pc: Addr,
    pub raw: u32,
    pub br_taken: bool,
    pub name: String,
}

#[derive(Clone)]
pub struct Gem5CsvTrace {
    rows: Vec<TraceRow>,
    pos: usize,
    mem: GuestMemory,
    empty: Vec<u8>,
}

impl Gem5CsvTrace {
    /// Parse a trace (one CSV file's text). Reversed traces (newest first,
    /// as dumped by some gem5 scripts) are detected and reordered.
    pub fn from_csv(text: &str) -> SimResult<Self> {
        let mut lines = text.lines().filter(|l| !l.trim().is_empty());
        let header_line = lines.next().ok_or_else(|| SimError::Load("empty trace".into()))?;
        let header: Vec<String> = header_line.split(',').map(|s| s.trim().to_string()).collect();
        let col = |name: &str| header.iter().position(|h| h == name);
        let (Some(c_pc), Some(c_inst)) = (col("pc"), col("m_inst")) else {
            return Err(SimError::Load("trace header must contain `pc` and `m_inst` columns".into()));
        };
        let c_tick = col("tick_rec");
        let c_taken = col("br_taken");
        let c_name = col("cname");
        let mut rows = Vec::new();
        let mut ticks = Vec::new();
        for (n, l) in lines.enumerate() {
            let f: Vec<&str> = l.split(',').map(|s| s.trim()).collect();
            let get = |c: usize| -> SimResult<u64> {
                f.get(c)
                    .and_then(|v| v.parse::<u64>().ok())
                    .ok_or_else(|| SimError::Load(format!("trace row {}: bad field {c}", n + 2)))
            };
            rows.push(TraceRow {
                pc: get(c_pc)?,
                raw: get(c_inst)? as u32,
                br_taken: c_taken.map(|c| get(c).unwrap_or(0) != 0).unwrap_or(false),
                name: c_name.and_then(|c| f.get(c).map(|s| s.to_string())).unwrap_or_default(),
            });
            if let Some(c) = c_tick {
                ticks.push(get(c).unwrap_or(0));
            }
        }
        if reversed(&rows, &ticks) {
            rows.reverse();
        }
        Ok(Gem5CsvTrace { rows, pos: 0, mem: GuestMemory::new(), empty: Vec::new() })
    }

    /// Load all `<prefix><n>.csv` files of a directory in numeric order, or a single file.
    pub fn from_path(path: &str, prefix: &str) -> SimResult<Self> {
        let p = std::path::Path::new(path);
        if p.is_file() {
            let text = std::fs::read_to_string(p).map_err(|e| SimError::Load(format!("{path}: {e}")))?;
            return Self::from_csv(&text);
        }
        let mut files: Vec<(u64, std::path::PathBuf)> = std::fs::read_dir(p)
            .map_err(|e| SimError::Load(format!("{path}: {e}")))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|f| {
                let n = f.file_name().and_then(|n| n.to_str()).unwrap_or("");
                n.ends_with(".csv") && n.starts_with(prefix)
            })
            .map(|f| {
                let stem = f.file_stem().and_then(|s| s.to_str()).unwrap_or("").to_string();
                let num = stem.rsplit('_').next().and_then(|s| s.parse().ok()).unwrap_or(0);
                (num, f)
            })
            .collect();
        files.sort();
        let mut all = Vec::new();
        for (_, f) in files {
            let text = std::fs::read_to_string(&f).map_err(|e| SimError::Load(e.to_string()))?;
            all.extend(Self::from_csv(&text)?.rows);
        }
        if all.is_empty() {
            return Err(SimError::Load(format!("no `{prefix}*.csv` traces in {path}")));
        }
        Ok(Gem5CsvTrace { rows: all, pos: 0, mem: GuestMemory::new(), empty: Vec::new() })
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }
    pub fn truncate(&mut self, n: usize) {
        self.rows.truncate(n);
    }
}

/// Is the trace newest-first? Decided by the tick column; when the ticks do
/// not tell (all rows in one tick, or no tick column), by which direction
/// more consecutive rows continue at the next sequential PC.
fn reversed(rows: &[TraceRow], ticks: &[u64]) -> bool {
    if let (Some(&a), Some(&b)) = (ticks.first(), ticks.last()) {
        if a != b {
            return a > b;
        }
    }
    let len = |r: &TraceRow| decode(r.raw).len as u64;
    let (mut fwd, mut back) = (0, 0);
    for w in rows.windows(2) {
        fwd += usize::from(w[1].pc == w[0].pc.wrapping_add(len(&w[0])));
        back += usize::from(w[0].pc == w[1].pc.wrapping_add(len(&w[1])));
    }
    back > fwd
}

impl Frontend for Gem5CsvTrace {
    fn isa(&self) -> Isa {
        Isa::Trace
    }

    fn step(&mut self, out: &mut Vec<MicroOp>) -> SimResult<bool> {
        let Some(r) = self.rows.get(self.pos) else { return Ok(false) };
        let inst = decode(r.raw);
        if inst.op == Op::Illegal {
            return Err(SimError::IllegalInstruction { pc: r.pc, raw: r.raw as u64 });
        }
        let mut u = uop_template(r.pc, &inst);
        u.seq = self.pos as u64;
        let next_pc = self.rows.get(self.pos + 1).map(|n| n.pc);
        match op_class(inst.op) {
            OpClass::Branch => {
                let taken = r.br_taken || next_pc.map(|n| n != r.pc + inst.len as u64).unwrap_or(false);
                u.branch =
                    Some(BranchInfo { kind: BranchKind::Cond, taken, target: r.pc.wrapping_add(inst.imm as u64) });
            }
            OpClass::Jump => {
                let target = next_pc.unwrap_or(r.pc.wrapping_add(inst.imm as u64));
                u.branch = Some(BranchInfo { kind: jump_kind(&inst), taken: true, target });
            }
            _ => {}
        }
        out.push(u);
        self.pos += 1;
        Ok(true)
    }

    fn exit_code(&self) -> Option<i64> {
        if self.pos >= self.rows.len() {
            Some(0)
        } else {
            None
        }
    }
    fn pc(&self) -> Addr {
        self.rows.get(self.pos).map(|r| r.pc).unwrap_or(0)
    }
    fn instret(&self) -> u64 {
        self.pos as u64
    }
    fn disasm(&mut self, pc: Addr) -> (String, u8) {
        match self.rows.iter().find(|r| r.pc == pc) {
            Some(r) => {
                let i = decode(r.raw);
                (disasm::disasm(&i, pc), i.len)
            }
            None => (String::new(), 4),
        }
    }
    fn output(&self) -> &[u8] {
        &self.empty
    }
    fn regs(&self) -> Vec<RegValue> {
        vec![RegValue { name: "pc".into(), value: self.pc() }]
    }
    fn memory(&mut self) -> &mut GuestMemory {
        &mut self.mem
    }
    fn reg_name(&self, r: u16) -> String {
        crate::isa::riscv::ABI_NAMES.get(r as usize).map(|s| s.to_string()).unwrap_or(format!("f{}", r - 32))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parses_legacy_trace() {
        let csv = "tick_rec,pc,dpc,pc_req_,dpc_req,m_inst,inst_grp,cname,br_taken\n\
                   3,68136,4,68136,0,16318499,2,sb,0\n\
                   1,68128,4,68128,0,1555,0,addi,0\n";
        let mut t = Gem5CsvTrace::from_csv(csv).unwrap();
        assert_eq!(t.len(), 2);
        let mut out = vec![];
        assert!(t.step(&mut out).unwrap());
        assert_eq!(out[0].pc, 68128); // reversed into program order
        assert_eq!(out[0].class, OpClass::IntAlu);
    }

    #[test]
    fn newest_first_trace_with_one_tick_is_reordered() {
        // All rows share a tick: the order comes from PC continuity.
        // lbu a5,0(a0); addi a0,a0,1; bne a5,zero,-8 (taken back to lbu).
        let csv = "tick_rec,pc,m_inst,br_taken\n\
                   7,4104,4261911779,1\n\
                   7,4100,1377555,0\n\
                   7,4096,345987,0\n";
        let mut t = Gem5CsvTrace::from_csv(csv).unwrap();
        let mut out = vec![];
        while t.step(&mut out).unwrap() {}
        assert_eq!(out.iter().map(|u| u.pc).collect::<Vec<_>>(), [4096, 4100, 4104]);
        // Register dependencies come from the decoded instruction.
        assert_eq!((out[0].class, out[0].srcs[0], out[0].dsts[0]), (OpClass::Load, 10, 15));
        assert_eq!((out[1].srcs[0], out[1].dsts[0]), (10, 10));
        assert_eq!(out[2].src_iter().collect::<Vec<_>>(), [15]);
        let b = out[2].branch.unwrap();
        assert!(b.taken && b.target == 4096);
    }
}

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

/// A parse error of trace file `path`, with the file named.
fn in_file(e: SimError, path: &str) -> SimError {
    match e {
        SimError::Load(m) => SimError::Load(format!("{path}: {m}")),
        e => e,
    }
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
                let v = f.get(c).copied().unwrap_or_default();
                v.parse::<u64>().map_err(|_| {
                    let what = if v.is_empty() { "is missing".to_string() } else { format!("is `{v}`") };
                    SimError::Load(format!(
                        "trace row {}: column `{}` {what}; it must be a decimal number",
                        n + 2,
                        header.get(c).map(String::as_str).unwrap_or("?")
                    ))
                })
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

    /// Load a single trace file, or every `<prefix>*.csv` file of a
    /// directory concatenated in thread order (see [`Gem5CsvTrace::threads_in_dir`]).
    pub fn from_path(path: &str, prefix: &str) -> SimResult<Self> {
        let p = std::path::Path::new(path);
        if p.is_file() {
            let text = crate::hostpath::read_input_string(p, crate::hostpath::MAX_PROGRAM_BYTES)
                .map_err(|e| SimError::Load(format!("{path}: {e}")))?;
            return Self::from_csv(&text).map_err(|e| in_file(e, path));
        }
        let rows = Self::threads_in_dir(path, prefix)?.into_iter().flat_map(|t| t.rows).collect();
        Ok(Gem5CsvTrace { rows, pos: 0, mem: GuestMemory::new(), empty: Vec::new() })
    }

    /// The per-thread traces of a directory of `<prefix>*.csv` files, in
    /// ascending thread id. Files are named `histtab_tid_<tid>_ctr_<n>.csv`:
    /// the files of one thread id are the consecutive parts of its trace and
    /// are joined in ascending `<n>`. A file name without a `tid_<tid>` field
    /// is one thread's whole trace, ordered by its trailing number.
    pub fn threads_in_dir(path: &str, prefix: &str) -> SimResult<Vec<Self>> {
        let mut files: Vec<((u64, u64), std::path::PathBuf)> = std::fs::read_dir(path)
            .map_err(|e| SimError::Load(format!("{path}: {e}")))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|f| {
                let n = f.file_name().and_then(|n| n.to_str()).unwrap_or("");
                crate::hostpath::has_extension(n, "csv") && n.starts_with(prefix)
            })
            .map(|f| (trace_file_key(f.file_stem().and_then(|s| s.to_str()).unwrap_or("")), f))
            .collect();
        // Equal keys (`a_1.csv`, `b_1.csv`) fall back to the file name.
        files.sort();
        let mut threads: Vec<(u64, Self)> = Vec::new();
        for ((tid, _), f) in files {
            let text = crate::hostpath::read_input_string(&f, crate::hostpath::MAX_PROGRAM_BYTES)
                .map_err(|e| SimError::Load(format!("{}: {e}", f.display())))?;
            let part = Self::from_csv(&text).map_err(|e| in_file(e, &f.display().to_string()))?.rows;
            match threads.last_mut() {
                Some((t, trace)) if *t == tid => trace.rows.extend(part),
                _ => {
                    threads.push((tid, Gem5CsvTrace { rows: part, pos: 0, mem: GuestMemory::new(), empty: Vec::new() }))
                }
            }
        }
        if threads.iter().all(|(_, t)| t.rows.is_empty()) {
            return Err(SimError::Load(format!("no `{prefix}*.csv` traces in {path}")));
        }
        Ok(threads.into_iter().map(|(_, t)| t).collect())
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

/// `(thread id, part)` of a trace file stem: `histtab_tid_3_ctr_1` is part 1
/// of thread 3; a stem without a `tid` field is thread `<trailing number>`.
fn trace_file_key(stem: &str) -> (u64, u64) {
    let fields: Vec<&str> = stem.split('_').collect();
    let after = |key: &str| fields.windows(2).find(|w| w[0] == key).and_then(|w| w[1].parse().ok());
    let trailing = fields.last().and_then(|s| s.parse().ok()).unwrap_or(0);
    match after("tid") {
        Some(tid) => (tid, after("ctr").unwrap_or(trailing)),
        None => (trailing, 0),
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
    fn malformed_rows_name_the_column_and_the_file() {
        let e = Gem5CsvTrace::from_csv("pc,m_inst\n4096,zzz\n").err().unwrap().to_string();
        assert!(e.contains("trace row 2: column `m_inst` is `zzz`; it must be a decimal number"), "{e}");
        let e = Gem5CsvTrace::from_csv("pc,m_inst\n4096\n").err().unwrap().to_string();
        assert!(e.contains("column `m_inst` is missing"), "{e}");
        let dir = std::env::temp_dir().join(format!("simpipe-trace-msg-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("t.csv");
        std::fs::write(&f, "pc,m_inst\n0x10,19\n").unwrap();
        let e = Gem5CsvTrace::from_path(&f.to_string_lossy(), "").err().unwrap().to_string();
        assert!(e.contains("t.csv: trace row 2: column `pc` is `0x10`"), "{e}");
        std::fs::remove_dir_all(&dir).ok();
    }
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

    #[test]
    fn trace_files_order_by_thread_then_part() {
        assert_eq!(trace_file_key("histtab_tid_0_ctr_0"), (0, 0));
        assert_eq!(trace_file_key("histtab_tid_12_ctr_3"), (12, 3));
        assert_eq!(trace_file_key("histtab_tid_2"), (2, 2));
        assert_eq!(trace_file_key("trace_7"), (7, 0));
        assert_eq!(trace_file_key("trace"), (0, 0));
        let mut keys = ["histtab_tid_10_ctr_0", "histtab_tid_2_ctr_1", "histtab_tid_2_ctr_0", "histtab_tid_1_ctr_9"]
            .map(trace_file_key);
        keys.sort();
        assert_eq!(keys, [(1, 9), (2, 0), (2, 1), (10, 0)]);
    }
}

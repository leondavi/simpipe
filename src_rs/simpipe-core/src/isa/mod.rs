//! ISA frontends.
//!
//! A frontend is a functional model: it executes a program instruction by
//! instruction and reports each dynamic macro-instruction as one or more
//! [`MicroOp`]s. Timing models are *functional-first*: they consume the
//! correct-path micro-op stream and decide when things happen, which keeps
//! architectural results exact regardless of the micro-architecture.

pub mod riscv;
pub mod x86;

use crate::mem::GuestMemory;
use crate::types::{Addr, ArchReg, Isa, MicroOp, SimResult};

/// A named architectural register value, for inspection.
#[derive(Clone, Debug)]
pub struct RegValue {
    pub name: String,
    pub value: u64,
}

pub trait Frontend: Send {
    fn isa(&self) -> Isa;

    /// Execute one macro-instruction and append its micro-ops to `out`.
    /// Returns `Ok(false)` when the program has finished (nothing appended).
    fn step(&mut self, out: &mut Vec<MicroOp>) -> SimResult<bool>;

    /// Exit code once the program has terminated.
    fn exit_code(&self) -> Option<i64>;

    /// PC of the next instruction to execute.
    fn pc(&self) -> Addr;

    /// Retired macro-instructions so far.
    fn instret(&self) -> u64;

    /// Disassemble the instruction at `pc` (empty if not decodable).
    fn disasm(&mut self, pc: Addr) -> (String, u8);

    /// Program output (stdout and stderr interleaved).
    fn output(&self) -> &[u8];

    /// Architectural register state.
    fn regs(&self) -> Vec<RegValue>;

    fn memory(&mut self) -> &mut GuestMemory;

    /// Human-readable name for an arch register index used in micro-ops.
    fn reg_name(&self, r: u16) -> String {
        format!("r{r}")
    }

    /// Architectural integer registers held by the committed state (they are
    /// reserved out of the physical register file). RISC-V: x1..x31.
    fn arch_int_regs(&self) -> u32 {
        31
    }

    /// Architectural floating-point/vector registers.
    fn arch_fp_regs(&self) -> u32 {
        32
    }

    /// A flags register that is stored alongside an integer result (x86
    /// RFLAGS): a micro-op writing it together with an integer register
    /// consumes one physical register, not two.
    fn flags_reg(&self) -> Option<ArchReg> {
        None
    }

    /// Hardware thread id seen by the program (RISC-V `mhartid`).
    fn set_hart_id(&mut self, _id: u64) {}

    /// Unimplemented syscalls the program made: number -> count.
    fn unknown_syscalls(&self) -> std::collections::BTreeMap<u64, u64> {
        Default::default()
    }

    /// Stop with an error at the first unimplemented syscall instead of
    /// returning -ENOSYS to the program.
    fn set_strict_syscalls(&mut self, _on: bool) {}

    /// Guest memory protection: fault on accesses to never-mapped pages
    /// (`strict`) and limit the allocated memory to `max_mb` MiB (0 = none).
    fn set_memory_protection(&mut self, strict: bool, max_mb: u64) {
        let m = self.memory();
        m.set_strict(strict);
        m.set_max_pages(usize::try_from(max_mb.saturating_mul(256)).unwrap_or(usize::MAX));
    }

    /// Region-of-interest markers seen so far: (instret, begin?).
    fn roi_events(&self) -> &[(u64, bool)] {
        &[]
    }
}

/// Run a frontend functionally (no timing) for at most `max_insts`.
pub fn run_functional(fe: &mut dyn Frontend, max_insts: u64) -> SimResult<u64> {
    let mut buf = Vec::with_capacity(8);
    let mut n = 0;
    while n < max_insts {
        buf.clear();
        if !fe.step(&mut buf)? {
            break;
        }
        n += 1;
    }
    Ok(n)
}

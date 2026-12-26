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

/// Micro-architecture parameters a functional frontend needs to form its
/// micro-ops (and, for VLEN, to execute).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UarchParams {
    /// RISC-V vector register length in bits.
    pub vlen: u32,
    /// Bits of a vector register the vector unit processes per beat.
    pub vec_datapath_bits: u32,
    /// L1 data-cache line size in bytes.
    pub line_bytes: u32,
}

pub trait Frontend: Send {
    fn isa(&self) -> Isa;

    /// Execute one macro-instruction and append its micro-ops to `out`.
    /// Returns `Ok(false)` when the program has finished (nothing appended).
    fn step(&mut self, out: &mut Vec<MicroOp>) -> SimResult<bool>;

    /// Execute one macro-instruction exactly as [`Frontend::step`] does, for
    /// an untimed run that does not need its micro-ops: a frontend may skip
    /// building them. `scratch` is a buffer the call may use; its contents
    /// afterwards are unspecified.
    fn step_untimed(&mut self, scratch: &mut Vec<MicroOp>) -> SimResult<bool> {
        scratch.clear();
        self.step(scratch)
    }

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

    /// The capture behind [`Frontend::output`], when the output can be
    /// truncated in the middle (programs with a Linux environment).
    fn output_capture(&self) -> Option<&crate::syscall::capture::OutputCapture> {
        None
    }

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
        crate::types::Isa::Trace.arch_regs().0
    }

    /// Architectural floating-point/vector registers.
    fn arch_fp_regs(&self) -> u32 {
        crate::types::Isa::Trace.arch_regs().1
    }

    /// Architectural vector registers (RISC-V V: v0..v31 at 64..95).
    fn arch_vec_regs(&self) -> u32 {
        0
    }

    /// Set the micro-architecture parameters (before the program runs).
    fn set_uarch(&mut self, _p: &UarchParams) {}

    /// A flags register that is stored alongside an integer result (x86
    /// RFLAGS): a micro-op writing it together with an integer register
    /// consumes one physical register, not two.
    fn flags_reg(&self) -> Option<ArchReg> {
        None
    }

    /// The hardware thread an independent program runs on, which `getcpu`
    /// reports (a multithreaded process reports its thread's context).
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

    /// The process's simulated clock (`None` for a trace, which has no
    /// program to read it).
    fn guest_clock(&mut self) -> Option<&mut crate::guest_time::GuestClock> {
        None
    }

    /// Append the process's architectural state to a checkpoint
    /// ([`crate::checkpoint`]), or say why this frontend cannot be saved.
    fn save_checkpoint(&self, _e: &mut crate::checkpoint::Enc) -> Result<(), String> {
        Err(format!("{} programs cannot be checkpointed", self.isa().name()))
    }

    /// Give the process's clock the timing simulation's clock and the core
    /// frequency ([`crate::guest_time`]).
    fn attach_clock(&mut self, sim: &crate::guest_time::SimClock, freq_ghz: f64) {
        let n = self.instret();
        if let Some(c) = self.guest_clock() {
            c.set_freq_ghz(freq_ghz, n);
            c.attach(sim.clone(), n);
        }
    }

    /// Make the process's clock follow the simulation clock (`timed`) or
    /// count one cycle per instruction.
    fn clock_timed(&mut self, timed: bool) {
        let n = self.instret();
        if let Some(c) = self.guest_clock() {
            c.set_timed(timed, n);
        }
    }

    /// Vector register length in bits (RISC-V VLEN; 0 without vectors).
    fn vlen_bits(&self) -> u32 {
        0
    }

    /// Cache-block size the program sees (RISC-V Zicbo instructions and
    /// hwprobe; 0 where there is none).
    fn cache_block_bytes(&self) -> u32 {
        0
    }

    /// Regular files the program created or changed in its guest file
    /// system: (guest path, contents), in path order.
    fn written_files(&self) -> Vec<(String, Vec<u8>)> {
        Vec::new()
    }

    // ------------------------------------------------- wrong-path execution
    // A timing model that fetches down a mispredicted path drives these:
    // `spec_enter` once at the start of the wrong path, `spec_step` for each
    // wrong-path instruction (`spec_redirect` when the branch predictor sends
    // the wrong path elsewhere), and `spec_exit` when the mispredicted branch
    // resolves. Between enter and exit the frontend may compute anything;
    // `spec_exit` must restore the architectural state (registers, memory,
    // PC, counters) exactly as it was at `spec_enter`, and nothing outside
    // the frontend (system calls, program output, files) may be touched.

    /// Save the architectural state and continue execution at `pc` on a
    /// wrong path. Returns false if the frontend does not support it (the
    /// timing model then stalls fetch until the branch resolves).
    fn spec_enter(&mut self, _pc: Addr) -> bool {
        false
    }

    /// Execute one wrong-path macro-instruction and append its micro-ops to
    /// `out`. Returns false, appending nothing, where the wrong path must
    /// stop: a system call or other serializing instruction, an illegal
    /// instruction, a memory fault, a write that would allocate memory, or
    /// the end of the program.
    fn spec_step(&mut self, _out: &mut Vec<MicroOp>) -> bool {
        false
    }

    /// Continue the wrong path at `pc`.
    fn spec_redirect(&mut self, _pc: Addr) {}

    /// Leave the wrong path: restore the state saved by `spec_enter`.
    fn spec_exit(&mut self) {}
    /// The process state threads share (guest memory and the Linux
    /// environment), for frontends that support `clone` threads (see
    /// [`crate::threads`]). `None` if the frontend has no threads.
    fn thread_parts(&mut self) -> Option<ThreadParts<'_>> {
        None
    }

    /// A new thread of this process: a copy of the architectural state as it
    /// is after the `clone` syscall that creates it, returning 0, on stack
    /// `stack` (unchanged if 0) and with thread pointer `tls` if given. Its
    /// shared state ([`Frontend::thread_parts`]) is left empty: the process
    /// swaps its own in whenever the thread runs.
    fn spawn_thread(&mut self, _stack: u64, _tls: Option<u64>) -> Option<Box<dyn Frontend>> {
        None
    }

    /// Set the return value of the syscall the thread is blocked in (a timed
    /// futex wait that expired).
    fn set_syscall_return(&mut self, _value: i64) {}

    /// Address of the load-reserved reservation (RISC-V LR/SC), if any.
    fn reservation(&self) -> Option<Addr> {
        None
    }

    /// Drop the load-reserved reservation: another thread stored to the
    /// reserved bytes, or the thread was switched out.
    fn clear_reservation(&mut self) {}

    /// The last instruction's store micro-op wrote nothing (a failed
    /// store-conditional).
    fn store_suppressed(&self) -> bool {
        false
    }

    /// The hardware context has no runnable thread right now: the last
    /// `step` returned `Ok(true)` without micro-ops and must be retried
    /// later (see [`crate::threads::HwContext`]).
    fn waiting(&self) -> bool {
        false
    }

    /// Give the program the GPU of a heterogeneous simulation (its device
    /// system calls, see `hetero`). Frontends without system calls ignore it.
    fn attach_gpu(&mut self, _dev: crate::hetero::DeviceHandle) {}

    /// Give the program its core's custom units (RISC-V `cx`, the
    /// `SIMPIPE_CX` system call); `hart` is its hart within the core.
    fn attach_custom(&mut self, _port: crate::ext::CustomPort, _hart: u32) {}

    /// The dynamic timing of custom-unit instruction `seq` (of the unit in
    /// `slot`). `lines` is cleared, then filled with the call's cache-line
    /// addresses: reads first, then writes with bit 0 set. `None`: use the
    /// unit's static timing (counted as a timing fallback).
    fn custom_timing(&self, _seq: u64, _slot: u8, _lines: &mut Vec<u64>) -> Option<crate::ext::CxTiming> {
        None
    }
}

/// Mutable access to the state the threads of a process share.
pub struct ThreadParts<'a> {
    pub mem: &'a mut Box<GuestMemory>,
    pub env: &'a mut Box<crate::syscall::LinuxEnv>,
}

/// Switch a frontend's clock between following the timing simulation
/// (`timed`) and counting one cycle per instruction.
pub fn set_clock_timed(fe: &mut dyn Frontend, timed: bool) {
    fe.clock_timed(timed);
}

/// Run a frontend functionally (no timing) for at most `max_insts`.
pub fn run_functional(fe: &mut dyn Frontend, max_insts: u64) -> SimResult<u64> {
    let mut buf = Vec::with_capacity(8);
    let mut n = 0;
    while n < max_insts {
        if !fe.step_untimed(&mut buf)? {
            break;
        }
        n += 1;
    }
    Ok(n)
}

/// After `getcpu` of an independent program (which reports CPU 0), write the
/// hardware thread it runs on to `*cpu`. A multithreaded process's thread
/// table already reported the context the thread runs on.
pub(crate) fn report_cpu(env: &crate::syscall::LinuxEnv, mem: &mut crate::mem::GuestMemory, cpu: u64, hart: u64) {
    if env.threads.is_none() && cpu != 0 {
        mem.write_u32(cpu, hart as u32);
    }
}

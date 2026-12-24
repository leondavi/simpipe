//! Checkpoint state of an x86-64 process (see [`crate::checkpoint`]).

use super::*;
use crate::checkpoint::{Dec, Enc, ISA_X86, TAG_CPU};

impl X86Frontend {
    /// Write the CPU, memory and environment sections.
    pub(crate) fn save_state(&self, e: &mut Enc) {
        e.tag(TAG_CPU);
        e.u8(ISA_X86);
        for r in &self.gpr {
            e.u64(*r);
        }
        e.u64(self.rip);
        e.u64(self.rflags);
        for x in &self.xmm {
            e.u128(*x);
        }
        e.u64(self.fs_base);
        e.u64(self.gs_base);
        e.opt_i64(self.exit);
        e.u64(self.instret);
        e.u64(self.seq);
        e.u64(self.tsc);
        e.u32(self.mxcsr);
        self.fpu.save_checkpoint(e);
        self.mem.save_checkpoint(e);
        self.env.save_checkpoint(e, self.instret);
    }

    /// Rebuild a process from the sections written by `save_state` (after
    /// the CPU tag and ISA byte).
    pub(crate) fn restore_checkpoint(d: &mut Dec) -> SimResult<Self> {
        let mut gpr = [0u64; 16];
        for r in gpr.iter_mut() {
            *r = d.u64()?;
        }
        let rip = d.u64()?;
        let rflags = d.u64()?;
        let mut xmm = [0u128; 16];
        for x in xmm.iter_mut() {
            *x = d.u128()?;
        }
        let fs_base = d.u64()?;
        let gs_base = d.u64()?;
        let exit = d.opt_i64()?;
        let instret = d.u64()?;
        let seq = d.u64()?;
        let tsc = d.u64()?;
        let mxcsr = d.u32()?;
        let fpu = x87::X87::restore_checkpoint(d)?;
        let mem = GuestMemory::restore_checkpoint(d)?;
        let env = LinuxEnv::restore_checkpoint(d, instret)?;
        let mut fe = Self::blank(mem, env.brk_base);
        fe.env = Box::new(env);
        fe.gpr = gpr;
        fe.rip = rip;
        fe.rflags = rflags;
        fe.xmm = xmm;
        fe.fs_base = fs_base;
        fe.gs_base = gs_base;
        fe.exit = exit;
        fe.instret = instret;
        fe.seq = seq;
        fe.tsc = tsc;
        fe.mxcsr = mxcsr;
        fe.fpu = fpu;
        Ok(fe)
    }
}

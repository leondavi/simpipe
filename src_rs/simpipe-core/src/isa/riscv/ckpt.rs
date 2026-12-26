//! Checkpoint state of a RISC-V process (see [`crate::checkpoint`]).

use super::*;
use crate::checkpoint::{Dec, Enc, ISA_RISCV, TAG_CPU};

impl RiscvFrontend {
    /// Write the CPU, memory and environment sections.
    pub(crate) fn save_state(&self, e: &mut Enc) {
        e.tag(TAG_CPU);
        e.u8(ISA_RISCV);
        for r in self.x.iter().chain(self.f.iter()) {
            e.u64(*r);
        }
        e.u64(self.pc);
        e.u32(self.fcsr);
        e.u64(self.instret);
        e.opt_i64(self.exit);
        e.opt_u64(self.reservation);
        e.opt_u64(self.tohost);
        e.u64(self.hart_id);
        // Vector state: VLEN, v0..v31 and the vector CSRs.
        e.u32(self.v.vlenb as u32 * 8);
        e.raw(&self.v.regs);
        e.u64(self.v.vl);
        e.u64(self.v.vtype);
        e.u64(self.v.vstart);
        e.u8(self.v.vxrm);
        e.bool(self.v.vxsat);
        e.u64(self.cbo_bytes);
        self.mem.save_checkpoint(e);
        self.env.save_checkpoint(e, self.instret);
    }

    /// Rebuild a process from the sections written by `save_state` (after
    /// the CPU tag and ISA byte).
    pub(crate) fn restore_checkpoint(d: &mut Dec) -> SimResult<Self> {
        let mut x = [0u64; 32];
        let mut f = [0u64; 32];
        for r in x.iter_mut().chain(f.iter_mut()) {
            *r = d.u64()?;
        }
        x[0] = 0;
        let pc = d.u64()?;
        let fcsr = d.u32()? & 0xff;
        let instret = d.u64()?;
        let exit = d.opt_i64()?;
        let reservation = d.opt_u64()?;
        let tohost = d.opt_u64()?;
        let hart_id = d.u64()?;
        let vlen = d.u32()?;
        if !(128..=65536).contains(&vlen) || !vlen.is_power_of_two() {
            return Err(SimError::Load(format!("checkpoint: invalid vector length {vlen}")));
        }
        let mut v = VState::new(vlen);
        let n = v.regs.len();
        v.regs.copy_from_slice(d.raw(n)?);
        v.vl = d.u64()?;
        v.vtype = d.u64()?;
        v.vstart = d.u64()?;
        v.vxrm = d.u8()? & 3;
        v.vxsat = d.bool()?;
        let cbo_bytes = d.u64()?;
        let mem = GuestMemory::restore_checkpoint(d)?;
        let env = LinuxEnv::restore_checkpoint(d, instret)?;
        Ok(RiscvFrontend {
            x,
            f,
            pc,
            fcsr,
            mem: Box::new(mem),
            env: Box::new(env),
            instret,
            exit,
            reservation,
            sc_failed: false,
            tohost,
            dcache: vec![EMPTY_DENTRY; DCACHE_SIZE].into_boxed_slice(),
            code_lo: u64::MAX,
            code_hi: 0,
            hart_id,
            fetch_fault: None,
            v,
            vplan: VPlan::Nop,
            vacc: Vec::with_capacity(64),
            vtiming: VTiming { vlenb: vlen / 8, datapath_bits: 128, line_bytes: cbo_bytes as u32 },
            cbo_bytes,
            spec_saved: None,
            custom: None,
            cx_hart: 0,
            cx_serial: 0,
        })
    }
}

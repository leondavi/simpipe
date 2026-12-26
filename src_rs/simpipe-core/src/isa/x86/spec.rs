//! Wrong-path execution support (see the `spec_*` methods of
//! [`crate::isa::Frontend`]).
//!
//! At `spec_enter` the whole frontend except its memory, its Linux
//! environment and its decode cache is cloned, so every architectural field
//! (present or added later, x87 and SSE state included) is saved; the memory
//! switches to speculative mode, where stores go to an overlay. `spec_exit`
//! swaps the saved copy back in and drops the overlay. The decode cache checks the instruction
//! bytes on every hit, so it needs no repair. `syscall`, `cpuid`, `rdtsc`
//! and fences stop the wrong path before they execute, so the environment
//! is never touched.

use super::{Op, X86Frontend, EXIT_TRAMPOLINE};
use crate::isa::Frontend;
use crate::syscall::LinuxEnv;
use crate::types::{Addr, MicroOp};

impl X86Frontend {
    pub(super) fn wp_enter(&mut self, pc: Addr) -> bool {
        if self.spec_saved.is_some() || self.exit.is_some() {
            return false;
        }
        let mem = std::mem::take(&mut self.mem);
        let env = std::mem::replace(&mut self.env, Box::new(LinuxEnv::new(0)));
        let dc = (
            std::mem::take(&mut self.dc_tag),
            std::mem::take(&mut self.dc_raw),
            std::mem::take(&mut self.dc_raw2),
            std::mem::take(&mut self.dc_inst),
        );
        let saved = Box::new(self.clone());
        self.mem = mem;
        self.env = env;
        (self.dc_tag, self.dc_raw, self.dc_raw2, self.dc_inst) = dc;
        self.spec_saved = Some(saved);
        self.mem.spec_begin();
        self.rip = pc;
        true
    }

    pub(super) fn wp_step(&mut self, out: &mut Vec<MicroOp>) -> bool {
        if self.spec_saved.is_none() || self.exit.is_some() || self.rip == EXIT_TRAMPOLINE {
            return false;
        }
        let inst = match self.fetch_decode() {
            Ok(i) => i,
            Err(_) => {
                self.mem.take_fault();
                return false;
            }
        };
        if matches!(inst.op, Op::Syscall | Op::Cpuid | Op::Rdtsc | Op::Fence(_) | Op::Ud2 | Op::Hlt | Op::Int3) {
            return false;
        }
        let n = out.len();
        match self.step(out) {
            Ok(true) if !out[n..].iter().any(|u| u.serialize) => true,
            _ => {
                out.truncate(n);
                self.mem.take_fault();
                false
            }
        }
    }

    /// The architectural state: the saved copy while a wrong path executes.
    #[inline]
    pub(super) fn arch(&self) -> &Self {
        self.spec_saved.as_deref().unwrap_or(self)
    }

    pub(super) fn wp_redirect(&mut self, pc: Addr) {
        if self.spec_saved.is_some() {
            self.rip = pc;
        }
    }

    pub(super) fn wp_exit(&mut self) {
        let Some(mut saved) = self.spec_saved.take() else { return };
        self.mem.spec_end(|_, _| {});
        std::mem::swap(&mut saved.mem, &mut self.mem);
        std::mem::swap(&mut saved.env, &mut self.env);
        std::mem::swap(&mut saved.dc_tag, &mut self.dc_tag);
        std::mem::swap(&mut saved.dc_raw, &mut self.dc_raw);
        std::mem::swap(&mut saved.dc_raw2, &mut self.dc_raw2);
        std::mem::swap(&mut saved.dc_inst, &mut self.dc_inst);
        *self = *saved;
    }
}

#[cfg(test)]
mod tests {
    use crate::isa::x86::X86Frontend;
    use crate::isa::Frontend;
    use crate::types::MicroOp;

    #[test]
    fn wrong_path_state_is_restored_exactly() {
        // mov rax, 5; mov [rsp-8], rax; add rax, 1; push rax; pxor xmm0, xmm0
        // (wrong path from here) mov qword [rsp], 0; dec rax; syscall; nop
        let code = [
            0x48, 0xc7, 0xc0, 0x05, 0x00, 0x00, 0x00, // 0: mov rax, 5
            0x48, 0x89, 0x44, 0x24, 0xf8, // 7: mov [rsp-8], rax
            0x48, 0x83, 0xc0, 0x01, // 12: add rax, 1
            0x50, // 16: push rax
            0x66, 0x0f, 0xef, 0xc0, // 17: pxor xmm0, xmm0
            0x48, 0xc7, 0x04, 0x24, 0x00, 0x00, 0x00, 0x00, // 21: mov qword [rsp], 0
            0x48, 0xff, 0xc8, // 29: dec rax
            0x66, 0x0f, 0x76, 0xc0, // 32: pcmpeqd xmm0, xmm0
            0x0f, 0x05, // 36: syscall
            0x90, // 38: nop
        ];
        let base = 0x40_0000u64;
        let mut fe = X86Frontend::from_code(&code, base);
        let mut out: Vec<MicroOp> = Vec::new();
        for _ in 0..4 {
            assert!(fe.step(&mut out).unwrap());
        }
        let snap = |fe: &mut X86Frontend| {
            let mut m = [0u8; 32];
            let sp = fe.gpr[4] - 16;
            fe.mem.read_bytes(sp, &mut m);
            (fe.regs().iter().map(|r| r.value).collect::<Vec<_>>(), fe.rip, fe.rflags, fe.xmm, fe.instret(), m)
        };
        let before = snap(&mut fe);
        assert!(fe.spec_enter(base + 21));
        out.clear();
        let mut n = 0;
        while fe.spec_step(&mut out) {
            n += 1;
        }
        assert_eq!(n, 3, "the syscall stops the wrong path");
        assert_eq!((fe.pc(), fe.instret(), fe.exit_code()), (before.1, before.4, None));
        assert_ne!(snap(&mut fe), before);
        fe.spec_exit();
        assert_eq!(snap(&mut fe), before);
        assert!(!fe.mem.in_spec());
        // The correct path continues as if nothing happened.
        assert!(fe.step(&mut out).unwrap());
        assert_eq!(fe.xmm[0], 0);
        assert_eq!(fe.gpr[0], 6);
    }
}

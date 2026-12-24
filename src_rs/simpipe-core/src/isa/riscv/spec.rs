//! Wrong-path execution support (see the `spec_*` methods of
//! [`crate::isa::Frontend`]).
//!
//! At `spec_enter` the whole frontend except its memory, its Linux
//! environment and its decode cache is cloned, so every architectural field
//! (present or added later) is saved; the memory switches to speculative
//! mode, where stores go to an overlay. `spec_exit` swaps the saved copy back in and drops the memory
//! writes. System instructions (ecall, ebreak, CSR accesses, fences) stop
//! the wrong path before they execute, so the environment is never touched.

use super::{Op, RiscvFrontend};
use crate::isa::Frontend;
use crate::syscall::LinuxEnv;
use crate::types::{Addr, MicroOp};

impl RiscvFrontend {
    pub(super) fn wp_enter(&mut self, pc: Addr) -> bool {
        if self.spec_saved.is_some() || self.exit.is_some() {
            return false;
        }
        // Clone everything but the large members, which stay with `self`.
        let mem = std::mem::take(&mut self.mem);
        let env = std::mem::replace(&mut self.env, Box::new(LinuxEnv::new(0)));
        let dcache = std::mem::take(&mut self.dcache);
        let saved = Box::new(self.clone());
        self.mem = mem;
        self.env = env;
        self.dcache = dcache;
        self.spec_saved = Some(saved);
        self.mem.spec_begin();
        self.pc = pc;
        true
    }

    pub(super) fn wp_step(&mut self, out: &mut Vec<MicroOp>) -> bool {
        if self.spec_saved.is_none() || self.exit.is_some() {
            return false;
        }
        let e = self.fetch_entry(self.pc);
        if e.serialize || e.inst.op == Op::Illegal {
            self.fetch_fault = None;
            self.mem.take_fault();
            return false;
        }
        let n = out.len();
        match self.step(out) {
            Ok(true) => true,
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
            self.pc = pc;
        }
    }

    pub(super) fn wp_exit(&mut self) {
        let Some(mut saved) = self.spec_saved.take() else { return };
        // Drop the wrong path's stores, and any instruction decoded from them.
        let (lo, hi) = (self.code_lo, self.code_hi);
        let mut written = Vec::new();
        self.mem.spec_end(|a, n| {
            if a < hi && a.wrapping_add(n) > lo {
                written.push((a, n));
            }
        });
        for (a, n) in written {
            let mut off = 0;
            while off < n {
                let k = (n - off).min(8);
                self.invalidate_code(a + off, k as u8);
                off += k;
            }
        }
        std::mem::swap(&mut saved.mem, &mut self.mem);
        std::mem::swap(&mut saved.env, &mut self.env);
        std::mem::swap(&mut saved.dcache, &mut self.dcache);
        *self = *saved;
        // The decode cache may hold instructions decoded on the wrong path:
        // keep the code range covering them, so later stores still find them.
        self.code_lo = self.code_lo.min(lo);
        self.code_hi = self.code_hi.max(hi);
    }
}

#[cfg(test)]
mod tests {
    use crate::isa::riscv::{asm, RiscvFrontend};
    use crate::isa::{run_functional, Frontend};
    use crate::mem::GuestMemory;
    use crate::types::MicroOp;

    const PROG: &str = "
        .text
    _start:
        addi sp, sp, -64
        li   t0, 7
        sd   t0, 0(sp)
        li   a1, 0
        li   t6, 40
    loop:
        ld   t1, 0(sp)
        addi t1, t1, 3
    store:
        sd   t1, 0(sp)
        addi a1, a1, 1
        addi t6, t6, -1
        bnez t6, loop
        ld   a0, 0(sp)
        andi a0, a0, 255
        li   a7, 93
        ecall
    wrong:
        sd   zero, 0(sp)
        sd   sp, 8(sp)
        li   t6, 1
        fcvt.d.l fa0, t6
        csrw fcsr, t6
        li   a7, 64
        ecall
        sd   sp, 16(sp)
    ";

    fn frontend() -> RiscvFrontend {
        let p = asm::assemble(PROG).unwrap();
        let mut mem = GuestMemory::new();
        let img = p.load(&mut mem);
        RiscvFrontend::new(mem, &img, &[], &[]).unwrap()
    }

    /// The stack as the frontend reads it (wrong-path stores included).
    fn stack(fe: &mut RiscvFrontend) -> Vec<u8> {
        let mut b = vec![0u8; 64];
        let sp = fe.x[2];
        fe.mem.read_bytes(sp, &mut b);
        b
    }

    #[test]
    fn wrong_path_state_is_restored_exactly() {
        let reference = {
            let mut fe = frontend();
            run_functional(&mut fe, 10_000).unwrap();
            (fe.exit_code(), fe.instret())
        };
        let mut fe = frontend();
        let p = asm::assemble(PROG).unwrap();
        let (wrong, store) = (p.symbols["wrong"], p.symbols["store"]);
        let mut out: Vec<MicroOp> = Vec::new();
        for _ in 0..12 {
            assert!(fe.step(&mut out).unwrap());
        }
        let (regs, pc, instret, mem) = (fe.regs(), fe.pc, fe.instret(), stack(&mut fe));
        assert!(fe.spec_enter(wrong));
        out.clear();
        let mut n = 0;
        while fe.spec_step(&mut out) {
            n += 1;
        }
        // Four instructions run (stores, li, fcvt); the CSR write stops it.
        assert_eq!(n, 4, "{out:?}");
        assert_ne!(stack(&mut fe), mem, "the wrong path wrote memory");
        // Inspection reports the architectural state meanwhile.
        assert_eq!((Frontend::pc(&fe), fe.instret(), fe.regs().len()), (pc, instret, regs.len()));
        assert_eq!(
            fe.regs().iter().map(|r| r.value).collect::<Vec<_>>(),
            regs.iter().map(|r| r.value).collect::<Vec<_>>()
        );
        // A redirect continues elsewhere; a write to an unallocated page stops.
        fe.spec_redirect(pc);
        assert!(fe.spec_step(&mut out));
        fe.x[2] = 0x7000_0000_0000;
        fe.spec_redirect(store);
        assert!(!fe.spec_step(&mut out));
        fe.spec_exit();
        assert_eq!(
            fe.regs().iter().map(|r| r.value).collect::<Vec<_>>(),
            regs.iter().map(|r| r.value).collect::<Vec<_>>()
        );
        assert_eq!((fe.pc, fe.instret(), stack(&mut fe)), (pc, instret, mem));
        assert!(!fe.mem.in_spec() && !fe.mem.has_fault());
        run_functional(&mut fe, 10_000).unwrap();
        assert_eq!((fe.exit_code(), fe.instret()), reference);
        assert!(fe.output().is_empty(), "the wrong-path write syscall never ran");
    }

    #[test]
    fn wrong_path_restores_vector_state_and_undoes_vector_stores() {
        let src = "
            .text
        _start:
            addi sp, sp, -128
            li   t0, 3
            sd   t0, 0(sp)
            sd   t0, 8(sp)
            vsetivli zero, 4, e32, m1, ta, ma
            vle32.v v1, (sp)
        wrong:
            vadd.vv v2, v1, v1
            vse32.v v2, (sp)
            addi a0, sp, 64
            cbo.zero (a0)
            prefetch.r 0(sp)
            vsetivli zero, 2, e64, m2, ta, ma
            vle64.v v4, (sp)
            ecall
        ";
        let p = asm::assemble(src).unwrap();
        let mut mem = GuestMemory::new();
        let img = p.load(&mut mem);
        let mut fe = RiscvFrontend::new(mem, &img, &[], &[]).unwrap();
        let mut out: Vec<MicroOp> = Vec::new();
        for _ in 0..6 {
            assert!(fe.step(&mut out).unwrap());
        }
        let mut before = vec![0u8; 128];
        fe.mem.peek_bytes(fe.x[2], &mut before);
        let v = fe.v.clone();
        assert!(fe.spec_enter(p.symbols["wrong"]));
        out.clear();
        let mut n = 0;
        while fe.spec_step(&mut out) {
            n += 1;
        }
        assert!(n >= 5, "vector instructions run on the wrong path ({n})");
        let mut during = vec![0u8; 128];
        let sp = fe.x[2];
        fe.mem.read_bytes(sp, &mut during);
        assert_ne!(during, before, "the vector store and cbo.zero wrote memory");
        fe.spec_exit();
        let mut after = vec![0u8; 128];
        fe.mem.peek_bytes(fe.x[2], &mut after);
        assert_eq!(after, before);
        assert_eq!((fe.v.regs.clone(), fe.v.vl, fe.v.vtype), (v.regs, v.vl, v.vtype));
    }
}

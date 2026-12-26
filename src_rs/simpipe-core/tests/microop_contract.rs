//! The frontend → timing-model contract.
//!
//! Every timing model trusts the [`MicroOp`] stream a functional frontend
//! emits. These tests run both ISA frontends (and the gem5 trace replay) over
//! the bundled programs and check, on every emitted micro-op, the invariants
//! the timing models rely on. Each rule reports its first violation with the
//! offending instruction.

use std::collections::BTreeMap;

use simpipe_core::isa::Frontend;
use simpipe_core::sim::Program;
use simpipe_core::trace::Gem5CsvTrace;
use simpipe_core::types::*;

const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../");

/// Micro-ops checked per program (the bundled benchmarks run for billions).
const BUDGET: u64 = 400_000;

/// Register ranges of the flat index space, per ISA.
fn reg_ok(isa: Isa, fe: &dyn Frontend, r: ArchReg) -> bool {
    let r = r as usize;
    let int = fe.arch_int_regs() as usize;
    let fp = fe.arch_fp_regs() as usize;
    match isa {
        // x1..x31 (x0 is never a dependency), f0..f31 at 32 and v0..v31 at 64.
        Isa::Riscv | Isa::Trace => {
            (1..=int).contains(&r) || (32..32 + fp).contains(&r) || (64..64 + fe.arch_vec_regs() as usize).contains(&r)
        }
        // 16 GPRs + RFLAGS, 16 XMM at 32, the 8 x87 registers at 48 and
        // the x87 status/control word at 56, two internal temporaries at 64.
        Isa::X86 => r < int || (32..32 + fp).contains(&r) || (48..57).contains(&r) || (64..66).contains(&r),
        Isa::Simt => false,
    }
}

#[derive(Default)]
struct Report {
    first: BTreeMap<&'static str, String>,
    count: BTreeMap<&'static str, u64>,
}

impl Report {
    fn fail(&mut self, rule: &'static str, msg: impl FnOnce() -> String) {
        *self.count.entry(rule).or_default() += 1;
        self.first.entry(rule).or_insert_with(msg);
    }
}

/// Check the contract over the stream of `fe`. Returns (instructions, uops).
fn audit(name: &str, fe: &mut dyn Frontend, budget: u64, rep: &mut Report) -> (u64, u64) {
    let isa = fe.isa();
    let mut out: Vec<MicroOp> = Vec::new();
    let mut prev: Option<MicroOp> = None;
    let (mut insts, mut uops) = (0u64, 0u64);
    while uops < budget {
        out.clear();
        let pc_before = fe.pc();
        match fe.step(&mut out) {
            Ok(true) => {}
            Ok(false) => break,
            Err(e) => {
                rep.fail("frontend error", || format!("{name}: {e}"));
                break;
            }
        }
        let (dis, len) = fe.disasm(out.first().map(|u| u.pc).unwrap_or(pc_before));
        let at = |u: &MicroOp| format!("{name}: pc {:#x} `{dis}` uop {} {:?}", u.pc, u.uop_idx, u);
        if out.is_empty() {
            rep.fail("step appends at least one uop", || format!("{name}: pc {pc_before:#x}"));
            continue;
        }
        let first = out[0];
        // The step executes the instruction at the frontend's PC.
        if first.pc != pc_before && isa != Isa::Trace {
            rep.fail("uop pc == frontend pc", || at(&first));
        }
        // PCs advance by the instruction length or to the branch target.
        if let Some(p) = prev {
            if p.next_pc() != first.pc {
                rep.fail("pc advances by length / to target", || {
                    format!(
                        "{name}: after pc {:#x} (len {}, branch {:?}) came pc {:#x}",
                        p.pc, p.inst_bytes, p.branch, first.pc
                    )
                });
            }
            if first.seq != p.seq + 1 {
                rep.fail("seq increases by one per instruction", || at(&first));
            }
        }
        if len != first.inst_bytes && !dis.is_empty() {
            rep.fail("disasm length == inst_bytes", || format!("{} (disasm len {len})", at(&first)));
        }
        for (k, u) in out.iter().enumerate() {
            uops += 1;
            if u.pc != first.pc || u.seq != first.seq || u.inst_bytes != first.inst_bytes {
                rep.fail("uops of an instruction share pc/seq/len", || at(u));
            }
            if u.uop_idx as usize != k {
                rep.fail("uop_idx counts from 0", || at(u));
            }
            if u.last_uop != (k + 1 == out.len()) {
                rep.fail("last_uop set exactly once, on the last uop", || at(u));
            }
            if !(1..=15).contains(&u.inst_bytes) {
                rep.fail("inst_bytes in 1..=15", || at(u));
            }
            if isa != Isa::X86 && !matches!(u.inst_bytes, 2 | 4) {
                rep.fail("RISC-V inst_bytes is 2 or 4", || at(u));
            }
            for r in u.src_iter().chain(u.dst_iter()) {
                if !reg_ok(isa, fe, r) {
                    rep.fail("registers inside the arch ranges", || format!("{} (reg {r})", at(u)));
                }
            }
            let s = u.src_iter().collect::<Vec<_>>();
            if (1..s.len()).any(|i| s[..i].contains(&s[i])) {
                rep.fail("sources are deduplicated", || at(u));
            }
            // Memory footprint.
            match (u.class.is_mem(), u.mem) {
                (true, None) if isa != Isa::Trace => rep.fail("memory class has mem info", || at(u)),
                (false, Some(_)) => rep.fail("only memory classes have mem info", || at(u)),
                _ => {}
            }
            if let Some(m) = u.mem {
                // RISC-V vector accesses and cache-block zeroing cover a
                // piece of a cache line (at most 128 bytes apart).
                let piece = isa == Isa::Riscv && (dis.starts_with('v') || dis.starts_with("cbo."));
                let size_ok = matches!(m.size, 1 | 2 | 4 | 8 | 16) || (piece && (1..=135).contains(&m.size));
                if !size_ok {
                    rep.fail("mem size is 1/2/4/8/16", || at(u));
                }
                if m.addr < 0x1000 || m.addr >= 1 << 48 {
                    rep.fail("mem address is plausible", || at(u));
                }
                if u.class == OpClass::Atomic && m.addr % m.size as u64 != 0 {
                    rep.fail("atomics are naturally aligned", || at(u));
                }
            }
            if u.class == OpClass::Store && !u.dst_iter().all(|_| false) {
                rep.fail("stores write no register", || at(u));
            }
            // (A RISC-V load into x0 still accesses memory.)
            if u.class == OpClass::Load && u.dst_iter().next().is_none() && !dis.contains(" zero,") {
                rep.fail("loads write a register", || at(u));
            }
            // Control flow.
            match (u.class.is_ctrl(), u.branch) {
                (true, None) => rep.fail("control class has branch info", || at(u)),
                (false, Some(_)) => rep.fail("only control classes have branch info", || at(u)),
                _ => {}
            }
            if let Some(b) = u.branch {
                if !u.last_uop {
                    rep.fail("branch info only on the last uop", || at(u));
                }
                if u.class == OpClass::Jump && !b.taken {
                    rep.fail("jumps are taken", || at(u));
                }
                if (b.kind == BranchKind::Cond) != (u.class == OpClass::Branch) {
                    rep.fail("Cond kind iff Branch class", || at(u));
                }
                if b.taken && b.target == u.pc.wrapping_add(u.inst_bytes as u64) && u.class == OpClass::Branch {
                    rep.fail("taken cond branch target != fallthrough", || at(u));
                }
            }
            // Serialization.
            if matches!(u.class, OpClass::Fence | OpClass::System) && !u.serialize {
                rep.fail("fences, CSRs and syscalls serialize", || at(u));
            }
            // Custom-unit instructions serialize when their unit does
            // (`custom.units[i].serialize`) and for `cx.fence`.
            if u.serialize && !matches!(u.class, OpClass::Fence | OpClass::System) && !u.class.is_custom() {
                rep.fail("only fences/system (and custom units) serialize", || at(u));
            }
            if is_syscall(&dis) && u.class != OpClass::System {
                rep.fail("syscall class is system", || at(u));
            }
            if is_csr(&dis) && !u.serialize {
                rep.fail("CSR accesses serialize", || at(u));
            }
            if u.class == OpClass::Nop && (u.dst_iter().next().is_some() || u.mem.is_some()) {
                rep.fail("nops have no effect", || at(u));
            }
        }
        // The control transfer's outcome must match where execution went.
        let last = *out.last().unwrap();
        let next = fe.pc();
        if fe.exit_code().is_none() && isa != Isa::Trace {
            if let Some(b) = last.branch {
                if b.taken && b.target != next {
                    rep.fail("taken branch target == next pc", || format!("{} next {next:#x}", at(&last)));
                }
                if !b.taken && next != last.pc + last.inst_bytes as u64 {
                    rep.fail("not-taken branch falls through", || format!("{} next {next:#x}", at(&last)));
                }
            } else if next != last.pc + last.inst_bytes as u64 && !is_syscall(&dis) {
                rep.fail("non-branch falls through", || format!("{} next {next:#x}", at(&last)));
            }
        }
        // A plain 64-bit load into a GPR leaves the loaded value in it: the
        // recorded address is the one the instruction really read (even when
        // the destination is also an address register).
        if out.len() == 1 && first.class == OpClass::Load && isa != Isa::Trace {
            let d: Vec<ArchReg> = first.dst_iter().collect();
            let gpr = |r: ArchReg| if isa == Isa::X86 { r < 16 } else { (1..32).contains(&r) };
            if let (Some(m), [r]) = (first.mem, d.as_slice()) {
                if m.size == 8 && gpr(*r) {
                    let idx = *r as usize + usize::from(isa == Isa::Riscv);
                    let got = fe.regs()[idx].value;
                    let want = fe.memory().read_u64(m.addr);
                    if got != want {
                        rep.fail("load address is the address read", || {
                            format!("{} loaded {got:#x} but memory at the recorded address holds {want:#x}", at(&first))
                        });
                    }
                }
            }
        }
        insts += 1;
        prev = Some(last);
    }
    (insts, uops)
}

fn is_syscall(dis: &str) -> bool {
    let m = dis.split_whitespace().next().unwrap_or("");
    matches!(m, "ecall" | "syscall" | "ebreak")
}

fn is_csr(dis: &str) -> bool {
    let m = dis.split_whitespace().next().unwrap_or("");
    m.starts_with("csr")
        || matches!(
            m,
            "rdcycle"
                | "rdtime"
                | "rdinstret"
                | "frflags"
                | "fsflags"
                | "frrm"
                | "fsrm"
                | "frcsr"
                | "fscsr"
                | "rdtsc"
                | "rdtscp"
        )
}

fn programs(isa: &str) -> Vec<(String, Program)> {
    let mut v: Vec<_> = std::fs::read_dir(format!("{ROOT}examples/bin/{isa}"))
        .unwrap()
        .map(|e| e.unwrap().path())
        // Every bundled program, threaded ones included: their main thread
        // runs on its own here, up to the budget (or its first clone).
        .filter(|p| p.is_file())
        .collect();
    v.sort();
    v.into_iter()
        .map(|p| {
            let s = p.to_str().unwrap().to_string();
            (p.file_name().unwrap().to_str().unwrap().to_string(), Program::from_file(&s).unwrap())
        })
        .collect()
}

fn asm_programs() -> Vec<(String, Program)> {
    let mut v: Vec<_> = std::fs::read_dir(format!("{ROOT}examples/riscv"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "s"))
        .collect();
    v.sort();
    v.into_iter()
        .map(|p| {
            let s = p.to_str().unwrap().to_string();
            (p.file_name().unwrap().to_str().unwrap().to_string(), Program::from_file(&s).unwrap())
        })
        .collect()
}

/// Run the audit over `progs`; violations of rules in `skip` are reported
/// separately and do not fail the check.
fn check(label: &str, progs: Vec<(String, Program)>, budget: u64, skip: &[&str]) {
    let mut rep = Report::default();
    let (mut ni, mut nu) = (0, 0);
    for (name, prog) in progs {
        let (mut fe, _) = prog.frontend(&["bench".to_string()], &[], false).unwrap();
        let (i, u) = audit(&name, fe.as_mut(), budget, &mut rep);
        ni += i;
        nu += u;
    }
    eprintln!("{label}: {ni} instructions, {nu} micro-ops checked");
    let mut failed = 0;
    for (rule, msg) in &rep.first {
        if skip.contains(rule) {
            eprintln!("  (not checked here) [{rule}] x{}: {msg}", rep.count[rule]);
        } else {
            eprintln!("  VIOLATION [{rule}] x{}: {msg}", rep.count[rule]);
            failed += 1;
        }
    }
    assert!(failed == 0, "{label}: {failed} contract rule(s) violated (see stderr)");
}

/// Rules checked by [`x86_load_addresses_are_the_addresses_read`].
const X86_ADDR_RULES: [&str; 2] = ["load address is the address read", "mem address is plausible"];

#[test]
fn riscv_elf_programs_honour_the_microop_contract() {
    check("riscv", programs("riscv"), BUDGET, &[]);
}

#[test]
fn riscv_assembly_examples_honour_the_microop_contract() {
    check("riscv-asm", asm_programs(), u64::MAX, &[]);
}

/// Vector and newer scalar extensions (V, Zvfh, Zfh, Zbs, Zbc, Zicbo*).
#[test]
fn riscv_vector_programs_honour_the_microop_contract() {
    let progs = ["rvv_kernels.riscv64", "rvv_half.riscv64", "bitmanip.riscv64"]
        .iter()
        .map(|n| (n.to_string(), Program::from_file(&format!("{ROOT}src_rs/simpipe-core/tests/data/{n}")).unwrap()))
        .collect();
    check("riscv-vector", progs, u64::MAX, &[]);
}

#[test]
fn x86_elf_programs_honour_the_microop_contract() {
    check("x86", programs("x86"), BUDGET, &X86_ADDR_RULES);
}

/// x87, SSE under MXCSR control, and libc's Linux calls (the test programs).
#[test]
fn x86_x87_and_libc_programs_honour_the_microop_contract() {
    let progs = ["x87_libc.x86_64", "linux_env.x86_64", "vfs.x86_64"]
        .iter()
        .map(|n| (n.to_string(), Program::from_file(&format!("{ROOT}src_rs/simpipe-core/tests/data/{n}")).unwrap()))
        .collect();
    check("x86-x87", progs, u64::MAX, &[]);
}

/// `mov rdi, [rdi+0x20]` and other instructions whose destination is also an
/// address register record the address computed after the write-back (the
/// loaded value), so the timing model accesses the wrong address.
#[test]
fn x86_load_addresses_are_the_addresses_read() {
    check("x86-addr", programs("x86"), BUDGET, &[]);
}

#[test]
fn gem5_trace_replay_honours_the_microop_contract() {
    for file in ["histtab_tid_0_ctr_0.csv", "dummy.csv"] {
        let path = format!("{ROOT}examples/legacy/traces/{file}");
        let mut t = Gem5CsvTrace::from_path(&path, "").unwrap();
        let mut rep = Report::default();
        let (i, _) = audit(file, &mut t, u64::MAX, &mut rep);
        let rows = std::fs::read_to_string(&path).unwrap().lines().filter(|l| !l.trim().is_empty()).count() - 1;
        assert_eq!(i as usize, rows, "{file}: one instruction per row");
        for (rule, msg) in &rep.first {
            eprintln!("  VIOLATION [{rule}] x{}: {msg}", rep.count[rule]);
        }
        assert!(rep.first.is_empty(), "{file}");
    }
}

/// `step_untimed` (the micro-op-free step of untimed runs) executes exactly
/// what `step` does: two copies of each program, one stepped each way, stay
/// in lockstep (PC, retired count, exit, errors) and end with the same
/// registers and output.
#[test]
fn untimed_steps_execute_exactly_as_timed_steps() {
    let data = |names: &[&str]| -> Vec<(String, Program)> {
        names
            .iter()
            .map(|n| (n.to_string(), Program::from_file(&format!("{ROOT}src_rs/simpipe-core/tests/data/{n}")).unwrap()))
            .collect()
    };
    let mut progs = programs("riscv");
    progs.extend(programs("x86"));
    progs.extend(asm_programs());
    progs.extend(data(&[
        "rvv_kernels.riscv64",
        "rvv_half.riscv64",
        "bitmanip.riscv64",
        "x87_libc.x86_64",
        "vfs.x86_64",
    ]));
    let mut checked = 0u64;
    for (name, prog) in progs {
        let args = ["bench".to_string()];
        let (mut a, _) = prog.frontend(&args, &[], false).unwrap();
        let (mut b, _) = prog.frontend(&args, &[], false).unwrap();
        let (mut out, mut scratch) = (Vec::new(), Vec::new());
        for _ in 0..BUDGET {
            out.clear();
            let ra = a.step(&mut out).map_err(|e| e.to_string());
            let rb = b.step_untimed(&mut scratch).map_err(|e| e.to_string());
            assert_eq!(ra, rb, "{name}: step results differ at pc {:#x}", a.pc());
            assert_eq!((a.pc(), a.instret(), a.exit_code()), (b.pc(), b.instret(), b.exit_code()), "{name}");
            checked += 1;
            if ra != Ok(true) {
                break;
            }
        }
        let regs = |fe: &dyn Frontend| fe.regs().into_iter().map(|r| (r.name, r.value)).collect::<Vec<_>>();
        assert_eq!(regs(a.as_ref()), regs(b.as_ref()), "{name}: registers");
        assert_eq!(a.output(), b.output(), "{name}: output");
    }
    eprintln!("{checked} instructions compared");
}

//! Guest memory protection (`sim.strict_memory`, `sim.max_guest_mem_mb`),
//! regions of interest that end before the program does, and how run errors
//! name the failing instruction.

use simpipe_core::config::{preset, SimConfig};
use simpipe_core::sim::{Program, Simulation};
use simpipe_core::stats::SimStats;
use simpipe_core::SimError;

fn cfg(set: &[(&str, &str)]) -> SimConfig {
    let mut c = preset("ooo-small").unwrap();
    for (k, v) in set {
        c.set(k, v).unwrap();
    }
    c
}

fn run(prog: &Program, set: &[(&str, &str)]) -> Result<(SimStats, String), SimError> {
    let mut sim = Simulation::new(cfg(set), prog, &[])?;
    let st = sim.run()?;
    Ok((st, sim.output()))
}

/// Loads a doubleword through a null pointer and exits with it.
const NULL_LOAD: &str = ".text\n_start:\n  li t0, 0\n  ld a0, 8(t0)\n  li a7, 93\n  ecall\n";

#[test]
fn null_loads_read_zero_unless_strict() {
    let prog = Program::RiscvAsm(NULL_LOAD.into());
    let (st, _) = run(&prog, &[]).unwrap();
    assert_eq!(st.exit_code, Some(0));
    let e = run(&prog, &[("sim.strict_memory", "true")]).unwrap_err().to_string();
    assert!(e.contains("unmapped address 0x8 at pc 0x10004"), "{e}");
    assert_eq!(e.matches("pc 0x").count(), 1, "the pc is named once: {e}");
}

#[test]
fn x86_null_store_faults_when_strict() {
    // mov qword [0x10], rax ; ret
    let prog = Program::X86Code(vec![0x48, 0x89, 0x04, 0x25, 0x10, 0, 0, 0, 0xc3]);
    assert!(run(&prog, &[]).is_ok());
    let e = run(&prog, &[("sim.strict_memory", "true")]).unwrap_err().to_string();
    assert!(e.contains("unmapped address 0x10 at pc 0x400000"), "{e}");
}

/// Maps two pages, writes them, unmaps them and reads them again; between
/// the steps it grows the heap with brk and writes the new heap page.
const MAP_UNMAP: &str = "
.text
_start:
  li a0, 0
  li a1, 8192
  li a2, 3
  li a3, 0x22
  li a4, -1
  li a5, 0
  li a7, 222
  ecall
  mv s0, a0
  li t0, 4096
  add s2, s0, t0
  sd s0, 0(s2)
  li a0, 0
  li a7, 214
  ecall
  li t0, 4096
  add a0, a0, t0
  mv s1, a0
  li a7, 214
  ecall
  sd s1, -8(s1)
  mv a0, s0
  li a1, 8192
  li a7, 215
  ecall
  ld a0, 0(s2)
  li a7, 93
  ecall
";

#[test]
fn strict_memory_follows_mmap_munmap_and_brk() {
    let prog = Program::RiscvAsm(MAP_UNMAP.into());
    // Without strict memory the unmapped page reads zero.
    assert_eq!(run(&prog, &[]).unwrap().0.exit_code, Some(0));
    let e = run(&prog, &[("sim.strict_memory", "true")]).unwrap_err().to_string();
    assert!(e.contains("unmapped address 0x200000001000"), "only the load after munmap faults: {e}");
}

/// Stores just inside the 8 MiB stack limit (`getrlimit(RLIMIT_STACK)`),
/// then 9 MiB below the stack pointer, past it.
const DEEP_STACK: &str = "
.text
_start:
  li t0, 0x7ff000
  sub t1, sp, t0
  sd zero, 0(t1)
  li t0, 0x900000
  sub t1, sp, t0
  sd zero, 0(t1)
  li a0, 0
  li a7, 93
  ecall
";

#[test]
fn strict_memory_holds_the_stack_to_its_reported_limit() {
    let prog = Program::RiscvAsm(DEEP_STACK.into());
    // Without strict memory the stack grows past the limit.
    assert_eq!(run(&prog, &[]).unwrap().0.exit_code, Some(0));
    let e = run(&prog, &[("sim.strict_memory", "true")]).unwrap_err().to_string();
    assert!(e.contains("stack overflow") && e.contains("8 MiB stack limit (RLIMIT_STACK)"), "{e}");
    assert!(
        e.contains("at pc 0x10014") && e.contains("after 5 instructions"),
        "only the store past the limit faults: {e}"
    );
}

/// Grows the heap by 1 MiB at a time with brk and writes every new page,
/// forever.
const RUNAWAY: &str = "
.text
_start:
  li a0, 0
  li a7, 214
  ecall
  mv s0, a0
grow:
  li t0, 0x100000
  add s1, s0, t0
  mv a0, s1
  li a7, 214
  ecall
  li t2, 4096
touch:
  sd s0, 0(s0)
  add s0, s0, t2
  blt s0, s1, touch
  j grow
";

#[test]
fn runaway_allocation_stops_at_the_memory_limit() {
    let prog = Program::RiscvAsm(RUNAWAY.into());
    for strict in ["false", "true"] {
        let e = run(&prog, &[("sim.max_guest_mem_mb", "16"), ("sim.strict_memory", strict)]).unwrap_err().to_string();
        assert!(e.contains("guest memory limit of 16 MiB exceeded at pc 0x"), "{e}");
        assert_eq!(e.matches("pc 0x").count(), 1, "{e}");
        assert!(e.contains("sim.max_guest_mem_mb"), "{e}");
    }
    // Functional execution (`simpipe exec`) is limited too.
    let (mut fe, _) = prog.frontend(&[], &[], false).unwrap();
    fe.set_memory_protection(false, 4);
    let e = simpipe_core::isa::run_functional(fe.as_mut(), u64::MAX).unwrap_err().to_string();
    assert!(e.contains("limit of 4 MiB"), "{e}");
}

/// Prints `before`, times a 100-iteration loop as the region of interest,
/// prints `after` and returns 3.
pub const ROI_THEN_EXIT_3: &str = "
.data
pre: .ascii \"before\\n\"
post: .ascii \"after\\n\"
.text
_start:
  li a0, 1
  la a1, pre
  li a2, 7
  li a7, 64
  ecall
  li a0, 1
  li a7, 0x5150
  ecall
  li t0, 100
loop:
  addi t0, t0, -1
  bnez t0, loop
  li a0, 0
  li a7, 0x5150
  ecall
  li t1, 1000
tail:
  addi t1, t1, -1
  bnez t1, tail
  li a0, 1
  la a1, post
  li a2, 6
  li a7, 64
  ecall
  li a0, 3
  li a7, 93
  ecall
";

#[test]
fn roi_only_times_the_region_and_completes_the_program() {
    let prog = Program::RiscvAsm(ROI_THEN_EXIT_3.into());
    let (full, out) = run(&prog, &[]).unwrap();
    assert_eq!((full.exit_code, out.as_str()), (Some(3), "before\nafter\n"));
    let (roi, out) = run(&prog, &[("sim.roi_only", "true")]).unwrap();
    assert_eq!(out, "before\nafter\n", "output after the region is kept");
    assert_eq!(roi.exit_code, Some(3), "the exit code is the program's");
    assert_eq!(roi.stop_reason, "program exited");
    // Only the region is timed: the loop (200) and the two markers' setup.
    assert!(roi.insts < 210, "{} instructions timed", roi.insts);
    assert!(full.insts > 2000);
    assert!(roi.report().contains("exit code     : 3"));
    // Stepping (GUI, Python) finishes the program the same way.
    let mut sim = Simulation::new(cfg(&[("sim.roi_only", "true")]), &prog, &[]).unwrap();
    while sim.step(7).unwrap() {}
    assert_eq!((sim.stats().exit_code, sim.output().as_str()), (Some(3), "before\nafter\n"));
}

#[test]
fn errors_name_the_pc_once() {
    // fpatan, an x87 instruction simpipe does not implement.
    let prog = Program::X86Code(vec![0x90, 0xd9, 0xf3, 0xc3]);
    let e = run(&prog, &[]).unwrap_err().to_string();
    assert!(e.contains("x87") && e.contains("pc 0x400001"), "{e}");
    assert_eq!(e.matches("pc 0x").count(), 1, "{e}");
}

/// Writes `start\n`, 40 MiB of zero bytes and `end\n`.
const SPEW: &str = "
.text
_start:
  li a0, 1
  la a1, head
  li a2, 6
  li a7, 64
  ecall
  li s0, 40
again:
  li a0, 1
  la a1, buf
  li a2, 0x100000
  li a7, 64
  ecall
  addi s0, s0, -1
  bnez s0, again
  li a0, 1
  la a1, tail
  li a2, 4
  li a7, 64
  ecall
  li a0, 0
  li a7, 93
  ecall
.data
head: .ascii \"start\\n\"
tail: .ascii \"end\\n\"
.bss
buf: .space 0x100000
";

#[test]
fn long_output_keeps_its_start_and_end() {
    let prog = Program::RiscvAsm(SPEW.into());
    let (mut fe, _) = prog.frontend(&[], &[], false).unwrap();
    simpipe_core::isa::run_functional(fe.as_mut(), u64::MAX).unwrap();
    let out = fe.output();
    let total = 6 + (40 << 20) + 4;
    assert!(out.len() <= (24 << 20) + 100, "{} bytes kept", out.len());
    assert!(out.starts_with(b"start\n") && out.ends_with(b"end\n"));
    let text = String::from_utf8_lossy(&out[(8 << 20)..(8 << 20) + 80]).into_owned();
    let omitted: usize = text
        .split_once("[simpipe: ")
        .and_then(|(_, r)| r.split_once(" bytes of program output omitted]"))
        .map(|(n, _)| n.parse().unwrap())
        .unwrap_or_else(|| panic!("no note after the first 8 MiB: {text:?}"));
    let note = format!("\n[simpipe: {omitted} bytes of program output omitted]\n").len();
    assert_eq!(out.len() - note + omitted, total, "kept + omitted = written");
    assert!(out.len() - note - (8 << 20) >= 8 << 20, "at least the last 8 MiB");
    // The timing simulation keeps the same output.
    let mut sim = Simulation::new(cfg(&[]), &prog, &[]).unwrap();
    sim.run().unwrap();
    assert!(sim.with_output(|b| b == out));
}

/// Creates `/f`, makes it 4 GiB long and writes a byte 64 MiB in. Exits
/// with 0 when the write succeeded, the error number when it failed, and 1
/// when the truncation failed.
const BIG_FILE: &str = "
.text
_start:
  li a0, -100
  la a1, path
  li a2, 0x42
  li a3, 0x1a4
  li a7, 56
  ecall
  mv s0, a0
  li a1, 1
  slli a1, a1, 32
  li a7, 46
  ecall
  li t0, 1
  bnez a0, out
  mv a0, s0
  la a1, path
  li a2, 1
  li a3, 0x4000000
  li a7, 68
  ecall
  li t0, 0
  li t1, 1
  beq a0, t1, out
  neg t0, a0
out:
  mv a0, t0
  li a7, 93
  ecall
.data
path: .string \"/f\"
";

#[test]
fn guest_files_are_sparse_and_share_the_memory_limit() {
    let prog = Program::RiscvAsm(BIG_FILE.into());
    // With the default limit the write succeeds.
    let (st, _) = run(&prog, &[]).unwrap();
    assert_eq!(st.exit_code, Some(0));
    // With 16 MiB, the 4 GiB file is fine (sparse) but the write 64 MiB in
    // needs room for everything before it: ENOSPC.
    let (st, _) = run(&prog, &[("sim.max_guest_mem_mb", "16")]).unwrap();
    assert_eq!(st.exit_code, Some(28), "ENOSPC");
}

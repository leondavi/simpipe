#![allow(clippy::type_complexity)]

use super::*;

const BASE: u64 = 0x40_0000;

fn run(code: &[u8]) -> (X86Frontend, Vec<MicroOp>) {
    let mut fe = X86Frontend::from_code(code, BASE);
    let mut uops = Vec::new();
    for _ in 0..1_000_000 {
        if !fe.step(&mut uops).unwrap() {
            break;
        }
    }
    assert!(fe.exit_code().is_some(), "program did not exit");
    (fe, uops)
}

/// Uops of the dynamic instance(s) at `pc`.
fn uops_at(uops: &[MicroOp], pc: u64) -> Vec<MicroOp> {
    uops.iter().filter(|u| u.pc == pc).copied().collect()
}

#[test]
fn arith_and_flags() {
    let code = [
        0x48, 0xc7, 0xc0, 0x05, 0, 0, 0, // mov rax,5
        0x48, 0x83, 0xc0, 0x03, // add rax,3
        0x48, 0xc7, 0xc3, 0x0a, 0, 0, 0, // mov rbx,10
        0x48, 0x29, 0xd8, // sub rax,rbx
        0xc3,
    ];
    let (fe, _) = run(&code);
    assert_eq!(fe.gpr[0], (-2i64) as u64);
    assert_eq!(fe.rflags & (CF | SF | ZF | OF), CF | SF);
    assert_eq!(fe.exit_code(), Some(-2));
}

#[test]
fn loop_with_jcc() {
    let code = [
        0x31, 0xc0, // xor eax,eax
        0xb9, 0x0a, 0, 0, 0, // mov ecx,10
        0x01, 0xc8, // add eax,ecx
        0xff, 0xc9, // dec ecx
        0x75, 0xfa, // jnz -6
        0xc3,
    ];
    let (fe, uops) = run(&code);
    assert_eq!(fe.gpr[0], 55);
    let br = uops_at(&uops, BASE + 11);
    assert_eq!(br.len(), 10);
    assert_eq!(br.iter().filter(|u| u.branch.unwrap().taken).count(), 9);
    assert_eq!(br[0].branch.unwrap().target, BASE + 7);
    assert_eq!(br[0].srcs[0], REG_RFLAGS);
    // xor eax,eax is a zero idiom: no sources.
    let x = uops_at(&uops, BASE)[0];
    assert_eq!(x.src_iter().count(), 0);
}

#[test]
fn call_ret_push_pop() {
    let code = [
        0x6a, 0x07, // 0: push 7
        0x5b, // 2: pop rbx
        0xe8, 0x06, 0, 0, 0, // 3: call 14
        0x48, 0x01, 0xd8, // 8: add rax,rbx
        0xc3, // 11: ret
        0x90, 0x90, // 12
        0xb8, 0x64, 0, 0, 0,    // 14: mov eax,100
        0xc3, // 19: ret
    ];
    let (fe, uops) = run(&code);
    assert_eq!(fe.gpr[0], 107);
    let push = uops_at(&uops, BASE);
    assert_eq!(push.len(), 1);
    assert_eq!(push[0].class, OpClass::Store);
    // Stack engine: implicit RSP updates create no register dependencies.
    assert!(push[0].dst_iter().next().is_none());
    assert!(!push[0].src_iter().any(|r| r == 4));
    let pop = uops_at(&uops, BASE + 2);
    assert_eq!(pop.len(), 1);
    assert_eq!(pop[0].class, OpClass::Load);
    assert_eq!(pop[0].dst_iter().collect::<Vec<_>>(), vec![3]);
    assert!(pop[0].src_iter().next().is_none());
    let call = uops_at(&uops, BASE + 3);
    assert_eq!(call.iter().map(|u| u.class).collect::<Vec<_>>(), vec![OpClass::Store, OpClass::Jump]);
    assert_eq!(call[1].branch.unwrap().kind, BranchKind::Call);
    assert_eq!(call[1].branch.unwrap().target, BASE + 14);
    assert!(call[1].last_uop && !call[0].last_uop && call[1].uop_idx == 1);
    let ret = uops_at(&uops, BASE + 19);
    assert_eq!(ret.iter().map(|u| u.class).collect::<Vec<_>>(), vec![OpClass::Load, OpClass::Jump]);
    assert_eq!(ret[1].branch.unwrap().kind, BranchKind::Return);
    assert_eq!(ret[1].branch.unwrap().target, BASE + 8);
    assert_eq!(ret[1].srcs[0], REG_TMP0);
}

#[test]
fn memory_rmw_cracking() {
    let mut code = vec![
        0x48, 0x8d, 0x1d, 21, 0, 0, 0, // lea rbx,[rip+21]
        0x48, 0xc7, 0x03, 0x05, 0, 0, 0, // mov qword [rbx],5
        0x48, 0xc7, 0xc0, 0x03, 0, 0, 0, // mov rax,3
        0x48, 0x01, 0x03, // add [rbx],rax
        0x48, 0x8b, 0x03, // mov rax,[rbx]
        0xc3,
    ];
    code.extend_from_slice(&[0; 8]);
    let (fe, uops) = run(&code);
    assert_eq!(fe.gpr[0], 8);
    let data = BASE + 28;
    assert_eq!(fe.gpr[3], data);
    let rmw = uops_at(&uops, BASE + 21);
    assert_eq!(rmw.len(), 3);
    assert_eq!(rmw[0].class, OpClass::Load);
    assert_eq!(rmw[0].srcs[0], 3);
    assert_eq!(rmw[0].dsts[0], REG_TMP0);
    assert_eq!(rmw[0].mem.unwrap().addr, data);
    assert_eq!(rmw[1].class, OpClass::IntAlu);
    assert!(rmw[1].src_iter().any(|r| r == REG_TMP0) && rmw[1].src_iter().any(|r| r == 0));
    assert_eq!(&rmw[1].dsts, &[REG_TMP0, REG_RFLAGS]);
    assert_eq!(rmw[2].class, OpClass::Store);
    assert_eq!(rmw[2].mem.unwrap(), MemInfo { addr: data, size: 8 });
    assert!(rmw[2].src_iter().any(|r| r == REG_TMP0) && rmw[2].src_iter().any(|r| r == 3));
    let ld = uops_at(&uops, BASE + 24);
    assert_eq!(ld.len(), 1);
    assert_eq!(ld[0].class, OpClass::Load);
    assert_eq!(ld[0].dsts[0], 0);
}

#[test]
fn load_op_cracking() {
    let mut code = vec![
        0x48, 0x8d, 0x1d, 9, 0, 0, 0, // lea rbx,[rip+9]
        0x31, 0xc0, // xor eax,eax
        0x48, 0x03, 0x03, // add rax,[rbx]
        0x48, 0x03, 0x03, // add rax,[rbx]
        0xc3,
    ];
    code.extend_from_slice(&21u64.to_le_bytes());
    let (fe, uops) = run(&code);
    assert_eq!(fe.gpr[0], 42);
    let lo = uops_at(&uops, BASE + 9);
    assert_eq!(lo.iter().map(|u| u.class).collect::<Vec<_>>(), vec![OpClass::Load, OpClass::IntAlu]);
    assert_eq!(&lo[1].dsts, &[0, REG_RFLAGS]);
}

#[test]
fn imul_div_mul() {
    let code = [
        0x48, 0xc7, 0xc0, 0x07, 0, 0, 0, // mov rax,7
        0x48, 0x6b, 0xc0, 0x06, // imul rax,rax,6
        0x48, 0xc7, 0xc1, 0x05, 0, 0, 0, // mov rcx,5
        0x48, 0x99, // cqo
        0x48, 0xf7, 0xf9, // idiv rcx -> 8 r 2
        0x48, 0x6b, 0xc0, 0x0a, // imul rax,rax,10
        0x48, 0x01, 0xd0, // add rax,rdx -> 82
        0xc3,
    ];
    let (fe, uops) = run(&code);
    assert_eq!(fe.gpr[0], 82);
    assert_eq!(fe.gpr[2], 2);
    let div = uops_at(&uops, BASE + 20);
    assert_eq!(div[0].class, OpClass::IntDiv);

    let code2 = [
        0x48, 0xc7, 0xc0, 0xff, 0xff, 0xff, 0xff, // mov rax,-1
        0x48, 0xc7, 0xc1, 0x02, 0, 0, 0, // mov rcx,2
        0x48, 0xf7, 0xe1, // mul rcx
        0xc3,
    ];
    let (fe, uops) = run(&code2);
    assert_eq!(fe.gpr[0], (-2i64) as u64);
    assert_eq!(fe.gpr[2], 1);
    assert_eq!(fe.rflags & (CF | OF), CF | OF);
    assert_eq!(uops_at(&uops, BASE + 14).len(), 2);

    // Signed negative division: -7 / 2 = -3 r -1.
    let code3 = [
        0x48, 0xc7, 0xc0, 0xf9, 0xff, 0xff, 0xff, // mov rax,-7
        0x48, 0xc7, 0xc1, 0x02, 0, 0, 0, // mov rcx,2
        0x48, 0x99, // cqo
        0x48, 0xf7, 0xf9, // idiv rcx
        0xc3,
    ];
    let (fe, _) = run(&code3);
    assert_eq!(fe.gpr[0] as i64, -3);
    assert_eq!(fe.gpr[2] as i64, -1);
}

#[test]
fn cmov_setcc_movzx() {
    let code = [
        0x31, 0xc0, // xor eax,eax
        0xbb, 0x05, 0, 0, 0, // mov ebx,5
        0xb9, 0x09, 0, 0, 0, // mov ecx,9
        0x39, 0xcb, // cmp ebx,ecx
        0x0f, 0x4c, 0xc1, // cmovl eax,ecx
        0x0f, 0x9c, 0xc2, // setl dl
        0x0f, 0xb6, 0xd2, // movzx edx,dl
        0x01, 0xd0, // add eax,edx
        0xc3,
    ];
    let (fe, uops) = run(&code);
    assert_eq!(fe.gpr[0], 10);
    let cm = uops_at(&uops, BASE + 14)[0];
    assert!(cm.src_iter().any(|r| r == REG_RFLAGS));
    let cmp = uops_at(&uops, BASE + 12)[0];
    assert_eq!(cmp.dst_iter().collect::<Vec<_>>(), vec![REG_RFLAGS]);
}

#[test]
fn shifts_and_rotates() {
    let code = [
        0x48, 0xc7, 0xc0, 0x01, 0, 0, 0, // mov rax,1
        0x48, 0xc1, 0xe0, 0x3f, // shl rax,63
        0x48, 0xd1, 0xf8, // sar rax,1   -> 0xC000...
        0x48, 0x89, 0xc3, // mov rbx,rax
        0x48, 0xc1, 0xeb, 0x3e, // shr rbx,62 -> 3
        0x48, 0xd1, 0xc3, // rol rbx,1 -> 6
        0xb1, 0x02, // mov cl,2
        0x48, 0xd3, 0xe3, // shl rbx,cl -> 24
        0x48, 0x89, 0xd8, // mov rax,rbx
        0xc3,
    ];
    let (fe, _) = run(&code);
    assert_eq!(fe.gpr[0], 24);
}

#[test]
fn rep_stosb_and_movsb() {
    let mut code = vec![
        0x48, 0x8d, 0x3d, 14, 0, 0, 0, // lea rdi,[rip+14]
        0xb0, 0x41, // mov al,'A'
        0xb9, 0x10, 0, 0, 0, // mov ecx,16
        0xf3, 0xaa, // rep stosb
        0x0f, 0xb6, 0x47, 0xff, // movzx eax, byte [rdi-1]
        0xc3,
    ];
    code.extend_from_slice(&[0; 16]);
    let (mut fe, uops) = run(&code);
    assert_eq!(fe.gpr[0], 0x41);
    assert_eq!(fe.gpr[1], 0);
    let buf = BASE + 21;
    for k in 0..16 {
        assert_eq!(fe.mem.read_u8(buf + k), b'A');
    }
    let st: Vec<_> = uops.iter().filter(|u| u.pc == BASE + 14 && u.class == OpClass::Store).collect();
    assert_eq!(st.len(), 16);
    assert_eq!(st[3].mem.unwrap().addr, buf + 3);
}

#[test]
fn syscall_write_exit() {
    let mut code = vec![
        0xb8, 0x01, 0, 0, 0, // mov eax,1
        0xbf, 0x01, 0, 0, 0, // mov edi,1
        0x48, 0x8d, 0x35, 19, 0, 0, 0, // lea rsi,[rip+19]
        0xba, 0x03, 0, 0, 0, // mov edx,3
        0x0f, 0x05, // syscall
        0xb8, 0x3c, 0, 0, 0, // mov eax,60
        0xbf, 0x2a, 0, 0, 0, // mov edi,42
        0x0f, 0x05, // syscall
    ];
    code.extend_from_slice(b"hi\n");
    let (fe, uops) = run(&code);
    assert_eq!(fe.exit_code(), Some(42));
    assert_eq!(fe.output(), b"hi\n");
    let sc = uops_at(&uops, BASE + 22)[0];
    assert_eq!(sc.class, OpClass::System);
    assert!(sc.serialize);
}

#[test]
fn rt_sigpending_is_mapped() {
    // x86-64 numbers rt_sigpending 127 (the generic table 136).
    let buf = 0x7000_0000u64;
    let mut fe = x86(&[0x0f, 0x05], |fe| {
        fe.mem.write_u64(buf, 1 << 9); // SIGUSR1
        let block = [0, buf, 0, 8, 0, 0];
        fe.env.syscall(crate::syscall::nr::RT_SIGPROCMASK, block, &mut fe.mem, 0);
        fe.env.syscall(crate::syscall::nr::KILL, [crate::syscall::PID, 10, 0, 0, 0, 0], &mut fe.mem, 0);
        fe.mem.write_u64(buf, 0);
        (fe.gpr[0], fe.gpr[7], fe.gpr[6]) = (127, buf, 8);
    });
    assert_eq!(fe.gpr[0], 0);
    assert_eq!(fe.mem.read_u64(buf), 1 << 9);
}

#[test]
fn sse_scalar_double() {
    let code = [
        0xb8, 0x03, 0, 0, 0, // mov eax,3
        0xf2, 0x48, 0x0f, 0x2a, 0xc0, // cvtsi2sd xmm0,rax
        0xf2, 0x0f, 0x59, 0xc0, // mulsd xmm0,xmm0 -> 9
        0xf2, 0x0f, 0x51, 0xc8, // sqrtsd xmm1,xmm0 -> 3
        0xf2, 0x0f, 0x58, 0xc8, // addsd xmm1,xmm0 -> 12
        0x66, 0x0f, 0x2f, 0xc8, // comisd xmm1,xmm0
        0x0f, 0x97, 0xc3, // seta bl
        0xf2, 0x48, 0x0f, 0x2c, 0xc1, // cvttsd2si rax,xmm1
        0x48, 0x0f, 0xb6, 0xdb, // movzx rbx,bl
        0x48, 0x01, 0xd8, // add rax,rbx
        0xc3,
    ];
    let (fe, uops) = run(&code);
    assert_eq!(fe.gpr[0], 13);
    assert_eq!(uops_at(&uops, BASE + 10)[0].class, OpClass::FpMul);
    assert_eq!(uops_at(&uops, BASE + 14)[0].class, OpClass::FpSqrt);
    assert_eq!(f64::from_bits(fe.xmm[1] as u64), 12.0);
}

#[test]
fn sse_vector_moves_and_logic() {
    let mut code = vec![
        0x48, 0x8d, 0x05, 25, 0, 0, 0, // lea rax,[rip+25] -> data
        0x0f, 0x10, 0x00, // movups xmm0,[rax]
        0x66, 0x0f, 0xef, 0xc9, // pxor xmm1,xmm1
        0x66, 0x0f, 0xd4, 0xc8, // paddq xmm1,xmm0
        0x66, 0x0f, 0xd4, 0xc8, // paddq xmm1,xmm0
        0x0f, 0x11, 0x48, 0x10, // movups [rax+16],xmm1
        0x48, 0x8b, 0x40, 0x18, // mov rax,[rax+24]
        0xc3,
    ];
    // data at offset 32
    while code.len() < 32 {
        code.push(0x90);
    }
    // fix lea displacement: data - end_of_lea(7) = 25
    code.extend_from_slice(&5u64.to_le_bytes());
    code.extend_from_slice(&7u64.to_le_bytes());
    code.extend_from_slice(&[0; 16]);
    let (fe, uops) = run(&code);
    assert_eq!(fe.gpr[0], 14);
    let pxor = uops_at(&uops, BASE + 10)[0];
    assert_eq!(pxor.src_iter().count(), 0, "pxor x,x is a zero idiom");
    let st = uops_at(&uops, BASE + 22)[0];
    assert_eq!(st.class, OpClass::Store);
    assert_eq!(st.mem.unwrap().size, 16);
}

#[test]
fn byte_regs_and_xchg_cmpxchg() {
    let code = [
        0xb8, 0x34, 0x12, 0, 0, // mov eax,0x1234
        0x88, 0xe3, // mov bl,ah  -> 0x12
        0x0f, 0xb6, 0xdb, // movzx ebx,bl
        0x48, 0x87, 0xd8, // xchg rax,rbx -> rax=0x12, rbx=0x1234
        0xb9, 0x99, 0, 0, 0, // mov ecx,0x99
        0x48, 0x0f, 0xb1, 0xcb, // cmpxchg rbx,rcx: rax(0x12)!=rbx -> rax=rbx=0x1234
        0x48, 0x0f, 0xb1, 0xcb, // cmpxchg rbx,rcx: equal -> rbx=0x99, ZF
        0x48, 0x01, 0xd8, // add rax,rbx -> 0x1234+0x99
        0xc3,
    ];
    let (fe, _) = run(&code);
    assert_eq!(fe.gpr[0], 0x1234 + 0x99);
}

#[test]
fn disassembly() {
    let mut fe = X86Frontend::from_code(&[0x48, 0x01, 0x03, 0x48, 0x8b, 0x44, 0x8b, 0x08, 0xc3], BASE);
    assert_eq!(fe.disasm(BASE), ("add qword ptr [rbx], rax".to_string(), 3));
    assert_eq!(fe.disasm(BASE + 3).0, "mov rax, qword ptr [rbx+rcx*4+0x8]");
    assert_eq!(fe.disasm(BASE + 8).0, "ret");
}

/// `int3` raises SIGTRAP, which ends the process with status 128 + 5, as
/// `ebreak` does on RISC-V; the instructions before it execute, nothing
/// after it, with micro-ops (`step`) and without (`step_untimed`).
#[test]
fn int3_ends_the_program_with_sigtrap() {
    // mov eax, 7; int3; mov eax, 9; ret
    let code = [0xb8, 7, 0, 0, 0, 0xcc, 0xb8, 9, 0, 0, 0, 0xc3];
    let (mut fe, uops) = run(&code);
    assert_eq!(fe.exit_code(), Some(133));
    assert_eq!((fe.instret(), fe.gpr[0]), (2, 7));
    assert!(uops_at(&uops, BASE + 5).iter().all(|u| u.class == OpClass::System && u.serialize));
    assert_eq!(fe.disasm(BASE + 5).0, "int3");
    let mut fe = X86Frontend::from_code(&code, BASE);
    let mut scratch = Vec::new();
    while fe.step_untimed(&mut scratch).unwrap() {}
    assert_eq!((fe.exit_code(), fe.instret(), fe.gpr[0]), (Some(133), 2, 7));
}

#[test]
fn unsupported_reports_error() {
    // x87 fsin (d9 fe), a transcendental, is outside the supported subset.
    let mut fe = X86Frontend::from_code(&[0xd9, 0xfe, 0xc3], BASE);
    let mut v = Vec::new();
    let err = fe.step(&mut v).unwrap_err();
    assert!(matches!(err, SimError::Unsupported { .. }), "{err}");
    assert!(format!("{err}").contains("x87"), "{err}");
    assert!(v.is_empty());
}

fn run_elf(path: &str) -> Option<(X86Frontend, u64)> {
    let data = std::fs::read(path).ok()?;
    let mut mem = GuestMemory::new();
    let img = crate::loader::load_elf(&data, &mut mem).unwrap();
    let mut fe = X86Frontend::new(mem, &img, &["prog".to_string()], &[]).unwrap();
    let mut uops = Vec::new();
    let mut n = 0u64;
    loop {
        uops.clear();
        match fe.step(&mut uops) {
            Ok(true) => n += uops.len() as u64,
            Ok(false) => break,
            Err(e) => panic!("{path}: {e} (output so far: {:?})", String::from_utf8_lossy(fe.output())),
        }
        assert!(fe.instret() < 2_000_000_000);
    }
    Some((fe, n))
}

/// Runs prebuilt example ELFs if `SIMPIPE_X86_ELF_DIR` points at them
/// (see examples/x86/README.md).
#[test]
#[ignore]
fn compiled_examples() {
    let dir = std::env::var("SIMPIPE_X86_ELF_DIR")
        .unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/x86/build").into());
    let mut ran = 0;
    for (name, expect) in [
        ("fib", "fib(25)=75025\n"),
        ("sort", "sorted ok checksum=76820064\n"),
        ("matmul", "matmul trace=3875.500000\n"),
        ("crc", "crc32=9f2ba2f0\n"),
        ("hello", "Hello from x86-64 on simpipe! 42 0x2a\n"),
    ] {
        let p = format!("{dir}/{name}");
        if let Some((fe, uops)) = run_elf(&p) {
            let out = String::from_utf8_lossy(fe.output()).into_owned();
            eprintln!("{name}: exit={:?} insts={} uops={} out={out:?}", fe.exit_code(), fe.instret(), uops);
            assert_eq!(out, expect, "{name}");
            assert_eq!(fe.exit_code(), Some(0), "{name}");
            ran += 1;
        }
    }
    eprintln!("ran {ran} compiled examples from {dir}");
}

/// Linear-sweep the text of the ELFs in SIMPIPE_X86_ELF_DIR and list unsupported encodings.
#[test]
#[ignore]
fn sweep_unsupported() {
    let dir = std::env::var("SIMPIPE_X86_ELF_DIR").unwrap_or_default();
    let mut seen = std::collections::BTreeMap::<String, usize>::new();
    for ent in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
        let data = std::fs::read(ent.path()).unwrap();
        let mut mem = GuestMemory::new();
        let Ok(img) = crate::loader::load_elf(&data, &mut mem) else { continue };
        for &(lo, hi) in &img.text_ranges {
            let mut pc = lo;
            while pc < hi {
                let mut buf = [0u8; 16];
                mem.read_bytes(pc, &mut buf);
                match decode::decode(&buf, pc) {
                    Ok(i) => pc += i.len as u64,
                    Err(e) => {
                        let k = format!("{e}").split(" at pc").next().unwrap().to_string();
                        *seen.entry(format!("{k} [{:02x?}]", &buf[..6])).or_default() += 1;
                        pc += 1;
                    }
                }
            }
        }
    }
    let mut agg = std::collections::BTreeMap::<String, usize>::new();
    for (k, v) in &seen {
        *agg.entry(k.split(" [").next().unwrap().to_string()).or_default() += v;
    }
    for (k, v) in agg {
        eprintln!("{v:6}  {k}");
    }
}

// ----- SDM reference vectors --------------------------------------------------

/// Scratch data address used by the reference-vector tests.
const DATA: u64 = 0x60_0000;

/// Run `code` followed by `ret`, after `setup` has initialised the state.
fn x86(code: &[u8], setup: impl FnOnce(&mut X86Frontend)) -> X86Frontend {
    x86_uops(code, setup).0
}

/// Like [`x86`], also returning the uops grouped per dynamic instruction.
fn x86_uops(code: &[u8], setup: impl FnOnce(&mut X86Frontend)) -> (X86Frontend, Vec<Vec<MicroOp>>) {
    let mut c = code.to_vec();
    c.push(0xc3);
    let mut fe = X86Frontend::from_code(&c, BASE);
    setup(&mut fe);
    let mut uops = Vec::new();
    while fe.step(&mut uops).unwrap() {}
    let mut per: Vec<Vec<MicroOp>> = Vec::new();
    for u in uops {
        match per.last_mut() {
            Some(v) if v[0].seq == u.seq => v.push(u),
            _ => per.push(vec![u]),
        }
    }
    (fe, per)
}

/// Execute the first instruction of `code` and return its error.
fn x86_err(code: &[u8], setup: impl FnOnce(&mut X86Frontend)) -> SimError {
    let mut fe = X86Frontend::from_code(code, BASE);
    setup(&mut fe);
    let mut v = Vec::new();
    let err = fe.step(&mut v).unwrap_err();
    assert!(v.is_empty());
    err
}

const ALL_FLAGS: u64 = CF | PF | AF | ZF | SF | OF;

#[test]
fn sdm_alu_flags() {
    // (code, rax, rbx, carry in, expected rax, expected flags, checked flags)
    let logic = CF | OF | SF | ZF | PF; // AF is undefined after logic ops
    let cases: &[(&[u8], u64, u64, bool, u64, u64, u64)] = &[
        (&[0x00, 0xd8], 0x1234_5678_9abc_de7f, 1, false, 0x1234_5678_9abc_de80, OF | SF | AF, ALL_FLAGS), // add al,bl
        (&[0x01, 0xd8], 0xdead_beef_ffff_ffff, 1, false, 0, CF | ZF | AF | PF, ALL_FLAGS),                // add eax,ebx
        (&[0x48, 0x11, 0xd8], i64::MAX as u64, 0, true, 1 << 63, OF | SF | AF | PF, ALL_FLAGS),           // adc rax,rbx
        (&[0x28, 0xd8], 0x80, 1, false, 0x7f, OF | AF, ALL_FLAGS),                                        // sub al,bl
        (&[0x19, 0xd8], 0xffff_ffff_0000_0000, 0, true, 0xffff_ffff, CF | SF | AF | PF, ALL_FLAGS),       // sbb eax,ebx
        (&[0x48, 0x39, 0xd8], 1, 2, false, 1, CF | SF | AF | PF, ALL_FLAGS),                              // cmp rax,rbx
        (&[0x48, 0xf7, 0xd8], 0, 0, true, 0, ZF | PF, ALL_FLAGS),                                         // neg rax
        (&[0x48, 0xf7, 0xd8], 1 << 63, 0, false, 1 << 63, CF | OF | SF | PF, ALL_FLAGS),
        (&[0x48, 0xf7, 0xd8], 1, 0, false, u64::MAX, CF | SF | AF | PF, ALL_FLAGS),
        (&[0x21, 0xd8], 0xffff_ffff_8000_0001, 0x8000_0000, true, 0x8000_0000, SF | PF, logic), // and eax,ebx
        (&[0x08, 0xd8], 0x100, 0, true, 0x100, ZF | PF, logic),                                 // or al,bl
        (&[0x48, 0x31, 0xd8], 5, 5, true, 0, ZF | PF, logic),                                   // xor rax,rbx
        (&[0x84, 0xc3], 0x0f, 0xf0, true, 0x0f, ZF | PF, logic),                                // test bl,al
        (&[0xfe, 0xc0], 0x1ff, 0, true, 0x100, CF | ZF | AF | PF, ALL_FLAGS),                   // inc al keeps CF
        (&[0xfe, 0xc8], 0x80, 0, true, 0x7f, CF | OF | AF, ALL_FLAGS),                          // dec al keeps CF
    ];
    for (k, &(code, a, b, cin, r, f, m)) in cases.iter().enumerate() {
        let fe = x86(code, |fe| {
            fe.gpr[0] = a;
            fe.gpr[3] = b;
            fe.rflags = 0x202 | if cin { CF } else { 0 };
        });
        assert_eq!(fe.gpr[0], r, "case {k}: result");
        assert_eq!(fe.rflags & m, f, "case {k}: flags");
    }
}

#[test]
fn sdm_shifts_rotates() {
    // AF is undefined after shifts.
    let szp = CF | OF | SF | ZF | PF;
    // (code, rax, rcx, flags in, expected rax, expected flags, checked flags)
    let cases: &[(&[u8], u64, u64, u64, u64, u64, u64)] = &[
        (&[0xd0, 0xe0], 0xc0, 0, 0, 0x80, CF | SF, szp),      // shl al,1
        (&[0xd0, 0xe0], 0x40, 0, 0, 0x80, OF | SF, szp),      // shl al,1
        (&[0xd0, 0xe8], 0x81, 0, 0, 0x40, CF | OF, szp),      // shr al,1: OF = old MSB
        (&[0xd0, 0xf8], 0x81, 0, 0, 0xc0, CF | SF | PF, szp), // sar al,1: OF = 0
        (&[0xc1, 0xe0, 0x21], 0x4000_0000, 0, 0, 0x8000_0000, OF | SF | PF, szp), // shl eax,33 (count & 31)
        (&[0xd0, 0xc0], 0x80, 0, 0, 0x01, CF | OF, CF | OF),  // rol al,1
        (&[0xd0, 0xc8], 0x01, 0, 0, 0x80, CF | OF, CF | OF),  // ror al,1
        (&[0xd0, 0xd0], 0x80, 0, CF, 0x01, CF | OF, CF | OF), // rcl al,1
        (&[0xd0, 0xd8], 0x01, 0, 0, 0x00, CF, CF | OF),       // rcr al,1
        (&[0xc0, 0xd0, 0x09], 0x55, 0, CF, 0x55, CF, CF),     // rcl al,9: 9 mod 9 = 0
        (&[0x48, 0xd3, 0xe0], 1, 65, 0, 2, 0, szp),           // shl rax,cl: count & 63
        // shl ax,cl with cl=0: no change to the operand or to any flag.
        (&[0x66, 0xd3, 0xe0], 0xffff_0000_0000_8001, 0, CF | OF | SF, 0xffff_0000_0000_8001, CF | OF | SF, ALL_FLAGS),
    ];
    for (k, &(code, a, cl, fin, r, f, m)) in cases.iter().enumerate() {
        let fe = x86(code, |fe| {
            fe.gpr[0] = a;
            fe.gpr[1] = cl;
            fe.rflags = 0x202 | fin;
        });
        assert_eq!(fe.gpr[0], r, "case {k}: result");
        assert_eq!(fe.rflags & m, f, "case {k}: flags");
    }
    // shld rax,rbx,4 / shrd eax,ebx,cl
    let fe = x86(&[0x48, 0x0f, 0xa4, 0xd8, 0x04], |fe| {
        fe.gpr[0] = 0x0123_4567_89ab_cdef;
        fe.gpr[3] = 0xf000_0000_0000_0000;
    });
    assert_eq!(fe.gpr[0], 0x1234_5678_9abc_deff);
    assert_eq!(fe.rflags & CF, 0);
    let fe = x86(&[0x0f, 0xad, 0xd8], |fe| {
        fe.gpr[0] = 0xffff_ffff_1234_5678;
        fe.gpr[3] = 0xab;
        fe.gpr[1] = 8;
    });
    assert_eq!(fe.gpr[0], 0xab12_3456);
    assert_eq!(fe.rflags & CF, 0);
}

#[test]
fn sdm_mul_div() {
    // (code, rax, rbx/rcx, expected rax, expected rdx (None: unchecked), CF|OF (None: undefined))
    let cases: &[(&[u8], u64, u64, u64, Option<u64>, Option<u64>)] = &[
        (&[0xf6, 0xe3], 0xffff_0080, 2, 0xffff_0100, None, Some(CF | OF)), // mul bl -> ax
        (&[0xf6, 0xeb], 0x1234_00ff, 2, 0x1234_fffe, None, Some(0)),       // imul bl: -1*2
        (&[0x6b, 0xc3, 0x02], 0, 0x4000_0000, 0x8000_0000, None, Some(CF | OF)), // imul eax,ebx,2
        (&[0xf6, 0xf3], 0x0105, 2, 0x0182, None, None),                    // div bl: al=q ah=r
        (&[0xf6, 0xfb], 0xfff9, 2, 0xfffd, None, None),                    // idiv bl: -7/2
        (&[0x48, 0xf7, 0xe1], u64::MAX, u64::MAX, 1, Some(u64::MAX - 1), Some(CF | OF)), // mul rcx
        (&[0x48, 0xf7, 0xe9], u64::MAX, u64::MAX, 1, Some(0), Some(0)),    // imul rcx: -1*-1
    ];
    for (k, &(code, a, b, r, d, f)) in cases.iter().enumerate() {
        let fe = x86(code, |fe| {
            fe.gpr[0] = a;
            fe.gpr[3] = b;
            fe.gpr[1] = b;
            fe.gpr[2] = 0;
        });
        assert_eq!(fe.gpr[0], r, "case {k}: rax");
        if let Some(d) = d {
            assert_eq!(fe.gpr[2], d, "case {k}: rdx");
        }
        if let Some(f) = f {
            assert_eq!(fe.rflags & (CF | OF), f, "case {k}: flags");
        }
    }
    // #DE: 8-bit quotient overflow and divide by zero.
    let e = x86_err(&[0xf6, 0xf3], |fe| {
        fe.gpr[0] = 0x0200;
        fe.gpr[3] = 2;
    });
    assert!(format!("{e}").contains("#DE"), "{e}");
    let e = x86_err(&[0x48, 0xf7, 0xf1], |fe| fe.gpr[1] = 0);
    assert!(format!("{e}").contains("#DE"), "{e}");
}

#[test]
fn sdm_moves_and_extensions() {
    // (code, rax, rbx, rdx, checked reg, expected); rsi starts as 0x4444...
    let cases: &[(&[u8], u64, u64, u64, usize, u64)] = &[
        (&[0x48, 0x0f, 0xbe, 0xc3], 0, 0x80, 0, 0, 0xffff_ffff_ffff_ff80), // movsx rax,bl
        (&[0x0f, 0xb6, 0xc4], 0xffff_ffff_ffff_abcd, 0, 0, 0, 0xab),       // movzx eax,ah
        (&[0x98], 0xffff_ffff_1234_8000, 0, 0, 0, 0xffff_8000),            // cwde
        (&[0x99], 0x8000_0000, 0, 0x1234_5678_0000_0000, 2, 0xffff_ffff),  // cdq
        (&[0x66, 0x98], 0x1234_5678_9abc_de80, 0, 0, 0, 0x1234_5678_9abc_ff80), // cbw
        (&[0x48, 0x98], 0x8000_0000, 0, 0, 0, 0xffff_ffff_8000_0000),      // cdqe
        (&[0x48, 0x99], 1 << 63, 0, 0, 2, u64::MAX),                       // cqo
        (&[0x88, 0xdc], 0x1111_1111_1111_1111, 0x22, 0, 0, 0x1111_1111_1111_2211), // mov ah,bl
        (&[0x40, 0x88, 0xc6], 0x33, 0, 0, 6, 0x4444_4444_4444_4433),       // mov sil,al
        (&[0x66, 0x89, 0xd8], 0x5555_5555_5555_5555, 0x1234, 0, 0, 0x5555_5555_5555_1234), // mov ax,bx
        (&[0x89, 0xd8], 0x5555_5555_5555_5555, 0xffff_ffff_0000_1234, 0, 0, 0x1234), // mov eax,ebx
        (&[0x87, 0xc0], 0xffff_ffff_0000_0001, 0, 0, 0, 1),                // xchg eax,eax zero-extends
        (&[0x90], 0xffff_ffff_0000_0001, 0, 0, 0, 0xffff_ffff_0000_0001),  // nop does not
        (&[0x0f, 0xc8], 0xffff_ffff_1122_3344, 0, 0, 0, 0x4433_2211),      // bswap eax
    ];
    for (k, &(code, a, b, d, reg, r)) in cases.iter().enumerate() {
        let fe = x86(code, |fe| {
            fe.gpr[0] = a;
            fe.gpr[3] = b;
            fe.gpr[2] = d;
            fe.gpr[6] = 0x4444_4444_4444_4444;
        });
        assert_eq!(fe.gpr[reg], r, "case {k}");
    }
    // cmovne eax,ebx with ZF=1: not moved, but the 32-bit destination is still zero-extended.
    let fe = x86(&[0x0f, 0x45, 0xc3], |fe| {
        fe.gpr[0] = 0xdead_beef_0000_0001;
        fe.gpr[3] = 7;
        fe.rflags |= ZF;
    });
    assert_eq!(fe.gpr[0], 1);
    // setb al / sete byte [rbx]
    let mut fe = x86(&[0x0f, 0x92, 0xc0, 0x0f, 0x94, 0x03], |fe| {
        fe.gpr[0] = 0xffff;
        fe.gpr[3] = DATA;
        fe.rflags |= CF | ZF;
        fe.mem.write_u64(DATA, u64::MAX);
    });
    assert_eq!(fe.gpr[0], 0xff01);
    assert_eq!(fe.mem.read_u64(DATA), 0xffff_ffff_ffff_ff01);
    // lahf; sahf with ah=0 clears SF ZF AF PF CF but keeps OF.
    let fe = x86(&[0x9f], |fe| fe.rflags = 0x202 | SF | ZF | CF | OF);
    assert_eq!((fe.gpr[0] >> 8) & 0xff, 0xc3);
    let fe = x86(&[0x9e], |fe| {
        fe.gpr[0] = 0;
        fe.rflags = 0x202 | ALL_FLAGS;
    });
    assert_eq!(fe.rflags & ALL_FLAGS, OF);
}

#[test]
fn sdm_bit_ops() {
    // bt dword [rbx], ecx with ecx=35 tests bit 3 of the dword at rbx+4.
    let fe = x86(&[0x0f, 0xa3, 0x0b], |fe| {
        fe.gpr[3] = DATA;
        fe.gpr[1] = 35;
        fe.mem.write_u64(DATA, 0x8_0000_0000);
    });
    assert_eq!(fe.rflags & CF, CF);
    // bt qword [rbx], rcx with rcx=-1 tests bit 63 of the qword at rbx-8.
    let fe = x86(&[0x48, 0x0f, 0xa3, 0x0b], |fe| {
        fe.gpr[3] = DATA + 8;
        fe.gpr[1] = u64::MAX;
        fe.mem.write_u64(DATA, 1 << 63);
    });
    assert_eq!(fe.rflags & CF, CF);
    // bts dword [rbx], 35: the immediate is taken modulo 32 (bit 3 of [rbx]).
    let mut fe = x86(&[0x0f, 0xba, 0x2b, 0x23], |fe| {
        fe.gpr[3] = DATA;
        fe.rflags |= CF;
    });
    assert_eq!(fe.rflags & CF, 0);
    assert_eq!(fe.mem.read_u64(DATA), 8);
    // (code, rbx, rax before, expected rax, expected flags, checked flags)
    let cases: &[(&[u8], u64, u64, u64, u64, u64)] = &[
        (&[0xf3, 0x0f, 0xbc, 0xc3], 0, 0, 32, CF, CF | ZF), // tzcnt eax,0
        (&[0xf3, 0x0f, 0xbc, 0xc3], 1, 0, 0, ZF, CF | ZF),  // tzcnt eax,1
        (&[0xf3, 0x0f, 0xbd, 0xc3], 0x1_0000, 0, 15, 0, CF | ZF), // lzcnt eax
        (&[0xf3, 0x0f, 0xbd, 0xc3], 0x8000_0000, 0, 0, ZF, CF | ZF),
        (&[0xf3, 0x0f, 0xb8, 0xc3], 0, 0, 0, ZF, ALL_FLAGS), // popcnt eax,0
        (&[0xf3, 0x0f, 0xb8, 0xc3], 0x00ff_00ff, 0, 16, 0, ALL_FLAGS),
        (&[0x0f, 0xbc, 0xc3], 0x80, 0, 7, 0, ZF),         // bsf eax
        (&[0x0f, 0xbc, 0xc3], 0, 0x1234, 0x1234, ZF, ZF), // bsf: src 0 sets ZF
        (&[0x48, 0x0f, 0xbd, 0xc3], 0x8000_0000_0000_0001, 0, 63, 0, ZF), // bsr rax
    ];
    for (k, &(code, b, a, r, f, m)) in cases.iter().enumerate() {
        let fe = x86(code, |fe| {
            fe.gpr[3] = b;
            fe.gpr[0] = a;
            fe.rflags = 0x202 | ALL_FLAGS;
        });
        assert_eq!(fe.gpr[0], r, "case {k}: result");
        assert_eq!(fe.rflags & m, f, "case {k}: flags");
    }
}

#[test]
fn sdm_sse() {
    let d = |x: f64| x.to_bits() as u128;
    let hi = 0x1111_2222_3333_4444u128 << 64;
    // cvttsd2si: out-of-range and NaN give the integer indefinite value.
    for (x, r64, r32) in [
        (1e20, 1u64 << 63, 0x8000_0000u64),
        (f64::NAN, 1 << 63, 0x8000_0000),
        (-1.9, (-1i64) as u64, 0xffff_ffff),
        (3e9, 3_000_000_000, 0x8000_0000),
        (-2147483648.0, (-2147483648i64) as u64, 0x8000_0000),
        (-2147483649.0, (-2147483649i64) as u64, 0x8000_0000),
    ] {
        let fe = x86(&[0xf2, 0x48, 0x0f, 0x2c, 0xc0], |fe| fe.xmm[0] = d(x));
        assert_eq!(fe.gpr[0], r64, "cvttsd2si rax, {x}");
        let fe = x86(&[0xf2, 0x0f, 0x2c, 0xc0], |fe| {
            fe.xmm[0] = d(x);
            fe.gpr[0] = u64::MAX;
        });
        assert_eq!(fe.gpr[0], r32, "cvttsd2si eax, {x}");
    }
    // minsd/maxsd return the second (source) operand on NaN and on equal zeros.
    let nan = f64::from_bits(0x7ff8_0000_0000_0123);
    for (code, a, b, r) in [
        ([0xf2, 0x0f, 0x5d, 0xc1], nan, 1.0, 1.0f64.to_bits()),
        ([0xf2, 0x0f, 0x5d, 0xc1], 1.0, nan, nan.to_bits()),
        ([0xf2, 0x0f, 0x5d, 0xc1], 0.0, -0.0, (-0.0f64).to_bits()),
        ([0xf2, 0x0f, 0x5f, 0xc1], -0.0, 0.0, 0.0f64.to_bits()),
        ([0xf2, 0x0f, 0x5f, 0xc1], 2.0, 1.0, 2.0f64.to_bits()),
        ([0xf2, 0x0f, 0x5f, 0xc1], nan, 1.0, 1.0f64.to_bits()),
    ] {
        let fe = x86(&code, |fe| {
            fe.xmm[0] = hi | d(a);
            fe.xmm[1] = d(b);
        });
        assert_eq!(fe.xmm[0], hi | r as u128, "{code:02x?} {a} {b}");
    }
    // ucomisd / comisd: ZF PF CF from the compare, OF SF AF cleared.
    for code in [[0x66, 0x0f, 0x2e, 0xc1], [0x66, 0x0f, 0x2f, 0xc1]] {
        for (a, b, f) in [(nan, 1.0, ZF | PF | CF), (1.0, 2.0, CF), (2.0, 2.0, ZF), (3.0, 2.0, 0)] {
            let fe = x86(&code, |fe| {
                fe.xmm[0] = d(a);
                fe.xmm[1] = d(b);
                fe.rflags = 0x202 | ALL_FLAGS;
            });
            assert_eq!(fe.rflags & ALL_FLAGS, f, "{code:02x?} {a} {b}");
        }
    }
    // pxor; movq rax,xmm1; movq xmm2,rax (zeroes the upper lane); movd ecx,xmm1.
    let fe = x86(
        &[
            0x66, 0x0f, 0xef, 0xc0, // pxor xmm0,xmm0
            0x66, 0x48, 0x0f, 0x7e, 0xc8, // movq rax,xmm1
            0x66, 0x48, 0x0f, 0x6e, 0xd0, // movq xmm2,rax
            0x66, 0x0f, 0x7e, 0xc9, // movd ecx,xmm1
        ],
        |fe| {
            fe.xmm[0] = u128::MAX;
            fe.xmm[1] = hi | 0x8765_4321_dead_beef;
            fe.xmm[2] = u128::MAX;
            fe.gpr[1] = u64::MAX;
        },
    );
    assert_eq!(fe.xmm[0], 0);
    assert_eq!(fe.gpr[0], 0x8765_4321_dead_beef);
    assert_eq!(fe.xmm[2], 0x8765_4321_dead_beef);
    assert_eq!(fe.gpr[1], 0xdead_beef);
    // pcmpgtb is a signed compare; pcmpeqd; pshufd 0x1b reverses the dwords.
    let fe = x86(&[0x66, 0x0f, 0x64, 0xc1], |fe| {
        fe.xmm[0] = 0x7f_01;
        fe.xmm[1] = 0x80_02;
    });
    assert_eq!(fe.xmm[0], 0xff_00);
    let fe = x86(&[0x66, 0x0f, 0x76, 0xc1], |fe| {
        fe.xmm[0] = 5 | (6 << 32);
        fe.xmm[1] = 5 | (7 << 32);
    });
    assert_eq!(fe.xmm[0], 0xffff_ffff_ffff_ffff_0000_0000_ffff_ffff);
    let fe = x86(&[0x66, 0x0f, 0x70, 0xc1, 0x1b], |fe| fe.xmm[1] = 1 | (2 << 32) | (3 << 64) | (4 << 96));
    assert_eq!(fe.xmm[0], 4 | (3 << 32) | (2 << 64) | (1 << 96));
}

#[test]
fn sdm_stack_string_misc() {
    // push rsp pushes the value before the decrement.
    let mut rsp0 = 0;
    let fe = x86(&[0x54, 0x58], |fe| rsp0 = fe.gpr[4]);
    assert_eq!(fe.gpr[0], rsp0);
    // pop rsp loads rsp from the popped value (here the same slot).
    let fe = x86(&[0x54, 0x5c, 0x48, 0x89, 0xe0], |fe| rsp0 = fe.gpr[4]);
    assert_eq!(fe.gpr[0], rsp0);
    // leave: rsp = rbp + 8, rbp = [rbp].
    let fe = x86(&[0xc9], |fe| {
        fe.gpr[5] = DATA + 16;
        fe.mem.write_u64(DATA + 16, 0x1234);
        fe.mem.write_u64(DATA + 24, EXIT_TRAMPOLINE);
    });
    assert_eq!(fe.gpr[5], 0x1234);
    assert_eq!(fe.gpr[4], DATA + 32);
    // syscall clobbers rcx (return rip) and r11 (rflags).
    let fe = x86(&[0x0f, 0x05], |fe| {
        fe.gpr[0] = 39; // getpid
        fe.rflags = 0x202 | CF | SF;
    });
    assert_eq!(fe.gpr[1], BASE + 2);
    assert_eq!(fe.gpr[11], 0x202 | CF | SF);
    // std; rep movsb copies backwards.
    let mut fe = x86(&[0xfd, 0xf3, 0xa4, 0xfc], |fe| {
        fe.mem.write_bytes(DATA, b"abcd");
        fe.gpr[6] = DATA + 3;
        fe.gpr[7] = DATA + 0x103;
        fe.gpr[1] = 4;
    });
    let mut b = [0u8; 4];
    fe.mem.read_bytes(DATA + 0x100, &mut b);
    assert_eq!(&b, b"abcd");
    assert_eq!((fe.gpr[6], fe.gpr[7], fe.gpr[1]), (DATA - 1, DATA + 0xff, 0));
    // rep movsb with rcx=0 does nothing (flags unchanged).
    let fe = x86(&[0xf3, 0xa4], |fe| {
        fe.gpr[6] = DATA;
        fe.gpr[7] = DATA + 8;
        fe.gpr[1] = 0;
        fe.rflags = 0x202 | CF | ZF;
    });
    assert_eq!((fe.gpr[6], fe.gpr[7], fe.rflags & ALL_FLAGS), (DATA, DATA + 8, CF | ZF));
    // repe cmpsb stops after the first mismatch.
    let fe = x86(&[0xf3, 0xa6], |fe| {
        fe.mem.write_bytes(DATA, b"abcX");
        fe.mem.write_bytes(DATA + 8, b"abcY");
        fe.gpr[6] = DATA;
        fe.gpr[7] = DATA + 8;
        fe.gpr[1] = 10;
    });
    assert_eq!((fe.gpr[1], fe.gpr[6], fe.gpr[7]), (6, DATA + 4, DATA + 12));
    assert_eq!(fe.rflags & (ZF | CF), CF);
    // repne scasb (strlen idiom).
    let fe = x86(&[0xf2, 0xae], |fe| {
        fe.mem.write_bytes(DATA, b"hello\0");
        fe.gpr[0] = 0;
        fe.gpr[7] = DATA;
        fe.gpr[1] = u64::MAX;
    });
    assert_eq!((fe.gpr[1], fe.gpr[7]), (u64::MAX - 6, DATA + 6));
    assert_eq!(fe.rflags & ZF, ZF);
    // rep stosq
    let mut fe = x86(&[0xf3, 0x48, 0xab], |fe| {
        fe.gpr[0] = 0x1122_3344_5566_7788;
        fe.gpr[7] = DATA;
        fe.gpr[1] = 3;
    });
    assert_eq!(fe.mem.read_u64(DATA + 16), 0x1122_3344_5566_7788);
    assert_eq!(fe.gpr[7], DATA + 24);
    // xchg with memory, lock xadd and lock cmpxchg values.
    let mut fe = x86(&[0x48, 0x87, 0x03, 0xf0, 0x0f, 0xc1, 0x4b, 0x08], |fe| {
        fe.gpr[3] = DATA;
        fe.gpr[0] = 11;
        fe.gpr[1] = 0xffff_ffff_0000_0003;
        fe.mem.write_u64(DATA, 22);
        fe.mem.write_u64(DATA + 8, 5);
    });
    assert_eq!((fe.gpr[0], fe.mem.read_u64(DATA)), (22, 11));
    assert_eq!((fe.gpr[1], fe.mem.read_u64(DATA + 8)), (5, 8));
    for (rax, mem, new_mem, new_rax, zf) in [(7u64, 7u64, 99u64, 7u64, ZF), (6, 7, 7, 7, 0)] {
        let mut fe = x86(&[0xf0, 0x48, 0x0f, 0xb1, 0x0b], |fe| {
            fe.gpr[3] = DATA;
            fe.gpr[0] = rax;
            fe.gpr[1] = 99;
            fe.mem.write_u64(DATA, mem);
        });
        assert_eq!((fe.mem.read_u64(DATA), fe.gpr[0], fe.rflags & ZF), (new_mem, new_rax, zf));
    }
}

// ----- regression tests for fixed defects ---------------------------------------

#[test]
fn lock_rmw_is_one_atomic_uop() {
    let code = [
        0xf0, 0x48, 0x01, 0x03, // lock add qword [rbx], rax
        0xf0, 0xff, 0x43, 0x08, // lock inc dword [rbx+8]
        0xf0, 0x48, 0x0f, 0xab, 0x0b, // lock bts qword [rbx], rcx
        0xf0, 0x80, 0x73, 0x01, 0x55, // lock xor byte [rbx+1], 0x55
        0xf0, 0x48, 0xf7, 0x5b, 0x10, // lock neg qword [rbx+16]
        0xf0, 0xf7, 0x53, 0x18, // lock not dword [rbx+24]
        0xf0, 0x48, 0x29, 0x53, 0x10, // lock sub qword [rbx+16], rdx
        0xf0, 0x0f, 0xba, 0x73, 0x08, 0x00, // lock btr dword [rbx+8], 0
        0xf0, 0x48, 0x83, 0x4b, 0x20, 0x01, // lock or qword [rbx+32], 1
        0x48, 0x01, 0x03, // add qword [rbx], rax (not locked)
    ];
    let (mut fe, per) = x86_uops(&code, |fe| {
        fe.gpr[0] = 5;
        fe.gpr[1] = 3;
        fe.gpr[2] = 7;
        fe.gpr[3] = DATA;
        fe.mem.write_u64(DATA, 10);
        fe.mem.write_u64(DATA + 8, 0xffff_ffff);
        fe.mem.write_u64(DATA + 16, 4);
        fe.mem.write_u64(DATA + 24, 0x0f0f_0f0f);
        fe.mem.write_u64(DATA + 32, 0x10);
    });
    assert_eq!(fe.mem.read_u64(DATA), 0x550f + 5);
    assert_eq!(fe.mem.read_u64(DATA + 8), 0);
    assert_eq!(fe.mem.read_u64(DATA + 16) as i64, -11);
    assert_eq!(fe.mem.read_u64(DATA + 24), 0xf0f0_f0f0);
    assert_eq!(fe.mem.read_u64(DATA + 32), 0x11);
    // (memory offset, size, register source, writes flags)
    let expect: [(u64, u8, Option<ArchReg>, bool); 9] = [
        (0, 8, Some(0), true),
        (8, 4, None, true),
        (0, 8, Some(1), true),
        (1, 1, None, true),
        (16, 8, None, true),
        (24, 4, None, false),
        (16, 8, Some(2), true),
        (8, 4, None, true),
        (32, 8, None, true),
    ];
    for (k, (off, size, src, wf)) in expect.into_iter().enumerate() {
        let u = &per[k];
        assert_eq!(u.len(), 1, "inst {k}: {u:?}");
        let u = u[0];
        assert_eq!(u.class, OpClass::Atomic, "inst {k}");
        assert_eq!(u.mem, Some(MemInfo { addr: DATA + off, size }), "inst {k}");
        assert!(u.src_iter().any(|r| r == 3), "inst {k}: base register");
        if let Some(s) = src {
            assert!(u.src_iter().any(|r| r == s), "inst {k}: data register");
        }
        assert_eq!(u.dst_iter().collect::<Vec<_>>(), if wf { vec![REG_RFLAGS] } else { vec![] }, "inst {k}");
    }
    let plain = &per[9];
    assert_eq!(plain.iter().map(|u| u.class).collect::<Vec<_>>(), [OpClass::Load, OpClass::IntAlu, OpClass::Store]);
    // Flags of the last locked op: or 0x10,1 -> 0x11 (PF set: two bits).
    assert_eq!(fe.rflags & (ZF | SF | PF | CF | OF), PF);
}

#[test]
fn lock_prefix_on_non_lockable_is_illegal() {
    for code in [
        &[0xf0, 0x48, 0x01, 0xd8][..],   // lock add rax, rbx
        &[0xf0, 0x48, 0x89, 0x03],       // lock mov [rbx], rax
        &[0xf0, 0x48, 0x0f, 0xa3, 0x0b], // lock bt [rbx], rcx
        &[0xf0, 0x48, 0x39, 0x03],       // lock cmp [rbx], rax
    ] {
        let e = x86_err(code, |fe| fe.gpr[3] = DATA);
        assert!(matches!(e, SimError::IllegalInstruction { .. }), "{code:02x?}: {e}");
    }
}

#[test]
fn fences_and_0f_ae_group() {
    let code = [
        0x0f, 0xae, 0xf0, // mfence
        0x0f, 0xae, 0xe8, // lfence
        0x0f, 0xae, 0xf8, // sfence
        0x0f, 0xae, 0x1b, // stmxcsr [rbx]
        0x0f, 0xae, 0x53, 0x08, // ldmxcsr [rbx+8]
        0x0f, 0xae, 0x5b, 0x10, // stmxcsr [rbx+16]
        0x0f, 0xae, 0x3b, // clflush [rbx]
    ];
    let (mut fe, per) = x86_uops(&code, |fe| {
        fe.gpr[3] = DATA;
        // Round-to-nearest with all exceptions masked and the sticky flags set.
        fe.mem.write_u64(DATA + 8, 0x1fbf);
    });
    for u in &per[..3] {
        assert_eq!(u.len(), 1);
        assert_eq!(u[0].class, OpClass::Fence);
        assert!(u[0].serialize);
    }
    assert_eq!(fe.mem.read_u64(DATA) & 0xffff_ffff, 0x1f80);
    assert_eq!(per[3][0].class, OpClass::Store);
    assert_eq!(per[4][0].class, OpClass::Load);
    assert_eq!(fe.mem.read_u64(DATA + 16) & 0xffff_ffff, 0x1fbf);
    assert_eq!(disasm::format(&decode::decode(&code, BASE).unwrap(), BASE), "mfence");
    // Every MXCSR mode (rounding control, FTZ, DAZ, unmasked exceptions) loads.
    for v in [0x7f80u64, 0x9f80, 0x1fc0, 0x0000] {
        let fe = x86(&[0x0f, 0xae, 0x13], |fe| {
            fe.gpr[3] = DATA;
            fe.mem.write_u64(DATA, v);
        });
        assert_eq!(fe.mxcsr as u64, v);
    }
    // Reserved MXCSR bits raise #GP.
    let e = x86_err(&[0x0f, 0xae, 0x13], |fe| {
        fe.gpr[3] = DATA;
        fe.mem.write_u64(DATA, 0x1_1f80);
    });
    assert!(format!("{e}").contains("#GP"), "{e}");
    // xsave state saves are not supported: clear error, not silent nop.
    for code in [[0x0f, 0xae, 0x23], [0x0f, 0xae, 0x2b]] {
        let e = x86_err(&code, |fe| fe.gpr[3] = DATA);
        assert!(matches!(e, SimError::Unsupported { .. }), "{code:02x?}: {e}");
    }
}

#[test]
fn idiv_quotient_overflow_is_divide_error() {
    // rdx:rax = -2^127, divisor -1: the quotient 2^127 does not fit (#DE).
    let e = x86_err(&[0x48, 0xf7, 0xf9], |fe| {
        fe.gpr[2] = 1 << 63;
        fe.gpr[0] = 0;
        fe.gpr[1] = u64::MAX;
    });
    assert!(format!("{e}").contains("#DE"), "{e}");
    // 64-bit INT_MIN / -1 (sign-extended dividend) also faults.
    let e = x86_err(&[0x48, 0xf7, 0xf9], |fe| {
        fe.gpr[2] = u64::MAX;
        fe.gpr[0] = 1 << 63;
        fe.gpr[1] = u64::MAX;
    });
    assert!(format!("{e}").contains("#DE"), "{e}");
}

#[test]
fn shift_by_zero_still_zero_extends_32bit_destination() {
    let code = [
        0xd3, 0xe0, // shl eax, cl
        0xd3, 0xcb, // ror ebx, cl
        0x0f, 0xa5, 0xf2, // shld edx, esi, cl
        0xd3, 0xd7, // rcl edi, cl
        0x41, 0xc1, 0xe8, 0x00, // shr r8d, 0
        0x41, 0xc1, 0xf9, 0x20, // sar r9d, 32 (count masked to 0)
        0x66, 0xd3, 0xe5, // shl bp, cl (16-bit: upper bits kept)
    ];
    let flags = 0x202 | CF | OF | SF | ZF | PF | AF;
    let fe = x86(&code, |fe| {
        for r in [0, 2, 3, 5, 6, 7, 8, 9] {
            fe.gpr[r] = 0xdead_beef_0000_0011 + r as u64;
        }
        fe.gpr[1] = 0;
        fe.rflags = flags;
    });
    for r in [0, 2, 3, 7, 8, 9] {
        assert_eq!(fe.gpr[r], 0x11 + r as u64, "{}", GPR_NAMES[r]);
    }
    assert_eq!(fe.gpr[5], 0xdead_beef_0000_0016);
    assert_eq!(fe.rflags, flags);
}

#[test]
fn lea_with_address_size_prefix_wraps_at_32_bits() {
    let fe = x86(&[0x67, 0x48, 0x8d, 0x04, 0x0b], |fe| {
        fe.gpr[3] = 0xffff_ffff;
        fe.gpr[1] = 2;
    });
    assert_eq!(fe.gpr[0], 1);
}

#[test]
fn sse3_encodings_are_rejected() {
    for code in [[0xf2, 0x0f, 0x12, 0xc1], [0xf3, 0x0f, 0x12, 0xc1], [0xf3, 0x0f, 0x16, 0xc1]] {
        let e = x86_err(&code, |_| {});
        assert!(matches!(e, SimError::Unsupported { .. }), "{code:02x?}: {e}");
    }
}

#[test]
fn cpuid_reports_only_implemented_features() {
    let fe = x86(&[0x0f, 0xa2], |fe| fe.gpr[0] = 1);
    let (ecx, edx) = (fe.gpr[1], fe.gpr[2]);
    assert_eq!(ecx & 1, 0, "SSE3");
    assert_eq!(ecx & (1 << 9), 0, "SSSE3");
    assert_eq!(ecx & ((1 << 19) | (1 << 20) | (1 << 28)), 0, "SSE4.1/4.2/AVX");
    assert_ne!(ecx & (1 << 23), 0, "POPCNT");
    assert_eq!(edx & (3 << 25), 3 << 25, "SSE/SSE2");
    // A leaf above the maximum basic (4) or extended (0x8000_0001) leaf
    // returns the highest basic leaf, as on hardware.
    let leaf = |l: u64, sub: u64| {
        let fe = x86(&[0x0f, 0xa2], |fe| (fe.gpr[0], fe.gpr[1]) = (l, sub));
        (fe.gpr[0], fe.gpr[3], fe.gpr[1], fe.gpr[2])
    };
    for sub in 0..5 {
        assert_eq!(leaf(7, sub), leaf(4, sub));
        assert_eq!(leaf(0x8000_0008, sub), leaf(4, sub));
    }
    assert_ne!(leaf(7, 0), (0, 0, 0, 0));
}

#[test]
fn popf_keeps_the_user_writable_id_and_ac_flags() {
    // pushfq; pop rax; or rax, 0x240000 (ID | AC); push rax; popfq; pushfq; pop rbx
    let fe = x86(&[0x9c, 0x58, 0x48, 0x0d, 0x00, 0x00, 0x24, 0x00, 0x50, 0x9d, 0x9c, 0x5b], |_| {});
    assert_eq!(fe.gpr[3] & 0x24_0000, 0x24_0000);
    // ... and clears them again; system flags (IF, IOPL, TF) stay as they were.
    let fe = x86(&[0x6a, 0x00, 0x9d, 0x9c, 0x5b], |fe| fe.rflags |= 0x24_0000); // push 0; popfq; pushfq; pop rbx
    assert_eq!(fe.gpr[3], 0x202);
}

#[test]
fn bsf_bsr_with_a_zero_source_keep_the_destination() {
    let run = |code: &[u8]| x86(code, |fe| (fe.gpr[0], fe.gpr[1]) = (0xdead_beef_0000_1234, 0));
    for (code, want) in [
        (&[0x0f, 0xbc, 0xc1][..], 0x1234), // bsf eax, ecx: a 32-bit write zero-extends
        (&[0x0f, 0xbd, 0xc1], 0x1234),     // bsr eax, ecx
        (&[0x48, 0x0f, 0xbc, 0xc1], 0xdead_beef_0000_1234), // bsf rax, rcx: unchanged
        (&[0x66, 0x0f, 0xbd, 0xc1], 0xdead_beef_0000_1234), // bsr ax, cx: unchanged
    ] {
        let fe = run(code);
        assert_eq!(fe.gpr[0], want, "{code:x?}");
        assert_ne!(fe.rflags & ZF, 0);
    }
}

#[test]
fn readlink_and_readlinkat_report_no_links() {
    // As on RISC-V: there are no symbolic links, so every path is ENOENT.
    for (n, args) in [(267u64, [AT_FDCWD32, 0x7000_0000, 0x7000_1000, 64]), (89, [0x7000_0000, 0x7000_1000, 64, 0])] {
        let fe = x86(&[0x0f, 0x05], |fe| {
            fe.mem.write_bytes(0x7000_0000, b"/proc/self/exe\0");
            (fe.gpr[0], fe.gpr[7], fe.gpr[6], fe.gpr[2], fe.gpr[10]) = (n, args[0], args[1], args[2], args[3]);
        });
        assert_eq!(fe.gpr[0] as i64, -2, "syscall {n}");
    }
}

/// AT_FDCWD as x86-64 glibc passes it: the int -100 zero-extended.
const AT_FDCWD32: u64 = 0xffff_ff9c;

#[test]
fn relative_paths_and_heterogeneous_calls_reach_the_environment() {
    // openat(AT_FDCWD zero-extended, "rel.txt", O_WRONLY | O_CREAT) succeeds.
    let fe = x86(&[0x0f, 0x05], |fe| {
        fe.mem.write_bytes(0x7000_0000, b"rel.txt\0");
        (fe.gpr[0], fe.gpr[7], fe.gpr[6], fe.gpr[2], fe.gpr[10]) = (257, AT_FDCWD32, 0x7000_0000, 0o101, 0o644);
    });
    assert_eq!(fe.gpr[0], 3);
    // The device calls of heterogeneous mode reach the attached GPU: alloc
    // returns a device address, query of every stream (-1) reports idle,
    // and a bad stream is EINVAL (not ENOSYS).
    let dev = crate::hetero::DeviceHandle::new(&crate::gpu::preset("edu-tiny").unwrap()).unwrap();
    let call = |n: u64, a0: u64| {
        let dev = dev.clone();
        x86(&[0x0f, 0x05], move |fe| {
            fe.attach_gpu(dev);
            (fe.gpr[0], fe.gpr[7]) = (n, a0);
        })
        .gpr[0] as i64
    };
    use crate::hetero::nr::{GPU_ALLOC, GPU_QUERY};
    assert!(call(GPU_ALLOC, 64) > 0);
    assert_eq!(call(GPU_QUERY, u64::MAX), 1);
    assert_eq!(call(GPU_QUERY, 99), -22);
}

/// Leaf 2 points to leaf 4, whose subleaves describe the caches (the sizes
/// C libraries tune memcpy with): ways * partitions * line * sets bytes.
#[test]
fn cpuid_describes_the_caches() {
    let leaf = |l: u64, sub: u64| {
        let fe = x86(&[0x0f, 0xa2], |fe| {
            fe.gpr[0] = l;
            fe.gpr[1] = sub;
        });
        (fe.gpr[0] as u32, fe.gpr[3] as u32, fe.gpr[1] as u32, fe.gpr[2] as u32)
    };
    assert_eq!(leaf(0, 0).0, 4, "maximum leaf");
    assert_eq!(leaf(2, 0), (0xff01, 0, 0, 0));
    let mut found = vec![];
    for sub in 0.. {
        let (a, b, c, _) = leaf(4, sub);
        if a & 31 == 0 {
            break;
        }
        let bytes = ((b >> 22) + 1) * (((b >> 12) & 0x3ff) + 1) * ((b & 0xfff) + 1) * (c + 1);
        found.push((a & 31, (a >> 5) & 7, bytes / 1024));
    }
    assert_eq!(found, [(1, 1, 32), (2, 1, 32), (3, 2, 512), (3, 3, 4096)]);
}

#[test]
fn sse_nan_results_follow_x86_rules() {
    const QNAN64: u64 = 0xfff8_0000_0000_0000; // x86 default (indefinite) NaN
    const QNAN32: u32 = 0xffc0_0000;
    let hi = 0xabcdu128 << 64;
    let d = |x: f64| hi | x.to_bits() as u128;
    let code = [
        0xf2, 0x0f, 0x5e, 0xc1, // divsd xmm0, xmm1
        0xf2, 0x0f, 0x51, 0xd3, // sqrtsd xmm2, xmm3
        0xf2, 0x0f, 0x58, 0xe5, // addsd xmm4, xmm5
        0xf3, 0x0f, 0x59, 0xf7, // mulss xmm6, xmm7
        0xf2, 0x45, 0x0f, 0x5c, 0xc1, // subsd xmm8, xmm9
        0x0f, 0x59, 0xd3, // mulps xmm10... (see below)
    ];
    let code = &code[..code.len() - 3];
    let fe = x86(code, |fe| {
        fe.xmm[0] = d(0.0);
        fe.xmm[1] = d(0.0);
        fe.xmm[2] = d(5.0);
        fe.xmm[3] = d(-1.0);
        fe.xmm[4] = hi | 0x7ff8_0000_0000_0001; // QNaN in the destination wins
        fe.xmm[5] = 0x7ff8_0000_0000_0002;
        fe.xmm[6] = hi | 1.0f32.to_bits() as u128;
        fe.xmm[7] = 0x7f80_0001; // SNaN source is returned quietened
        fe.xmm[8] = d(f64::INFINITY);
        fe.xmm[9] = d(f64::INFINITY);
    });
    assert_eq!(fe.xmm[0], hi | QNAN64 as u128, "0/0");
    assert_eq!(fe.xmm[2], hi | QNAN64 as u128, "sqrt(-1)");
    assert_eq!(fe.xmm[4], hi | 0x7ff8_0000_0000_0001, "QNaN + QNaN");
    assert_eq!(fe.xmm[6], hi | 0x7fc0_0001, "1 * SNaN");
    assert_eq!(fe.xmm[8], hi | QNAN64 as u128, "inf - inf");
    // Packed single: 0 * inf in lane 1 gives the default NaN.
    let fe = x86(&[0x0f, 0x59, 0xc1], |fe| {
        fe.xmm[0] = (2.0f32.to_bits() as u128) | ((0.0f32.to_bits() as u128) << 32);
        fe.xmm[1] = (3.0f32.to_bits() as u128) | ((f32::INFINITY.to_bits() as u128) << 32);
    });
    assert_eq!(fe.xmm[0], (6.0f32.to_bits() as u128) | ((QNAN32 as u128) << 32));
}

#[test]
fn hlt_faults_in_user_mode() {
    let e = x86_err(&[0xf4], |fe| fe.gpr[0] = 3);
    assert!(format!("{e}").contains("#GP"), "{e}");
}

#[test]
fn decode_cache_checks_all_instruction_bytes() {
    // movabs rax, imm64 is 10 bytes: a change in bytes 8..9 must be seen.
    let mut fe = X86Frontend::from_code(&[0x48, 0xb8, 1, 2, 3, 4, 5, 6, 7, 8, 0xc3], BASE);
    let mut v = Vec::new();
    fe.step(&mut v).unwrap();
    assert_eq!(fe.gpr[0], 0x0807_0605_0403_0201);
    fe.mem.write_u8(BASE + 9, 0xee);
    fe.rip = BASE;
    fe.step(&mut v).unwrap();
    assert_eq!(fe.gpr[0], 0xee07_0605_0403_0201);
}

#[test]
fn fetch_from_unmapped_page_faults() {
    // jmp rax into a page that was never mapped.
    let mut fe = X86Frontend::from_code(&[0xff, 0xe0], BASE);
    fe.gpr[0] = 0x7000_0000;
    let mut v = Vec::new();
    fe.step(&mut v).unwrap();
    let e = fe.step(&mut v).unwrap_err();
    assert_eq!(e, SimError::MemoryFault { pc: 0x7000_0000, addr: 0x7000_0000 });
    assert_eq!(fe.pc(), 0x7000_0000);
}

#[test]
fn sse_compare_predicates() {
    let d = |x: f64| x.to_bits() as u128;
    let f = |x: f32| x.to_bits() as u128;
    let hi = 0x5555u128 << 64;
    let ones64 = u64::MAX as u128;
    // cmpltpd: [1 < 2, NaN < 0] = [true, false]
    let fe = x86(&[0x66, 0x0f, 0xc2, 0xc1, 0x01], |fe| {
        fe.xmm[0] = d(1.0) | (d(f64::NAN) << 64);
        fe.xmm[1] = d(2.0) | (d(0.0) << 64);
    });
    assert_eq!(fe.xmm[0], ones64);
    // cmpunordsd: low lane only, upper lane kept.
    let fe = x86(&[0xf2, 0x0f, 0xc2, 0xc1, 0x03], |fe| {
        fe.xmm[0] = hi | d(1.0);
        fe.xmm[1] = d(f64::NAN);
    });
    assert_eq!(fe.xmm[0], hi | ones64);
    // cmpneqss is true for unordered operands.
    let fe = x86(&[0xf3, 0x0f, 0xc2, 0xc1, 0x04], |fe| {
        fe.xmm[0] = hi | f(1.0);
        fe.xmm[1] = f(f32::NAN);
    });
    assert_eq!(fe.xmm[0], hi | 0xffff_ffff);
    // cmpnleps: !(x <= y) per lane.
    let fe = x86(&[0x0f, 0xc2, 0xc1, 0x06], |fe| {
        fe.xmm[0] = f(3.0) | (f(1.0) << 32) | (f(f32::NAN) << 64) | (f(2.0) << 96);
        fe.xmm[1] = f(2.0) | (f(1.0) << 32) | (f(0.0) << 64) | (f(5.0) << 96);
    });
    assert_eq!(fe.xmm[0], 0xffff_ffff | (0xffff_ffff << 64));
    // cmpeqsd with a memory operand.
    let fe = x86(&[0xf2, 0x0f, 0xc2, 0x03, 0x00], |fe| {
        fe.xmm[0] = hi | d(2.0);
        fe.gpr[3] = DATA;
        fe.mem.write_u64(DATA, 2.0f64.to_bits());
    });
    assert_eq!(fe.xmm[0], hi | ones64);
    // Predicates above 7 are AVX-only.
    let e = x86_err(&[0xf2, 0x0f, 0xc2, 0xc1, 0x08], |_| {});
    assert!(matches!(e, SimError::IllegalInstruction { .. }), "{e}");
}

#[test]
fn pinsrw_pextrw_and_nontemporal_stores() {
    let mut fe = x86(
        &[
            0x66, 0x0f, 0xc4, 0xc0, 0x03, // pinsrw xmm0, eax, 3
            0x66, 0x0f, 0xc4, 0x03, 0x07, // pinsrw xmm0, word [rbx], 7
            0x66, 0x0f, 0xc5, 0xc8, 0x03, // pextrw ecx, xmm0, 3
            0x66, 0x0f, 0xe7, 0x43, 0x10, // movntdq [rbx+16], xmm0
            0x48, 0x0f, 0xc3, 0x4b, 0x20, // movnti [rbx+32], rcx
        ],
        |fe| {
            fe.gpr[0] = 0x1_beef;
            fe.gpr[1] = u64::MAX;
            fe.gpr[3] = DATA;
            fe.mem.write_u64(DATA, 0x1234);
        },
    );
    let want = (0xbeefu128 << 48) | (0x1234u128 << 112);
    assert_eq!(fe.xmm[0], want);
    assert_eq!(fe.gpr[1], 0xbeef);
    assert_eq!(fe.mem.read_u64(DATA + 16) as u128 | ((fe.mem.read_u64(DATA + 24) as u128) << 64), want);
    assert_eq!(fe.mem.read_u64(DATA + 32), 0xbeef);
    // Approximate reciprocals are model-specific: reported, not guessed.
    let e = x86_err(&[0xf3, 0x0f, 0x52, 0xc0], |_| {});
    assert!(matches!(e, SimError::Unsupported { .. }), "{e}");
}

#[test]
fn cmpxchg16b_and_cmpxchg8b() {
    let code = [0xf0, 0x48, 0x0f, 0xc7, 0x0b]; // lock cmpxchg16b [rbx]
    let setup = |eq: bool| {
        move |fe: &mut X86Frontend| {
            fe.gpr[0] = 0xa;
            fe.gpr[2] = if eq { 0xb } else { 0xc };
            fe.gpr[3] = DATA; // rbx is both the address and the new low half
            fe.gpr[1] = 0x11;
            fe.mem.write_u64(DATA, 0xa);
            fe.mem.write_u64(DATA + 8, 0xb);
        }
    };
    // Success: memory = rcx:rbx, ZF=1.
    let (mut fe, per) = x86_uops(&code, setup(true));
    assert_eq!((fe.mem.read_u64(DATA), fe.mem.read_u64(DATA + 8)), (DATA, 0x11));
    assert_eq!(fe.rflags & ZF, ZF);
    let classes: Vec<OpClass> = per[0].iter().map(|u| u.class).collect();
    assert_eq!(classes, [OpClass::IntAlu, OpClass::IntAlu, OpClass::Atomic, OpClass::IntAlu]);
    let at = per[0][2];
    assert_eq!(at.mem, Some(MemInfo { addr: DATA, size: 16 }));
    // The atomic depends on the compare value rdx:rax and the new value rcx:rbx.
    let gathered: Vec<ArchReg> = per[0][..2].iter().flat_map(|u| u.src_iter()).collect();
    for r in [0, 1, 2, 3] {
        assert!(gathered.contains(&r), "cmpxchg16b must read {r}: {:?}", per[0]);
    }
    assert!(at.src_iter().any(|r| r == 3) && at.src_iter().any(|r| r == REG_TMP1));
    // Failure: rdx:rax = memory, ZF=0.
    let fe = x86(&code, setup(false));
    assert_eq!((fe.gpr[0], fe.gpr[2], fe.rflags & ZF), (0xa, 0xb, 0));
    // Misaligned cmpxchg16b raises #GP.
    let e = x86_err(&code, |fe| fe.gpr[3] = DATA + 8);
    assert!(format!("{e}").contains("#GP"), "{e}");
    // cmpxchg8b failure loads edx:eax (zero-extended).
    let fe = x86(&[0x0f, 0xc7, 0x0b], |fe| {
        fe.gpr[3] = DATA;
        fe.gpr[0] = u64::MAX;
        fe.gpr[2] = u64::MAX;
        fe.mem.write_u64(DATA, 0x2222_2222_1111_1111);
    });
    assert_eq!((fe.gpr[0], fe.gpr[2], fe.rflags & ZF), (0x1111_1111, 0x2222_2222, 0));
}

/// Addresses of the memory uops of one instruction.
fn mem_addrs(u: &[MicroOp]) -> Vec<u64> {
    u.iter().filter_map(|u| u.mem.map(|m| m.addr)).collect()
}

#[test]
fn memory_uops_use_the_address_before_writeback() {
    // The destination register is also an address register: the uop must carry
    // the address the instruction actually accessed, not one computed from the
    // updated register (pointer chasing, `mov rax, [rax+8]`).
    let cases: &[(&[u8], u64)] = &[
        (&[0x48, 0x8b, 0x40, 0x08], DATA + 8),        // mov rax, [rax+8]
        (&[0x0f, 0xb6, 0x40, 0x10], DATA + 16),       // movzx eax, byte [rax+16]
        (&[0x48, 0x63, 0x40, 0x18], DATA + 24),       // movsxd rax, dword [rax+24]
        (&[0x48, 0x03, 0x00], DATA),                  // add rax, [rax]
        (&[0x48, 0x0f, 0x44, 0x00], DATA),            // cmove rax, [rax]
        (&[0x48, 0x0f, 0xaf, 0x00], DATA),            // imul rax, [rax]
        (&[0x48, 0xf7, 0x20], DATA),                  // mul qword [rax]
        (&[0x48, 0x0f, 0xbc, 0x00], DATA),            // bsf rax, [rax]
        (&[0xf2, 0x48, 0x0f, 0x2c, 0x00], DATA),      // cvttsd2si rax, [rax]
        (&[0x48, 0x87, 0x04, 0x40], DATA + DATA * 2), // xchg [rax+rax*2], rax
        (&[0xf0, 0x48, 0x0f, 0xc1, 0x00], DATA),      // lock xadd [rax], rax
    ];
    for &(code, addr) in cases {
        let (_, per) = x86_uops(code, |fe| {
            fe.gpr[0] = DATA;
            fe.gpr[2] = 0;
            fe.rflags |= ZF;
            fe.mem.write_u64(DATA, 3);
            fe.mem.write_u64(DATA + 8, 0x1234_5678);
        });
        let a = mem_addrs(&per[0]);
        assert!(!a.is_empty() && a.iter().all(|&x| x == addr), "{code:02x?}: {a:x?}, expected {addr:#x}");
    }
    // push qword [rsp+8]: the load uses rsp before the decrement.
    let mut rsp0 = 0;
    let (_, per) = x86_uops(&[0xff, 0x74, 0x24, 0x08, 0x58], |fe| rsp0 = fe.gpr[4]);
    assert_eq!(mem_addrs(&per[0]), vec![rsp0 + 8, rsp0 - 8]);
}

#[test]
fn xadd_to_memory_addressed_by_its_source_register() {
    // xadd [rcx], rcx: the store goes to the original rcx, then rcx = old memory.
    let mut fe = x86(&[0x48, 0x0f, 0xc1, 0x09], |fe| {
        fe.gpr[1] = DATA;
        fe.mem.write_u64(DATA, 5);
    });
    assert_eq!(fe.mem.read_u64(DATA), DATA + 5);
    assert_eq!(fe.gpr[1], 5);
    // xadd eax, eax still ends with the sum.
    let fe = x86(&[0x0f, 0xc1, 0xc0], |fe| fe.gpr[0] = 21);
    assert_eq!(fe.gpr[0], 42);
}

#[test]
fn partial_register_writes_depend_on_the_old_register() {
    // (code, register that must be a source of the uop writing it)
    let cases: &[(&[u8], ArchReg)] = &[
        (&[0x8a, 0x03], 0),                   // mov al, [rbx]
        (&[0x8a, 0x23], 0),                   // mov ah, [rbx]
        (&[0x66, 0x8b, 0x0b], 1),             // mov cx, [rbx]
        (&[0x66, 0x8d, 0x43, 0x04], 0),       // lea ax, [rbx+4]
        (&[0x66, 0x6b, 0xc1, 0x03], 0),       // imul ax, cx, 3
        (&[0x66, 0xf3, 0x0f, 0xb8, 0x03], 0), // popcnt ax, [rbx]
        (&[0x66, 0xf7, 0xe1], 2),             // mul cx: dx is merged
        (&[0x66, 0x99], 2),                   // cwd
        (&[0xac], 0),                         // lodsb
        (&[0x30, 0xc0], 0),                   // xor al, al is not a zero idiom
        (&[0x66, 0x29, 0xc0], 0),             // sub ax, ax neither
    ];
    for &(code, r) in cases {
        let (_, per) = x86_uops(code, |fe| {
            fe.gpr[3] = DATA;
            fe.gpr[6] = DATA;
            fe.gpr[1] = 7;
        });
        let w = per[0].iter().find(|u| u.dst_iter().any(|d| d == r)).expect("writer");
        assert!(w.src_iter().any(|s| s == r), "{code:02x?}: {:?}", per[0]);
    }
    // xor eax, eax stays a dependency-breaking zero idiom.
    let (_, per) = x86_uops(&[0x31, 0xc0], |_| {});
    assert_eq!(per[0][0].src_iter().count(), 0);
}

#[test]
fn cmpxchg_uops_read_the_accumulator() {
    // lock cmpxchg [rbx+rcx*8], rdx: base, index, data and rax do not fit in
    // one uop; the address is folded first and the atomic reads rax.
    let (fe, per) = x86_uops(&[0xf0, 0x48, 0x0f, 0xb1, 0x14, 0xcb], |fe| {
        fe.gpr[3] = DATA;
        fe.gpr[1] = 1;
        fe.gpr[0] = 9;
        fe.gpr[2] = 77;
        fe.mem.write_u64(DATA + 8, 9);
    });
    assert_eq!(fe.mem.clone().read_u64(DATA + 8), 77);
    let at = per[0].iter().find(|u| u.class == OpClass::Atomic).unwrap();
    assert_eq!(at.mem, Some(MemInfo { addr: DATA + 8, size: 8 }));
    assert!(at.src_iter().any(|r| r == 0) && at.src_iter().any(|r| r == 2), "{:?}", per[0]);
    let srcs: Vec<ArchReg> = per[0].iter().flat_map(|u| u.src_iter()).collect();
    assert!(srcs.contains(&3) && srcs.contains(&1), "{:?}", per[0]);
    // Register form: the uop that may write rax also reads it (kept on success).
    let (_, per) = x86_uops(&[0x48, 0x0f, 0xb1, 0xd1], |_| {}); // cmpxchg rcx, rdx
    for u in per[0].iter().filter(|u| u.dst_iter().any(|d| d == 0)) {
        assert!(u.src_iter().any(|s| s == 0), "{:?}", per[0]);
    }
}

#[test]
fn syscall_and_cpuid_list_every_written_register() {
    let (_, per) = x86_uops(&[0x0f, 0x05], |fe| fe.gpr[0] = 39); // getpid
    let d: Vec<ArchReg> = per[0].iter().flat_map(|u| u.dst_iter()).collect();
    for r in [0, 1, 11] {
        assert!(d.contains(&r), "syscall: {:?}", per[0]);
    }
    let (_, per) = x86_uops(&[0x0f, 0xa2], |fe| fe.gpr[0] = 1);
    let d: Vec<ArchReg> = per[0].iter().flat_map(|u| u.dst_iter()).collect();
    for r in [0, 1, 2, 3] {
        assert!(d.contains(&r), "cpuid: {:?}", per[0]);
    }
}

#[test]
fn bit_test_and_zero_count_shift_dependencies() {
    // bt [rbx], rcx: the bit offset register selects the address.
    let (_, per) = x86_uops(&[0x48, 0x0f, 0xa3, 0x0b], |fe| {
        fe.gpr[3] = DATA;
        fe.gpr[1] = 200;
    });
    assert_eq!(per[0][0].mem.unwrap().addr, DATA + 24);
    assert!(per[0][0].src_iter().any(|r| r == 1), "{:?}", per[0]);
    // shl eax, 0 keeps the flags: it reads rflags.
    let (_, per) = x86_uops(&[0xc1, 0xe0, 0x00], |_| {});
    assert!(per[0][0].src_iter().any(|r| r == REG_RFLAGS));
    let (_, per) = x86_uops(&[0xc1, 0xe0, 0x01], |_| {});
    assert!(!per[0][0].src_iter().any(|r| r == REG_RFLAGS));
}

#[test]
fn cvtdq2pd_and_cvtps2pd_read_a_64_bit_operand() {
    let (fe, per) = x86_uops(&[0xf3, 0x0f, 0xe6, 0x03, 0x0f, 0x5a, 0x4b, 0x08], |fe| {
        fe.gpr[3] = DATA;
        fe.mem.write_u64(DATA, (-3i32 as u32 as u64) | (7u64 << 32));
        fe.mem.write_u64(DATA + 8, (1.5f32.to_bits() as u64) | ((-2.0f32).to_bits() as u64) << 32);
    });
    assert_eq!(fe.xmm[0], (-3.0f64).to_bits() as u128 | (7.0f64.to_bits() as u128) << 64);
    assert_eq!(fe.xmm[1], 1.5f64.to_bits() as u128 | ((-2.0f64).to_bits() as u128) << 64);
    assert_eq!(per[0][0].mem, Some(MemInfo { addr: DATA, size: 8 }));
    assert_eq!(per[1][0].mem, Some(MemInfo { addr: DATA + 8, size: 8 }));
    let i = decode::decode(&[0xf3, 0x0f, 0xe6, 0x03], BASE).unwrap();
    assert_eq!(disasm::format(&i, BASE), "cvtdq2pd xmm0, qword ptr [rbx]");
}

/// Compile C to an x86-64 relocatable object with SIMPIPE_CLANG (skipped when
/// unset, or failed when `SIMPIPE_REQUIRE_CLANG=1`).
fn compile_x86_object(src: &str, flags: &[&str]) -> Option<Vec<u8>> {
    let Ok(cc) = std::env::var("SIMPIPE_CLANG") else {
        crate::gpu::opencl::test_skip("SIMPIPE_CLANG is not set (it compiles the x86-64 test objects)");
        return None;
    };
    let parts: Vec<&str> = cc.split_whitespace().collect();
    let dir = std::env::temp_dir().join(format!("simpipe-x86-obj-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (c, o) = (dir.join("t.c"), dir.join(format!("t{}.o", flags.join("").replace('-', "_"))));
    std::fs::write(&c, src).unwrap();
    let st = std::process::Command::new(parts[0])
        .args(&parts[1..])
        .args(["-target", "x86_64-linux-musl", "-O2", "-c", "-ffreestanding", "-fno-stack-protector"])
        .args(flags)
        .arg(&c)
        .arg("-o")
        .arg(&o)
        .status()
        .expect("SIMPIPE_CLANG runs");
    assert!(st.success(), "compiling the test object failed");
    let obj = std::fs::read(&o).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    Some(obj)
}

#[test]
fn relocatable_objects_with_got_relocations_link() {
    let src = r#"
        int counter = 5;
        int table[4] = {1, 2, 3, 4};
        static long sys_exit(long c) {
            long r;
            __asm__ volatile("syscall" : "=a"(r) : "a"(60), "D"(c) : "rcx", "r11", "memory");
            return r;
        }
        int compute(int n) { int s = 0; for (int i = 0; i < n; i++) s += table[i & 3] * counter; return s; }
        void _start(void) { sys_exit(compute(10) == 115 ? 42 : 1); }
    "#;
    // -fPIC/-fPIE code reaches globals through the GOT (R_X86_64_REX_GOTPCRELX).
    for flags in [&[][..], &["-fPIC"], &["-fPIE"]] {
        let Some(obj) = compile_x86_object(src, flags) else { return };
        let mut mem = GuestMemory::new();
        let img = crate::loader::load_elf(&obj, &mut mem).unwrap_or_else(|e| panic!("{flags:?}: {e}"));
        let mut fe = X86Frontend::new(mem, &img, &["t".to_string()], &[]).unwrap();
        let mut v = Vec::new();
        while fe.step(&mut v).unwrap() {
            v.clear();
        }
        assert_eq!(fe.exit_code(), Some(42), "{flags:?}");
    }
    // Common symbols (-fcommon) are reported instead of being placed at address 0.
    let Some(obj) = compile_x86_object("int x; void _start(void) { x = 1; for (;;); }", &["-fcommon"]) else { return };
    let e = crate::loader::load_elf(&obj, &mut GuestMemory::new()).unwrap_err();
    assert!(format!("{e}").contains("common symbol"), "{e}");
}

#[test]
fn prefix_and_encoding_edge_cases() {
    // A REX prefix followed by a legacy prefix is ignored: 48 66 89 c8 = mov ax, cx.
    let fe = x86(&[0x48, 0x66, 0x89, 0xc8], |fe| {
        fe.gpr[0] = 0x1111_1111_1111_1111;
        fe.gpr[1] = 0x2222_2222_2222_3333;
    });
    assert_eq!(fe.gpr[0], 0x1111_1111_1111_3333);
    // With two REX prefixes the last one counts: 41 48 89 c8 = mov rax, rcx.
    let fe = x86(&[0x41, 0x48, 0x89, 0xc8], |fe| fe.gpr[1] = 0xabcd_0000_0000_0001);
    assert_eq!(fe.gpr[0], 0xabcd_0000_0000_0001);
    // The last segment prefix wins: 64 2e 8b 03 = mov eax, [rbx] without fs.
    let fe = x86(&[0x64, 0x2e, 0x8b, 0x03], |fe| {
        fe.fs_base = 0x1000;
        fe.gpr[3] = DATA;
        fe.mem.write_u64(DATA, 0x55);
        fe.mem.write_u64(DATA + 0x1000, 0x66);
    });
    assert_eq!(fe.gpr[0], 0x55);
    // moffs forms: mov rax, [abs64]; mov [abs64], al.
    let mut code = vec![0x48, 0xa1];
    code.extend_from_slice(&DATA.to_le_bytes());
    code.push(0xa2);
    code.extend_from_slice(&(DATA + 16).to_le_bytes());
    let (mut fe, per) = x86_uops(&code, |fe| fe.mem.write_u64(DATA, 0x0102_0304_0506_0708));
    assert_eq!(fe.gpr[0], 0x0102_0304_0506_0708);
    assert_eq!(fe.mem.read_u64(DATA + 16), 0x08);
    assert_eq!(per[0][0].mem, Some(MemInfo { addr: DATA, size: 8 }));
    assert_eq!(decode::decode(&code, BASE).unwrap().len, 10);
    // Illegal or unmodelled encodings fail instead of executing as something else.
    for (code, illegal) in [
        (&[0x8f, 0xc8][..], true),         // XOP escape, not pop
        (&[0x0f, 0x17, 0xc1], true),       // movhps with a register destination
        (&[0x66, 0x0f, 0x16, 0xc1], true), // movhpd xmm, xmm
        (&[0x66, 0x0f, 0xc3, 0x03], true), // movnti has no 16-bit form
        (&[0x66, 0x50], false),            // push ax
        (&[0x66, 0x6a, 0x01], false),      // push imm16
        (&[0x66, 0x9c], false),            // pushf (16-bit)
    ] {
        let e = x86_err(code, |fe| fe.gpr[3] = DATA);
        let ok = if illegal {
            matches!(e, SimError::IllegalInstruction { .. })
        } else {
            matches!(e, SimError::Unsupported { .. })
        };
        assert!(ok, "{code:02x?}: {e}");
    }
    // movlhps (0F 16 with a register source) is still valid.
    let fe = x86(&[0x0f, 0x16, 0xc1], |fe| {
        fe.xmm[0] = 1;
        fe.xmm[1] = 2;
    });
    assert_eq!(fe.xmm[0], 1 | 2 << 64);
}

#[test]
fn disassembly_of_less_common_forms() {
    let f = |code: &[u8]| disasm::format(&decode::decode(code, BASE).unwrap(), BASE);
    assert_eq!(f(&[0x63, 0xc1]), "movsxd eax, ecx");
    assert_eq!(f(&[0x48, 0x63, 0xc1]), "movsxd rax, ecx");
    assert_eq!(f(&[0x67, 0x8b, 0x04, 0x8b]), "mov eax, dword ptr [ebx+ecx*4]");
    assert_eq!(f(&[0x66, 0x0f, 0xc4, 0xc0, 0x01]), "pinsrw xmm0, eax, 0x1");
    assert_eq!(f(&[0x66, 0x0f, 0xc4, 0x03, 0x01]), "pinsrw xmm0, word ptr [rbx], 0x1");
}

// ----- randomized differential tests against an SDM reference model ------------
//
// Each case runs one register-form instruction with random operands and random
// input flags and compares the destination registers and the *defined* flags
// with an independent model written from the SDM pseudocode. Flags the SDM
// leaves unaffected must keep their input value; undefined flags are ignored.

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let x = self.0;
        (x ^ (x >> 29)).wrapping_mul(0xbf58476d1ce4e5b9) ^ (x >> 32)
    }
    /// Operand biased toward edge values.
    fn operand(&mut self) -> u64 {
        match self.next() % 8 {
            0 => [0, 1, 2, 0x7f, 0x80, 0xff, 0x7fff, 0x8000, 0xffff][(self.next() % 9) as usize],
            1 => {
                [0x7fff_ffff, 0x8000_0000, 0xffff_ffff, i64::MAX as u64, 1 << 63, u64::MAX][(self.next() % 6) as usize]
            }
            2 => self.next() % 70,
            3 => self.next().wrapping_neg() % 70,
            _ => self.next(),
        }
    }
}

/// Write `v` to a register of `size` bytes holding `old` (8/16-bit merge, 32-bit zero-extend).
fn ref_write(old: u64, size: u8, v: u64) -> u64 {
    match size {
        1 => (old & !0xff) | (v & 0xff),
        2 => (old & !0xffff) | (v & 0xffff),
        4 => v & 0xffff_ffff,
        _ => v,
    }
}

fn ref_szp(r: u64, size: u8) -> u64 {
    let bits = size as u32 * 8;
    let m = if bits == 64 { u64::MAX } else { (1 << bits) - 1 };
    let r = r & m;
    let mut f = 0;
    if r == 0 {
        f |= ZF;
    }
    if (r >> (bits - 1)) & 1 == 1 {
        f |= SF;
    }
    if (r & 0xff).count_ones().is_multiple_of(2) {
        f |= PF;
    }
    f
}

/// Reference state: rax, rcx, rdx and rflags.
#[derive(Clone, Copy, Debug, PartialEq)]
struct St {
    a: u64,
    c: u64,
    d: u64,
    f: u64,
}

/// Outcome of the reference model: new state, mask of flags the SDM defines
/// (and the instruction writes), mask of flags it leaves unaffected, and
/// which registers have a defined result.
struct Want {
    st: St,
    defined: u64,
    kept: u64,
    check_a: bool,
    check_c: bool,
    check_d: bool,
    fault: bool,
}

impl Want {
    fn new(st: St) -> Self {
        Want { st, defined: 0, kept: ALL_FLAGS, check_a: true, check_c: true, check_d: true, fault: false }
    }
    fn flags(mut self, defined: u64, value: u64, undefined: u64) -> Self {
        self.st.f = (self.st.f & !defined) | (value & defined);
        self.defined = defined;
        self.kept = ALL_FLAGS & !defined & !undefined;
        self
    }
}

#[derive(Clone, Copy, Debug)]
enum RefOp {
    Alu(u8),
    AluImm8(u8),
    Test,
    Inc,
    Dec,
    Neg,
    Not,
    ShiftCl(u8),
    ShiftImm(u8),
    ShldCl,
    ShrdCl,
    Mul,
    Imul1,
    Div,
    Idiv,
    Imul2,
    Imul3,
    Bt(u8),
    BtImm(u8),
    Bsf,
    Bsr,
    Tzcnt,
    Lzcnt,
    Popcnt,
    Xadd,
    Cmpxchg,
    Xchg,
    Cmov(u8),
    Setcc(u8),
    Cbw,
    Cwd,
    Bswap,
}

/// Encode `op` at `size` with rax as destination and rcx (or rdx) as source.
/// Returns the code and the immediate it embeds (if any).
fn ref_encode(op: RefOp, size: u8, imm: u8, mem: bool) -> Vec<u8> {
    let mut c = Vec::new();
    // ModRM with rm = rax, or rm = [rbx] for the memory form.
    let rm = |x: u8| if mem { x & 0x38 | 3 } else { x };
    if size == 2 {
        c.push(0x66);
    }
    let mand_f3 = matches!(op, RefOp::Tzcnt | RefOp::Lzcnt | RefOp::Popcnt);
    if mand_f3 {
        c.push(0xf3);
    }
    if size == 8 {
        c.push(0x48);
    }
    let w = (size != 1) as u8;
    match op {
        RefOp::Alu(k) => c.extend([(k << 3) | w, rm(0xc8)]),
        RefOp::AluImm8(k) => c.extend([if size == 1 { 0x80 } else { 0x83 }, rm(0xc0 | (k << 3)), imm]),
        RefOp::Test => c.extend([0x84 | w, rm(0xc8)]),
        RefOp::Inc => c.extend([0xfe | w, rm(0xc0)]),
        RefOp::Dec => c.extend([0xfe | w, rm(0xc8)]),
        RefOp::Neg => c.extend([0xf6 | w, rm(0xd8)]),
        RefOp::Not => c.extend([0xf6 | w, rm(0xd0)]),
        RefOp::ShiftCl(k) => c.extend([0xd2 | w, rm(0xc0 | (k << 3))]),
        RefOp::ShiftImm(k) => c.extend([0xc0 | w, rm(0xc0 | (k << 3)), imm]),
        RefOp::ShldCl => c.extend([0x0f, 0xa5, rm(0xd0)]),
        RefOp::ShrdCl => c.extend([0x0f, 0xad, rm(0xd0)]),
        RefOp::Mul => c.extend([0xf6 | w, 0xe1]),
        RefOp::Imul1 => c.extend([0xf6 | w, 0xe9]),
        RefOp::Div => c.extend([0xf6 | w, 0xf1]),
        RefOp::Idiv => c.extend([0xf6 | w, 0xf9]),
        RefOp::Imul2 => c.extend([0x0f, 0xaf, 0xc1]),
        RefOp::Imul3 => c.extend([0x6b, 0xc1, imm]),
        RefOp::Bt(k) => c.extend([0x0f, 0xa3 | (k << 3), 0xc8]),
        RefOp::BtImm(k) => c.extend([0x0f, 0xba, rm(0xe0 | (k << 3)), imm]),
        RefOp::Bsf | RefOp::Tzcnt => c.extend([0x0f, 0xbc, 0xc1]),
        RefOp::Bsr | RefOp::Lzcnt => c.extend([0x0f, 0xbd, 0xc1]),
        RefOp::Popcnt => c.extend([0x0f, 0xb8, 0xc1]),
        RefOp::Xadd => c.extend([0x0f, 0xc0 | w, rm(0xc8)]),
        RefOp::Cmpxchg => c.extend([0x0f, 0xb0 | w, 0xca]),
        RefOp::Xchg => c.extend([0x86 | w, rm(0xc8)]),
        RefOp::Cmov(cc) => c.extend([0x0f, 0x40 | cc, 0xc1]),
        RefOp::Setcc(cc) => c.extend([0x0f, 0x90 | cc, rm(0xc0)]),
        RefOp::Cbw => c.push(0x98),
        RefOp::Cwd => c.push(0x99),
        RefOp::Bswap => c.extend([0x0f, 0xc8]),
    }
    c
}

/// Ops whose ModRM r/m operand is the rax destination (so a memory form exists).
fn ref_has_mem_form(op: RefOp) -> bool {
    matches!(
        op,
        RefOp::Alu(_)
            | RefOp::AluImm8(_)
            | RefOp::Test
            | RefOp::Inc
            | RefOp::Dec
            | RefOp::Neg
            | RefOp::Not
            | RefOp::ShiftCl(_)
            | RefOp::ShiftImm(_)
            | RefOp::ShldCl
            | RefOp::ShrdCl
            | RefOp::BtImm(_)
            | RefOp::Xadd
            | RefOp::Xchg
            | RefOp::Setcc(_)
    )
}

fn ref_cond(f: u64, cc: u8) -> bool {
    let (cf, zf, sf, of, pf) = (f & CF != 0, f & ZF != 0, f & SF != 0, f & OF != 0, f & PF != 0);
    let t = match cc >> 1 {
        0 => of,
        1 => cf,
        2 => zf,
        3 => cf | zf,
        4 => sf,
        5 => pf,
        6 => sf ^ of,
        _ => zf | (sf ^ of),
    };
    t ^ (cc & 1 == 1)
}

/// The SDM reference model.
fn ref_model(op: RefOp, size: u8, imm: u8, s: St) -> Want {
    let bits = size as u32 * 8;
    let m: u64 = if bits == 64 { u64::MAX } else { (1 << bits) - 1 };
    let msb = |v: u64| (v >> (bits - 1)) & 1;
    let sx = |v: u64| -> i128 { (((v & m) as i128) << (128 - bits)) >> (128 - bits) };
    let (a, c, d) = (s.a & m, s.c & m, s.d & m);
    let cin = s.f & CF;
    let mut w = Want::new(s);
    let b2f = |b: u64, flag: u64| if b != 0 { flag } else { 0 };
    // add/sub with full flags.
    let addf = |x: u64, y: u64, ci: u64| -> (u64, u64) {
        let full = x as u128 + y as u128 + ci as u128;
        let r = full as u64 & m;
        let cf = b2f(((full >> bits) & 1) as u64, CF);
        let of = b2f(msb(!(x ^ y) & (x ^ r)), OF);
        let af = b2f(((x ^ y ^ r) >> 4) & 1, AF);
        (r, cf | of | af | ref_szp(r, size))
    };
    let subf = |x: u64, y: u64, bi: u64| -> (u64, u64) {
        let r = x.wrapping_sub(y).wrapping_sub(bi) & m;
        let cf = b2f(((x as u128) < y as u128 + bi as u128) as u64, CF);
        let of = b2f(msb((x ^ y) & (x ^ r)), OF);
        let af = b2f(((x ^ y ^ r) >> 4) & 1, AF);
        (r, cf | of | af | ref_szp(r, size))
    };
    match op {
        RefOp::Alu(k) | RefOp::AluImm8(k) => {
            let y = if matches!(op, RefOp::AluImm8(_)) { (imm as i8 as i64 as u64) & m } else { c };
            let (r, f, und) = match k {
                0 => (addf(a, y, 0).0, addf(a, y, 0).1, 0),
                2 => (addf(a, y, cin).0, addf(a, y, cin).1, 0),
                3 => (subf(a, y, cin).0, subf(a, y, cin).1, 0),
                5 | 7 => (subf(a, y, 0).0, subf(a, y, 0).1, 0),
                1 => (a | y, ref_szp(a | y, size), AF),
                4 => (a & y, ref_szp(a & y, size), AF),
                _ => (a ^ y, ref_szp(a ^ y, size), AF),
            };
            if k != 7 {
                w.st.a = ref_write(s.a, size, r);
            }
            w = w.flags(ALL_FLAGS & !und, f, und);
        }
        RefOp::Test => w = w.flags(ALL_FLAGS & !AF, ref_szp(a & c, size), AF),
        RefOp::Inc | RefOp::Dec => {
            let (r, f) = if matches!(op, RefOp::Inc) { addf(a, 1, 0) } else { subf(a, 1, 0) };
            w.st.a = ref_write(s.a, size, r);
            w = w.flags(ALL_FLAGS & !CF, f, 0);
        }
        RefOp::Neg => {
            let (r, f) = subf(0, a, 0);
            w.st.a = ref_write(s.a, size, r);
            w = w.flags(ALL_FLAGS, f, 0);
        }
        RefOp::Not => w.st.a = ref_write(s.a, size, !a),
        RefOp::ShiftCl(k) | RefOp::ShiftImm(k) => {
            let raw = if matches!(op, RefOp::ShiftImm(_)) { imm as u64 } else { s.c & 0xff };
            let count = (raw & if size == 8 { 0x3f } else { 0x1f }) as u32;
            if count == 0 {
                // Operand and flags unchanged (a 32-bit register is still zero-extended).
                w.st.a = ref_write(s.a, size, a);
                return w;
            }
            let mut r = a;
            let mut f = s.f;
            match k {
                0 | 1 => {
                    let t = count % bits;
                    for _ in 0..t {
                        r = if k == 0 { ((r << 1) | msb(r)) & m } else { (r >> 1) | (r & 1) << (bits - 1) };
                    }
                    let cf = if k == 0 { r & 1 } else { msb(r) };
                    let of = if k == 0 { msb(r) ^ cf } else { msb(r) ^ ((r >> (bits - 2)) & 1) };
                    f = (f & !(CF | OF)) | b2f(cf, CF) | b2f(of, OF);
                    w.st.a = ref_write(s.a, size, r);
                    let und = if count == 1 { 0 } else { OF };
                    w = w.flags((CF | OF) & !und, f, und);
                }
                2 | 3 => {
                    let t = match size {
                        1 => count % 9,
                        2 => count % 17,
                        _ => count,
                    };
                    let mut cf = cin;
                    let of_rcr = msb(r) ^ cf;
                    for _ in 0..t {
                        if k == 2 {
                            let out = msb(r);
                            r = ((r << 1) | cf) & m;
                            cf = out;
                        } else {
                            let out = r & 1;
                            r = (r >> 1) | (cf << (bits - 1));
                            cf = out;
                        }
                    }
                    let of = if k == 2 { msb(r) ^ cf } else { of_rcr };
                    f = (f & !(CF | OF)) | b2f(cf, CF) | b2f(of, OF);
                    w.st.a = ref_write(s.a, size, r);
                    let und = if count == 1 { 0 } else { OF };
                    w = w.flags((CF | OF) & !und, f, und);
                }
                _ => {
                    // shl/sal (4, 6), shr (5), sar (7)
                    let (res, cf) = match k {
                        5 => {
                            let res = if count >= bits { 0 } else { a >> count };
                            (res, if count > bits { 0 } else { (a >> (count - 1)) & 1 })
                        }
                        7 => {
                            let v = sx(a);
                            ((v >> count.min(127)) as u64 & m, ((v >> (count - 1).min(127)) & 1) as u64)
                        }
                        _ => {
                            let res = if count >= bits { 0 } else { (a << count) & m };
                            (res, if count > bits { 0 } else { (a >> (bits - count)) & 1 })
                        }
                    };
                    let of = match k {
                        5 => msb(a),
                        7 => 0,
                        _ => msb(res) ^ cf,
                    };
                    w.st.a = ref_write(s.a, size, res);
                    let mut und = AF;
                    if count != 1 {
                        und |= OF;
                    }
                    if count >= bits {
                        und |= CF;
                    }
                    w = w.flags(ALL_FLAGS & !und, b2f(cf, CF) | b2f(of, OF) | ref_szp(res, size), und);
                }
            }
        }
        RefOp::ShldCl | RefOp::ShrdCl => {
            let count = ((s.c & 0xff) & if size == 8 { 0x3f } else { 0x1f }) as u32;
            if count == 0 {
                w.st.a = ref_write(s.a, size, a);
                return w;
            }
            if count > bits {
                // 16-bit operand with count > 16: result and flags undefined.
                w.check_a = false;
                return w.flags(0, 0, ALL_FLAGS);
            }
            let (r, cf) = if matches!(op, RefOp::ShldCl) {
                let mut r = a;
                let mut cf = 0;
                for i in 0..count {
                    cf = msb(r);
                    r = ((r << 1) | ((d >> (bits - 1 - i)) & 1)) & m;
                }
                (r, cf)
            } else {
                let mut r = a;
                let mut cf = 0;
                for i in 0..count {
                    cf = r & 1;
                    r = (r >> 1) | (((d >> i) & 1) << (bits - 1));
                }
                (r, cf)
            };
            w.st.a = ref_write(s.a, size, r);
            let mut und = AF;
            if count != 1 {
                und |= OF;
            }
            w = w.flags(ALL_FLAGS & !und, b2f(cf, CF) | b2f(msb(r) ^ msb(a), OF) | ref_szp(r, size), und);
        }
        RefOp::Mul | RefOp::Imul1 => {
            let (lo, hi, ovf) = if matches!(op, RefOp::Mul) {
                let p = a as u128 * c as u128;
                (p as u64 & m, (p >> bits) as u64 & m, (p >> bits) != 0)
            } else {
                let p = sx(a) * sx(c);
                (p as u64 & m, (p >> bits) as u64 & m, p != sx(p as u64))
            };
            if size == 1 {
                w.st.a = ref_write(s.a, 2, lo | hi << 8);
            } else {
                w.st.a = ref_write(s.a, size, lo);
                w.st.d = ref_write(s.d, size, hi);
            }
            w = w.flags(CF | OF, if ovf { CF | OF } else { 0 }, SF | ZF | AF | PF);
        }
        RefOp::Div | RefOp::Idiv => {
            let (nlo, nhi) = if size == 1 { (s.a & 0xff, (s.a >> 8) & 0xff) } else { (a, d) };
            let n = (nhi as u128) << bits | nlo as u128;
            let fault = if matches!(op, RefOp::Div) {
                if c == 0 || n / c as u128 > m as u128 {
                    true
                } else {
                    let (q, r) = ((n / c as u128) as u64, (n % c as u128) as u64);
                    if size == 1 {
                        w.st.a = ref_write(s.a, 2, q | r << 8);
                    } else {
                        w.st.a = ref_write(s.a, size, q);
                        w.st.d = ref_write(s.d, size, r);
                    }
                    false
                }
            } else {
                let nn = ((n as i128) << (128 - 2 * bits)) >> (128 - 2 * bits);
                let dv = sx(c);
                if dv == 0 {
                    true
                } else {
                    // |n| < 2^127 here except for the 64-bit case n = -2^127.
                    match nn.checked_div(dv) {
                        Some(q) if q >= -(1i128 << (bits - 1)) && q < (1i128 << (bits - 1)) => {
                            let r = nn - q * dv;
                            let (q, r) = (q as u64 & m, r as u64 & m);
                            if size == 1 {
                                w.st.a = ref_write(s.a, 2, q | r << 8);
                            } else {
                                w.st.a = ref_write(s.a, size, q);
                                w.st.d = ref_write(s.d, size, r);
                            }
                            false
                        }
                        _ => true,
                    }
                }
            };
            w.fault = fault;
            w = w.flags(0, 0, ALL_FLAGS);
        }
        RefOp::Imul2 | RefOp::Imul3 => {
            let y = if matches!(op, RefOp::Imul3) { imm as i8 as i128 } else { sx(c) };
            let x = if matches!(op, RefOp::Imul3) { sx(c) } else { sx(a) };
            let p = x * y;
            w.st.a = ref_write(s.a, size, p as u64 & m);
            let ovf = p != sx(p as u64);
            w = w.flags(CF | OF, if ovf { CF | OF } else { 0 }, SF | ZF | AF | PF);
        }
        RefOp::Bt(k) | RefOp::BtImm(k) => {
            let off = if matches!(op, RefOp::BtImm(_)) { imm as u64 } else { c };
            let bit = off % bits as u64;
            let cf = (a >> bit) & 1;
            let r = match k {
                1 => a | 1 << bit,
                2 => a & !(1 << bit),
                3 => a ^ 1 << bit,
                _ => a,
            };
            w.st.a = if k == 0 { s.a } else { ref_write(s.a, size, r) };
            w = w.flags(CF, b2f(cf, CF), OF | SF | AF | PF);
        }
        RefOp::Bsf | RefOp::Bsr => {
            if c == 0 {
                // Destination undefined (unchanged on current processors).
                w.check_a = false;
                w = w.flags(ZF, ZF, CF | OF | SF | AF | PF);
            } else {
                let r = if matches!(op, RefOp::Bsf) { c.trailing_zeros() } else { 63 - c.leading_zeros() };
                w.st.a = ref_write(s.a, size, r as u64);
                w = w.flags(ZF, 0, CF | OF | SF | AF | PF);
            }
        }
        RefOp::Tzcnt | RefOp::Lzcnt => {
            let mut r = 0u64;
            if matches!(op, RefOp::Tzcnt) {
                while r < bits as u64 && (c >> r) & 1 == 0 {
                    r += 1;
                }
            } else {
                while r < bits as u64 && (c >> (bits as u64 - 1 - r)) & 1 == 0 {
                    r += 1;
                }
            }
            w.st.a = ref_write(s.a, size, r);
            w = w.flags(CF | ZF, b2f((c == 0) as u64, CF) | b2f((r == 0) as u64, ZF), OF | SF | AF | PF);
        }
        RefOp::Popcnt => {
            w.st.a = ref_write(s.a, size, c.count_ones() as u64);
            w = w.flags(ALL_FLAGS, b2f((c == 0) as u64, ZF), 0);
        }
        RefOp::Xadd => {
            let (r, f) = addf(a, c, 0);
            w.st.c = ref_write(s.c, size, a);
            w.st.a = ref_write(s.a, size, r);
            w = w.flags(ALL_FLAGS, f, 0);
        }
        RefOp::Cmpxchg => {
            // cmpxchg dl/dx/edx/rdx, cl/cx/ecx/rcx with the accumulator al/ax/eax/rax.
            let (_, f) = subf(a, d, 0);
            if a == d {
                w.st.d = ref_write(s.d, size, c);
            } else {
                // A register destination is not written when the compare fails.
                w.st.a = ref_write(s.a, size, d);
            }
            w = w.flags(ALL_FLAGS, f, 0);
        }
        RefOp::Xchg => {
            w.st.a = ref_write(s.a, size, c);
            w.st.c = ref_write(s.c, size, a);
        }
        RefOp::Cmov(cc) => {
            // A 32-bit cmov writes (zero-extends) its destination even when the condition is false.
            w.st.a = ref_write(s.a, size, if ref_cond(s.f, cc) { c } else { a });
        }
        RefOp::Setcc(cc) => w.st.a = ref_write(s.a, 1, ref_cond(s.f, cc) as u64),
        RefOp::Cbw => {
            let half = size / 2;
            let hm = (1u64 << (half as u32 * 8)) - 1;
            let v = (((s.a & hm) as i128) << (128 - half as u32 * 8)) >> (128 - half as u32 * 8);
            w.st.a = ref_write(s.a, size, v as u64);
        }
        RefOp::Cwd => w.st.d = ref_write(s.d, size, if msb(a) == 1 { u64::MAX } else { 0 }),
        RefOp::Bswap => {
            let r = if size == 8 { a.swap_bytes() } else { (a as u32).swap_bytes() as u64 };
            w.st.a = ref_write(s.a, size, r);
        }
    }
    w
}

fn ref_ops() -> Vec<(RefOp, &'static [u8])> {
    let all: &'static [u8] = &[1, 2, 4, 8];
    let wide: &'static [u8] = &[2, 4, 8];
    let mut v = Vec::new();
    for k in 0..8 {
        v.push((RefOp::Alu(k), all));
        v.push((RefOp::AluImm8(k), all));
        v.push((RefOp::ShiftCl(k), all));
        v.push((RefOp::ShiftImm(k), all));
    }
    for k in 0..4 {
        v.push((RefOp::Bt(k), wide));
        v.push((RefOp::BtImm(4 + k), wide));
    }
    for cc in 0..16 {
        v.push((RefOp::Cmov(cc), wide));
        v.push((RefOp::Setcc(cc), &[1u8][..]));
    }
    v.extend([
        (RefOp::Test, all),
        (RefOp::Inc, all),
        (RefOp::Dec, all),
        (RefOp::Neg, all),
        (RefOp::Not, all),
        (RefOp::ShldCl, wide),
        (RefOp::ShrdCl, wide),
        (RefOp::Mul, all),
        (RefOp::Imul1, all),
        (RefOp::Div, all),
        (RefOp::Idiv, all),
        (RefOp::Imul2, wide),
        (RefOp::Imul3, wide),
        (RefOp::Bsf, wide),
        (RefOp::Bsr, wide),
        (RefOp::Tzcnt, wide),
        (RefOp::Lzcnt, wide),
        (RefOp::Popcnt, wide),
        (RefOp::Xadd, all),
        (RefOp::Cmpxchg, all),
        (RefOp::Xchg, all),
        (RefOp::Cbw, wide),
        (RefOp::Cwd, wide),
        (RefOp::Bswap, &[4u8, 8][..]),
    ]);
    v
}

#[test]
fn fuzz_integer_ops_against_sdm_model() {
    let mut rng = Lcg(0x5eed_1234_abcd_0001);
    let mut cases = 0usize;
    for (op, sizes) in ref_ops() {
        for &size in sizes {
            // BtImm encodes its sub-opcode as 4..7; the model wants 0..3.
            let op = match op {
                RefOp::BtImm(k) if k >= 4 => RefOp::BtImm(k - 4),
                o => o,
            };
            let enc_op = match op {
                RefOp::BtImm(k) => RefOp::BtImm(k + 4),
                o => o,
            };
            for n in 0..400 {
                let imm = rng.next() as u8;
                let mem = ref_has_mem_form(op) && n % 2 == 1;
                let code = ref_encode(enc_op, size, imm, mem);
                // Mostly small counts for the shift family, random otherwise.
                let mut st =
                    St { a: rng.operand(), c: rng.operand(), d: rng.operand(), f: 0x202 | (rng.next() & ALL_FLAGS) };
                if matches!(op, RefOp::ShiftCl(_) | RefOp::ShldCl | RefOp::ShrdCl) && rng.next().is_multiple_of(2) {
                    st.c = rng.next() % 72;
                }
                if matches!(op, RefOp::Cmpxchg) && rng.next().is_multiple_of(2) {
                    st.d = st.a;
                }
                if matches!(op, RefOp::Div | RefOp::Idiv) && !rng.next().is_multiple_of(4) {
                    // Mostly non-faulting dividends.
                    st.d = if rng.next().is_multiple_of(2) { 0 } else { u64::MAX };
                    if size == 1 {
                        st.a &= !0xff00;
                    }
                }
                let want = ref_model(op, size, imm, st);
                let mut fe = X86Frontend::from_code(&code, BASE);
                fe.gpr[0] = st.a;
                fe.gpr[1] = st.c;
                fe.gpr[2] = st.d;
                fe.rflags = st.f;
                // Memory form: the destination lives in the qword at DATA, rax holds a canary.
                let canary = 0x0bad_cafe_dead_beef;
                if mem {
                    fe.gpr[3] = DATA;
                    fe.mem.write_u64(DATA, st.a);
                    fe.gpr[0] = canary;
                }
                let mut uops = Vec::new();
                let res = fe.step(&mut uops);
                if mem {
                    let v = fe.mem.read_u64(DATA);
                    // Memory writes are exactly `size` bytes: no 32-bit zero extension.
                    let m = if size == 8 { u64::MAX } else { (1u64 << (size * 8)) - 1 };
                    let want_mem = (st.a & !m) | (want.st.a & m);
                    if want.check_a {
                        assert_eq!(v, want_mem, "{op:?} size {size} code {code:02x?}: memory");
                    }
                    assert_eq!(fe.gpr[0], canary, "{op:?} size {size} code {code:02x?}: rax must be untouched");
                    fe.gpr[0] = want.st.a;
                    assert!(uops.iter().any(|u| u.mem.is_some_and(|mi| mi.addr == DATA && mi.size == size)));
                    let writes = !matches!(op, RefOp::Test | RefOp::BtImm(0) | RefOp::Alu(7) | RefOp::AluImm8(7));
                    let stores = uops.iter().filter(|u| u.is_store()).count();
                    assert_eq!(stores, writes as usize, "{op:?} {code:02x?}: store uops {uops:?}");
                }
                let ctx = format!(
                    "{op:?} size {size} mem {mem} code {code:02x?} a={:#x} c={:#x} d={:#x} f={:#x}",
                    st.a, st.c, st.d, st.f
                );
                if want.fault {
                    assert!(res.is_err(), "{ctx}: expected #DE");
                    continue;
                }
                res.unwrap_or_else(|e| panic!("{ctx}: {e}"));
                assert_eq!(fe.rip, BASE + code.len() as u64, "{ctx}: rip");
                if want.check_a {
                    assert_eq!(fe.gpr[0], want.st.a, "{ctx}: rax");
                }
                if want.check_c {
                    assert_eq!(fe.gpr[1], want.st.c, "{ctx}: rcx");
                }
                if want.check_d {
                    assert_eq!(fe.gpr[2], want.st.d, "{ctx}: rdx");
                }
                assert_eq!(fe.rflags & want.defined, want.st.f & want.defined, "{ctx}: defined flags");
                assert_eq!(fe.rflags & want.kept, st.f & want.kept, "{ctx}: unaffected flags");
                assert!(uops.last().is_some_and(|u| u.last_uop), "{ctx}: last_uop");
                assert!(uops.iter().all(|u| u.pc == BASE), "{ctx}: uop pc");
                cases += 1;
            }
        }
    }
    eprintln!("{cases} randomized integer cases");
}

/// Lanes of `v` as signed or unsigned integers of `bits`.
fn lanes(v: u128, bits: u32, signed: bool) -> Vec<i128> {
    (0..128 / bits)
        .map(|k| {
            let x = (v >> (k * bits)) & ((1u128 << bits) - 1);
            if signed {
                ((x as i128) << (128 - bits)) >> (128 - bits)
            } else {
                x as i128
            }
        })
        .collect()
}

fn pack_lanes(l: &[i128], bits: u32) -> u128 {
    l.iter().enumerate().fold(0u128, |acc, (k, &x)| acc | (((x as u128) & ((1u128 << bits) - 1)) << (k as u32 * bits)))
}

/// SDM reference for `66 0F op xmm0, xmm1` packed-integer instructions.
fn ref_sse_int(op: u8, a: u128, b: u128) -> Option<u128> {
    let bin = |bits: u32, signed: bool, f: &dyn Fn(i128, i128) -> i128| -> u128 {
        let (x, y) = (lanes(a, bits, signed), lanes(b, bits, signed));
        pack_lanes(&x.iter().zip(&y).map(|(&p, &q)| f(p, q)).collect::<Vec<_>>(), bits)
    };
    let sat = |v: i128, lo: i128, hi: i128| v.clamp(lo, hi);
    let shift_count = b as u64;
    let shl = |bits: u32, kind: u8| -> u128 {
        let x = lanes(a, bits, kind == 1);
        let r: Vec<i128> = x
            .iter()
            .map(|&v| match kind {
                0 => {
                    if shift_count >= bits as u64 {
                        0
                    } else {
                        v >> shift_count
                    }
                }
                1 => v >> shift_count.min(bits as u64 - 1),
                _ => {
                    if shift_count >= bits as u64 {
                        0
                    } else {
                        v << shift_count
                    }
                }
            })
            .collect();
        pack_lanes(&r, bits)
    };
    Some(match op {
        0xfc => bin(8, false, &|x, y| x + y),
        0xfd => bin(16, false, &|x, y| x + y),
        0xfe => bin(32, false, &|x, y| x + y),
        0xd4 => bin(64, false, &|x, y| x + y),
        0xf8 => bin(8, false, &|x, y| x - y),
        0xf9 => bin(16, false, &|x, y| x - y),
        0xfa => bin(32, false, &|x, y| x - y),
        0xfb => bin(64, false, &|x, y| x - y),
        0xec => bin(8, true, &|x, y| sat(x + y, -128, 127)),
        0xed => bin(16, true, &|x, y| sat(x + y, -32768, 32767)),
        0xe8 => bin(8, true, &|x, y| sat(x - y, -128, 127)),
        0xe9 => bin(16, true, &|x, y| sat(x - y, -32768, 32767)),
        0xdc => bin(8, false, &|x, y| sat(x + y, 0, 255)),
        0xdd => bin(16, false, &|x, y| sat(x + y, 0, 65535)),
        0xd8 => bin(8, false, &|x, y| sat(x - y, 0, 255)),
        0xd9 => bin(16, false, &|x, y| sat(x - y, 0, 65535)),
        0xd5 => bin(16, true, &|x, y| x * y),
        0xe5 => bin(16, true, &|x, y| (x * y) >> 16),
        0xe4 => bin(16, false, &|x, y| (x * y) >> 16),
        0xe0 => bin(8, false, &|x, y| (x + y + 1) >> 1),
        0xe3 => bin(16, false, &|x, y| (x + y + 1) >> 1),
        0xda => bin(8, false, &|x, y| x.min(y)),
        0xde => bin(8, false, &|x, y| x.max(y)),
        0xea => bin(16, true, &|x, y| x.min(y)),
        0xee => bin(16, true, &|x, y| x.max(y)),
        0x74 => bin(8, false, &|x, y| if x == y { -1 } else { 0 }),
        0x75 => bin(16, false, &|x, y| if x == y { -1 } else { 0 }),
        0x76 => bin(32, false, &|x, y| if x == y { -1 } else { 0 }),
        0x64 => bin(8, true, &|x, y| if x > y { -1 } else { 0 }),
        0x65 => bin(16, true, &|x, y| if x > y { -1 } else { 0 }),
        0x66 => bin(32, true, &|x, y| if x > y { -1 } else { 0 }),
        0xdb => a & b,
        0xdf => !a & b,
        0xeb => a | b,
        0xef => a ^ b,
        0xf4 => {
            let (x, y) = (lanes(a, 32, false), lanes(b, 32, false));
            pack_lanes(&[x[0] * y[0], x[2] * y[2]], 64)
        }
        0xf5 => {
            let (x, y) = (lanes(a, 16, true), lanes(b, 16, true));
            pack_lanes(&(0..4).map(|k| x[2 * k] * y[2 * k] + x[2 * k + 1] * y[2 * k + 1]).collect::<Vec<_>>(), 32)
        }
        0xf6 => {
            let (x, y) = (lanes(a, 8, false), lanes(b, 8, false));
            let s = |h: usize| (0..8).map(|k| (x[h * 8 + k] - y[h * 8 + k]).abs()).sum::<i128>();
            pack_lanes(&[s(0), s(1)], 64)
        }
        0x63 | 0x67 | 0x6b => {
            let (bits, lo, hi) = match op {
                0x63 => (16, -128, 127),
                0x67 => (16, 0, 255),
                _ => (32, -32768, 32767),
            };
            let all: Vec<i128> =
                lanes(a, bits, true).into_iter().chain(lanes(b, bits, true)).map(|v| sat(v, lo, hi)).collect();
            pack_lanes(&all, bits / 2)
        }
        0x60..=0x62 | 0x68..=0x6a | 0x6c | 0x6d => {
            let (bits, high) = match op {
                0x60 => (8, false),
                0x61 => (16, false),
                0x62 => (32, false),
                0x6c => (64, false),
                0x68 => (8, true),
                0x69 => (16, true),
                0x6a => (32, true),
                _ => (64, true),
            };
            let (x, y) = (lanes(a, bits, false), lanes(b, bits, false));
            let n = x.len() / 2;
            let base = if high { n } else { 0 };
            pack_lanes(&(0..n).flat_map(|k| [x[base + k], y[base + k]]).collect::<Vec<_>>(), bits)
        }
        0xd1 => shl(16, 0),
        0xd2 => shl(32, 0),
        0xd3 => shl(64, 0),
        0xe1 => shl(16, 1),
        0xe2 => shl(32, 1),
        0xf1 => shl(16, 2),
        0xf2 => shl(32, 2),
        0xf3 => shl(64, 2),
        _ => return None,
    })
}

#[test]
fn fuzz_sse2_integer_ops_against_sdm_model() {
    let mut rng = Lcg(0x55e2_0000_0000_0042);
    let mut cases = 0;
    let wide = |r: &mut Lcg| (r.operand() as u128) | ((r.operand() as u128) << 64);
    for op in 0x60u8..=0xff {
        if ref_sse_int(op, 0, 0).is_none() {
            continue;
        }
        for n in 0..300 {
            let a = wide(&mut rng);
            let mut b = wide(&mut rng);
            if matches!(op, 0xd1..=0xd3 | 0xe1 | 0xe2 | 0xf1..=0xf3) && n % 2 == 0 {
                b = (b & !(u64::MAX as u128)) | (rng.next() % 70) as u128;
            }
            let want = ref_sse_int(op, a, b).unwrap();
            // Register form and memory form.
            let mem = n % 3 == 0;
            let code = [0x66, 0x0f, op, if mem { 0x03 } else { 0xc1 }];
            let fe = x86(&code, |fe| {
                fe.xmm[0] = a;
                fe.xmm[1] = b;
                fe.gpr[3] = DATA;
                fe.mem.write_u64(DATA, b as u64);
                fe.mem.write_u64(DATA + 8, (b >> 64) as u64);
            });
            assert_eq!(fe.xmm[0], want, "66 0f {op:02x} mem={mem} a={a:#034x} b={b:#034x}");
            cases += 1;
        }
    }
    // Shifts by immediate (66 0F 71/72/73 /r ib), including counts >= the lane width.
    for (op, ext, bits, kind) in [
        (0x71u8, 2u8, 16u32, 0u8),
        (0x72, 2, 32, 0),
        (0x73, 2, 64, 0),
        (0x71, 4, 16, 1),
        (0x72, 4, 32, 1),
        (0x71, 6, 16, 2),
        (0x72, 6, 32, 2),
        (0x73, 6, 64, 2),
        (0x73, 3, 128, 3),
        (0x73, 7, 128, 4),
    ] {
        for _ in 0..200 {
            let a = wide(&mut rng);
            let cnt = (rng.next() % 80) as u8;
            let c = cnt as u32;
            let want = match kind {
                3 => {
                    if c >= 16 {
                        0
                    } else {
                        a >> (8 * c)
                    }
                }
                4 => {
                    if c >= 16 {
                        0
                    } else {
                        a << (8 * c)
                    }
                }
                _ => {
                    let x = lanes(a, bits, kind == 1);
                    let r: Vec<i128> = x
                        .iter()
                        .map(|&v| match kind {
                            0 => {
                                if c >= bits {
                                    0
                                } else {
                                    v >> c
                                }
                            }
                            1 => v >> c.min(bits - 1),
                            _ => {
                                if c >= bits {
                                    0
                                } else {
                                    v << c
                                }
                            }
                        })
                        .collect();
                    pack_lanes(&r, bits)
                }
            };
            let fe = x86(&[0x66, 0x0f, op, 0xc0 | (ext << 3) | 2, cnt], |fe| fe.xmm[2] = a);
            assert_eq!(fe.xmm[2], want, "66 0f {op:02x} /{ext} {cnt} a={a:#034x}");
            cases += 1;
        }
    }
    // pshufd / pshuflw / pshufhw / shufps / shufpd / pmovmskb / movmskps / movmskpd.
    for _ in 0..300 {
        let (a, b) = (wide(&mut rng), wide(&mut rng));
        let imm = rng.next() as u8;
        let d = lanes(b, 32, false);
        let sel = |k: u32| ((imm >> (2 * k)) & 3) as usize;
        let want_d = pack_lanes(&(0..4).map(|k| d[sel(k)]).collect::<Vec<_>>(), 32);
        assert_eq!(x86(&[0x66, 0x0f, 0x70, 0xc1, imm], |fe| fe.xmm[1] = b).xmm[0], want_d, "pshufd {imm:#x}");
        let w = lanes(b, 16, false);
        let lo: Vec<i128> = (0..4).map(|k| w[sel(k)]).chain(w[4..].iter().copied()).collect();
        let hi: Vec<i128> = w[..4].iter().copied().chain((0..4).map(|k| w[4 + sel(k)])).collect();
        assert_eq!(x86(&[0xf2, 0x0f, 0x70, 0xc1, imm], |fe| fe.xmm[1] = b).xmm[0], pack_lanes(&lo, 16), "pshuflw");
        assert_eq!(x86(&[0xf3, 0x0f, 0x70, 0xc1, imm], |fe| fe.xmm[1] = b).xmm[0], pack_lanes(&hi, 16), "pshufhw");
        let da = lanes(a, 32, false);
        let ps = pack_lanes(&[da[sel(0)], da[sel(1)], d[sel(2)], d[sel(3)]], 32);
        let fe = x86(&[0x0f, 0xc6, 0xc1, imm], |fe| {
            fe.xmm[0] = a;
            fe.xmm[1] = b;
        });
        assert_eq!(fe.xmm[0], ps, "shufps {imm:#x}");
        let (qa, qb) = (lanes(a, 64, false), lanes(b, 64, false));
        let pd = pack_lanes(&[qa[(imm & 1) as usize], qb[((imm >> 1) & 1) as usize]], 64);
        let fe = x86(&[0x66, 0x0f, 0xc6, 0xc1, imm], |fe| {
            fe.xmm[0] = a;
            fe.xmm[1] = b;
        });
        assert_eq!(fe.xmm[0], pd, "shufpd {imm:#x}");
        let msk = |bits: u32| {
            lanes(b, bits, false).iter().enumerate().fold(0u64, |m, (k, &v)| m | ((v >> (bits - 1)) as u64) << k)
        };
        for (code, want) in [
            ([0x66, 0x0f, 0xd7, 0xc1], msk(8)),
            ([0x00, 0x0f, 0x50, 0xc1], msk(32)),
            ([0x66, 0x0f, 0x50, 0xc1], msk(64)),
        ] {
            let c: &[u8] = if code[0] == 0 { &code[1..] } else { &code };
            let fe = x86(c, |fe| {
                fe.xmm[1] = b;
                fe.gpr[0] = u64::MAX;
            });
            assert_eq!(fe.gpr[0], want, "{c:02x?}");
        }
        cases += 8;
    }
    eprintln!("{cases} randomized SSE2 integer cases");
}

#[test]
fn fuzz_sse2_float_ops_against_sdm_model() {
    let mut rng = Lcg(0xf10a_7000_0000_0007);
    let special = [
        0.0f64,
        -0.0,
        1.0,
        -1.0,
        0.5,
        1.5,
        2.5,
        -2.5,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::MIN_POSITIVE,
        5e-324,
        2147483647.5,
        -2147483648.5,
        2147483648.0,
        -2147483649.0,
        9.223372036854775e18,
        -9.223372036854776e18,
        f64::from_bits(0x7ff8_0000_0000_1234), // QNaN with payload
        f64::from_bits(0x7ff0_0000_0000_0042), // SNaN
        f64::from_bits(0xfff8_0000_0000_0000), // default NaN
    ];
    let val = |r: &mut Lcg| -> f64 {
        match r.next() % 4 {
            0 => special[(r.next() % special.len() as u64) as usize],
            1 => (r.next() as i64 >> (r.next() % 64)) as f64 * if r.next().is_multiple_of(2) { 0.25 } else { 1.0 },
            _ => f64::from_bits(r.next()),
        }
    };
    let quiet64 = |x: f64| f64::from_bits(x.to_bits() | 1 << 51);
    let quiet32 = |x: f32| f32::from_bits(x.to_bits() | 1 << 22);
    // SDM table 4-7: the first NaN operand (quieted), else the default NaN.
    let nan64 = |a: f64, b: f64, r: f64| -> u64 {
        if a.is_nan() {
            quiet64(a).to_bits()
        } else if b.is_nan() {
            quiet64(b).to_bits()
        } else if r.is_nan() {
            0xfff8_0000_0000_0000
        } else {
            r.to_bits()
        }
    };
    let nan32 = |a: f32, b: f32, r: f32| -> u32 {
        if a.is_nan() {
            quiet32(a).to_bits()
        } else if b.is_nan() {
            quiet32(b).to_bits()
        } else if r.is_nan() {
            0xffc0_0000
        } else {
            r.to_bits()
        }
    };
    let hi_canary = 0x0123_4567_89ab_cdefu128 << 64;
    let mut cases = 0;
    for _ in 0..3000 {
        let (a, b) = (val(&mut rng), val(&mut rng));
        let (af, bf) = (a as f32, b as f32);
        let (af, bf) = (if rng.next().is_multiple_of(5) { f32::from_bits(rng.next() as u32) } else { af }, bf);
        // Scalar double: add mul sub div sqrt min max.
        for (op, want) in [
            (0x58u8, nan64(a, b, a + b)),
            (0x59, nan64(a, b, a * b)),
            (0x5c, nan64(a, b, a - b)),
            (0x5e, nan64(a, b, a / b)),
            (
                0x51,
                if b.is_nan() {
                    quiet64(b).to_bits()
                } else if b < 0.0 {
                    0xfff8_0000_0000_0000
                } else {
                    b.sqrt().to_bits()
                },
            ),
            (0x5d, if a < b { a.to_bits() } else { b.to_bits() }),
            (0x5f, if a > b { a.to_bits() } else { b.to_bits() }),
        ] {
            let fe = x86(&[0xf2, 0x0f, op, 0xc1], |fe| {
                fe.xmm[0] = hi_canary | a.to_bits() as u128;
                fe.xmm[1] = b.to_bits() as u128;
            });
            assert_eq!(fe.xmm[0], hi_canary | want as u128, "f2 0f {op:02x} {a:e} {b:e}");
            // Packed double: both lanes.
            let fe = x86(&[0x66, 0x0f, op, 0xc1], |fe| {
                fe.xmm[0] = (a.to_bits() as u128) << 64 | b.to_bits() as u128;
                fe.xmm[1] = (b.to_bits() as u128) << 64 | a.to_bits() as u128;
            });
            let lo = match op {
                0x58 => nan64(b, a, b + a),
                0x59 => nan64(b, a, b * a),
                0x5c => nan64(b, a, b - a),
                0x5e => nan64(b, a, b / a),
                0x51 => {
                    if a.is_nan() {
                        quiet64(a).to_bits()
                    } else if a < 0.0 {
                        0xfff8_0000_0000_0000
                    } else {
                        a.sqrt().to_bits()
                    }
                }
                0x5d => (if b < a { b } else { a }).to_bits(),
                _ => (if b > a { b } else { a }).to_bits(),
            };
            assert_eq!(fe.xmm[0], (want as u128) << 64 | lo as u128, "66 0f {op:02x} {a:e} {b:e}");
            cases += 2;
        }
        // Scalar single.
        for (op, want) in [
            (0x58u8, nan32(af, bf, af + bf)),
            (0x59, nan32(af, bf, af * bf)),
            (0x5c, nan32(af, bf, af - bf)),
            (0x5e, nan32(af, bf, af / bf)),
            (0x5d, if af < bf { af.to_bits() } else { bf.to_bits() }),
            (0x5f, if af > bf { af.to_bits() } else { bf.to_bits() }),
        ] {
            let fe = x86(&[0xf3, 0x0f, op, 0xc1], |fe| {
                fe.xmm[0] = hi_canary | 0xdead_0000_0000 | af.to_bits() as u128;
                fe.xmm[1] = bf.to_bits() as u128;
            });
            assert_eq!(fe.xmm[0], hi_canary | 0xdead_0000_0000 | want as u128, "f3 0f {op:02x} {af:e} {bf:e}");
            cases += 1;
        }
        // cvt(t)sd2si / cvt(t)ss2si, 32 and 64 bit: out of range and NaN give the indefinite integer.
        for trunc in [true, false] {
            for wide in [false, true] {
                let ind: u64 = if wide { 1 << 63 } else { 0x8000_0000 };
                let conv = |x: f64| -> u64 {
                    if x.is_nan() {
                        return ind;
                    }
                    let r = if trunc { x.trunc() } else { x.round_ties_even() };
                    let (lo, hi) =
                        if wide { (-(2f64.powi(63)), 2f64.powi(63)) } else { (-(2f64.powi(31)), 2f64.powi(31)) };
                    if r < lo || r >= hi {
                        ind
                    } else if wide {
                        r as i64 as u64
                    } else {
                        r as i64 as u32 as u64
                    }
                };
                let op = if trunc { 0x2c } else { 0x2d };
                let mut code = vec![0xf2];
                if wide {
                    code.push(0x48);
                }
                code.extend([0x0f, op, 0xc1]);
                let fe = x86(&code, |fe| {
                    fe.xmm[1] = hi_canary | b.to_bits() as u128;
                    fe.gpr[0] = u64::MAX;
                });
                assert_eq!(fe.gpr[0], conv(b), "{code:02x?} {b:e}");
                code[0] = 0xf3;
                let fe = x86(&code, |fe| {
                    fe.xmm[1] = bf.to_bits() as u128;
                    fe.gpr[0] = u64::MAX;
                });
                assert_eq!(fe.gpr[0], conv(bf as f64), "{code:02x?} {bf:e}");
                cases += 2;
            }
        }
        // cvtsd2ss / cvtss2sd keep the destination's upper bits.
        let fe = x86(&[0xf2, 0x0f, 0x5a, 0xc1], |fe| {
            fe.xmm[0] = u128::MAX;
            fe.xmm[1] = b.to_bits() as u128;
        });
        let s = if b.is_nan() {
            quiet32(f32::from_bits(
                ((b.to_bits() >> 63) as u32) << 31 | 0x7f80_0000 | ((b.to_bits() >> 29) as u32 & 0x7f_ffff),
            ))
        } else {
            b as f32
        };
        assert_eq!(fe.xmm[0], (u128::MAX << 32) | s.to_bits() as u128, "cvtsd2ss {b:e}");
        let fe = x86(&[0xf3, 0x0f, 0x5a, 0xc1], |fe| {
            fe.xmm[0] = u128::MAX;
            fe.xmm[1] = bf.to_bits() as u128;
        });
        let dd = if bf.is_nan() {
            quiet64(f64::from_bits(
                ((bf.to_bits() >> 31) as u64) << 63 | 0x7ff0_0000_0000_0000 | ((bf.to_bits() as u64 & 0x7f_ffff) << 29),
            ))
        } else {
            bf as f64
        };
        assert_eq!(fe.xmm[0], (u128::MAX << 64) | dd.to_bits() as u128, "cvtss2sd {bf:e}");
        // ucomisd: ZF PF CF; OF SF AF cleared.
        let fe = x86(&[0x66, 0x0f, 0x2e, 0xc1], |fe| {
            fe.xmm[0] = a.to_bits() as u128;
            fe.xmm[1] = b.to_bits() as u128;
            fe.rflags = 0x202 | ALL_FLAGS;
        });
        let f = if a.is_nan() || b.is_nan() {
            ZF | PF | CF
        } else if a < b {
            CF
        } else if a == b {
            ZF
        } else {
            0
        };
        assert_eq!(fe.rflags & ALL_FLAGS, f, "ucomisd {a:e} {b:e}");
        cases += 3;
    }
    eprintln!("{cases} randomized SSE float cases");
}

// ----- x87 FPU ------------------------------------------------------------------

use super::f80::{self as f80m, F80};

fn put_f64(fe: &mut X86Frontend, off: u64, x: f64) {
    fe.mem.write_u64(DATA + off, x.to_bits());
}
fn get_f64(fe: &mut X86Frontend, off: u64) -> f64 {
    f64::from_bits(fe.mem.read_u64(DATA + off))
}
fn ext(x: f64) -> F80 {
    f80m::from_f64(x.to_bits(), &mut f80m::Env::new(0, 64))
}

#[test]
fn x87_loads_arithmetic_and_stores() {
    let mut fe = x86(
        &[
            0xdd, 0x03, // fld qword [rbx]           1.5
            0xdc, 0x43, 0x08, // fadd qword [rbx+8]  +2.25
            0xd8, 0x4b, 0x10, // fmul dword [rbx+16] *0.5
            0xdd, 0x5b, 0x18, // fstp qword [rbx+24]
            0xdb, 0x43, 0x20, // fild dword [rbx+32] -7
            0xdf, 0x43, 0x24, // fild word [rbx+36]  3
            0xde, 0xf9, // fdivp st(1), st           -7/3
            0xdb, 0x7b, 0x28, // fstp tbyte [rbx+40]
            0xdb, 0x6b, 0x28, // fld tbyte [rbx+40]
            0xd9, 0x5b, 0x34, // fstp dword [rbx+52]
        ],
        |fe| {
            fe.gpr[3] = DATA;
            put_f64(fe, 0, 1.5);
            put_f64(fe, 8, 2.25);
            fe.mem.write_u32(DATA + 16, 0.5f32.to_bits());
            fe.mem.write_u32(DATA + 32, (-7i32) as u32);
            fe.mem.write_u16(DATA + 36, 3);
        },
    );
    assert_eq!(get_f64(&mut fe, 24), 1.875);
    // -7/3 = -2.333...: 64-bit significand 0x9555...5 (round to nearest).
    let mut b = [0u8; 10];
    fe.mem.read_bytes(DATA + 40, &mut b);
    assert_eq!(F80::from_bytes(&b), F80::new(true, 0x4000, 0x9555_5555_5555_5555));
    assert_eq!(f32::from_bits(fe.mem.read_u32(DATA + 52)), -7.0f32 / 3.0);
    assert_eq!(fe.fpu.tag_word(), 0xffff, "stack empty again");
    assert_eq!(fe.fpu.status() & 0x3f, 0x20, "only precision raised");
}

#[test]
fn x87_reversed_subtract_and_divide_encodings() {
    // DE E8+i is fsubp st(i),st (st(i) - st); DE E0+i is fsubrp (st - st(i)).
    // Likewise DE F8+i fdivp and DE F0+i fdivrp; D8 forms write st(0).
    for (op, want) in [
        ([0xde, 0xe9], -2.0),      // fsubp:  1 - 3
        ([0xde, 0xe1], 2.0),       // fsubrp: 3 - 1
        ([0xde, 0xf9], 1.0 / 3.0), // fdivp: 1 / 3
        ([0xde, 0xf1], 3.0),       // fdivrp: 3 / 1
        ([0xd8, 0xe1], 2.0),       // fsub st,st(1): 3 - 1 (then fstp st(1) keeps it)
        ([0xd8, 0xe9], -2.0),      // fsubr st,st(1): 1 - 3
        ([0xdc, 0xe9], -2.0),      // fsub st(1),st: 1 - 3 (into st(1))
        ([0xdc, 0xe1], 2.0),       // fsubr st(1),st: 3 - 1
    ] {
        let mut code = vec![0xd9, 0xe8, 0xdd, 0x03]; // fld1; fld qword [rbx] (3.0)
        code.extend_from_slice(&op);
        if op[0] == 0xd8 {
            code.extend_from_slice(&[0xdd, 0xd9]); // fstp st(1): keep st(0)
        } else if op[0] == 0xdc {
            code.extend_from_slice(&[0xdd, 0xd8]); // fstp st(0): drop the 3.0
        }
        code.extend_from_slice(&[0xdd, 0x5b, 0x08]); // fstp qword [rbx+8]
        let mut fe = x86(&code, |fe| {
            fe.gpr[3] = DATA;
            put_f64(fe, 0, 3.0);
        });
        let got = get_f64(&mut fe, 8);
        assert!((got - want).abs() < 1e-15, "{op:02x?}: {got} != {want}");
        assert_eq!(fe.fpu.tag_word(), 0xffff, "{op:02x?}");
    }
}

#[test]
fn x87_compare_status_and_eflags() {
    // fld1; fld qword [rbx] (2.0); fcompp; fnstsw ax
    let fe = x86(&[0xd9, 0xe8, 0xdd, 0x03, 0xde, 0xd9, 0xdf, 0xe0], |fe| {
        fe.gpr[3] = DATA;
        put_f64(fe, 0, 2.0);
    });
    let sw = fe.gpr[0] as u16;
    assert_eq!(sw & 0x4500, 0, "2 > 1: C3 = C2 = C0 = 0");
    assert_eq!((sw >> 11) & 7, 0, "both popped");
    // Equal and less, via fcom st(1) with the status word stored to memory.
    for (x, cc) in [(1.0, 0x4000u16), (0.5, 0x0100)] {
        let mut fe = x86(&[0xd9, 0xe8, 0xdd, 0x03, 0xd8, 0xd1, 0xdd, 0x7b, 0x10], |fe| {
            fe.gpr[3] = DATA;
            put_f64(fe, 0, x);
        });
        assert_eq!(fe.mem.read_u16(DATA + 16) & 0x4500, cc, "{x}");
        assert_eq!((fe.mem.read_u16(DATA + 16) >> 11) & 7, 6, "TOP after two pushes");
    }
    // fucomip with a quiet NaN: unordered (ZF PF CF), no invalid; fcomip signals.
    for (op, ie) in [([0xdf, 0xe9], 0u16), ([0xdf, 0xf1], 1)] {
        let mut code = vec![0xd9, 0xe8, 0xdd, 0x03];
        code.extend_from_slice(&op);
        let fe = x86(&code, |fe| {
            fe.gpr[3] = DATA;
            put_f64(fe, 0, f64::NAN);
            fe.rflags = 0x202 | OF | SF | AF;
        });
        assert_eq!(fe.rflags & ALL_FLAGS, ZF | PF | CF, "{op:02x?}");
        assert_eq!(fe.fpu.status() & 1, ie, "{op:02x?}");
    }
    // fcomi: 1 < 2 sets CF only.
    let fe = x86(&[0xdd, 0x03, 0xd9, 0xe8, 0xdb, 0xf1], |fe| {
        fe.gpr[3] = DATA;
        put_f64(fe, 0, 2.0);
    });
    assert_eq!(fe.rflags & ALL_FLAGS, CF);
}

#[test]
fn x87_integer_stores_follow_rounding_control() {
    // fldcw [rbx+16]; fld qword [rbx]; fistp dword [rbx+8]; fld qword [rbx]; fisttp dword [rbx+12]
    let code = [0xd9, 0x6b, 0x10, 0xdd, 0x03, 0xdb, 0x5b, 0x08, 0xdd, 0x03, 0xdb, 0x4b, 0x0c];
    for (x, rc, want) in [
        (2.5, 0, 2),
        (3.5, 0, 4),
        (2.5, 1, 2),
        (2.5, 2, 3),
        (2.5, 3, 2),
        (-2.5, 0, -2),
        (-2.5, 1, -3),
        (-2.5, 2, -2),
        (-2.5, 3, -2),
    ] {
        let mut fe = x86(&code, |fe| {
            fe.gpr[3] = DATA;
            put_f64(fe, 0, x);
            fe.mem.write_u16(DATA + 16, 0x037f | (rc << 10));
        });
        assert_eq!(fe.mem.read_u32(DATA + 8) as i32, want, "fistp {x} rc {rc}");
        assert_eq!(fe.mem.read_u32(DATA + 12) as i32, x as i32, "fisttp {x}");
    }
    // Out of range: invalid, integer indefinite.
    let mut fe = x86(&[0xdd, 0x03, 0xdf, 0x5b, 0x08, 0xdd, 0x03, 0xdf, 0x7b, 0x10], |fe| {
        fe.gpr[3] = DATA;
        put_f64(fe, 0, 40000.0);
    });
    assert_eq!(fe.mem.read_u16(DATA + 8), 0x8000, "fistp m16 overflow");
    assert_eq!(fe.mem.read_u64(DATA + 16), 40000, "fistp m64");
    assert_eq!(fe.fpu.status() & 1, 1, "IE");
}

#[test]
fn x87_c1_reports_round_up() {
    // fld1; fld qword [rbx] (3.0); fdivp -> 1/3 rounds up at 64 bits (C1 = 1)
    let fe = x86(&[0xd9, 0xe8, 0xdd, 0x03, 0xde, 0xf9], |fe| {
        fe.gpr[3] = DATA;
        put_f64(fe, 0, 3.0);
    });
    assert_eq!(fe.fpu.status() & 0x220, 0x220, "PE and C1");
    // 1/7 = 1.001001...b * 2^-3: the 65th bit is 0, truncation, C1 = 0
    let fe = x86(&[0xd9, 0xe8, 0xdd, 0x03, 0xde, 0xf9], |fe| {
        fe.gpr[3] = DATA;
        put_f64(fe, 0, 7.0);
    });
    assert_eq!(fe.fpu.status() & 0x220, 0x20, "PE without C1");
}

#[test]
fn x87_precision_control() {
    // fldcw; fld1; fld qword [rbx] (3.0); fdivp; fstp tbyte [rbx+16]
    let code = [0xd9, 0x6b, 0x08, 0xd9, 0xe8, 0xdd, 0x03, 0xde, 0xf9, 0xdb, 0x7b, 0x10];
    for (pc, sig) in [(3u16, 0xaaaa_aaaa_aaaa_aaabu64), (2, 0xaaaa_aaaa_aaaa_a800), (0, 0xaaaa_ab00_0000_0000)] {
        let mut fe = x86(&code, |fe| {
            fe.gpr[3] = DATA;
            put_f64(fe, 0, 3.0);
            fe.mem.write_u16(DATA + 8, 0x007f | (pc << 8));
        });
        let mut b = [0u8; 10];
        fe.mem.read_bytes(DATA + 16, &mut b);
        assert_eq!(F80::from_bytes(&b), F80::new(false, 0x3ffd, sig), "pc {pc}");
    }
}

#[test]
fn x87_exceptions_stack_faults_and_unmasked_trap() {
    // 1/0: zero divide, +inf.
    let mut fe = x86(&[0xd9, 0xe8, 0xd9, 0xee, 0xde, 0xf9, 0xdd, 0x5b, 0x08], |fe| fe.gpr[3] = DATA);
    assert_eq!(get_f64(&mut fe, 8), f64::INFINITY);
    assert_eq!(fe.fpu.status() & 0x3f, 0x04);
    // Store from an empty stack: invalid + stack fault, C1 = 0, indefinite stored.
    let mut fe = x86(&[0xdd, 0x5b, 0x08], |fe| fe.gpr[3] = DATA);
    assert_eq!(fe.mem.read_u64(DATA + 8), 0xfff8_0000_0000_0000);
    assert_eq!(fe.fpu.status() & 0x0241, 0x41);
    // Nine pushes: overflow (C1 = 1) and the indefinite in st(0).
    let fe = x86(&[0xd9, 0xe8].repeat(9), |_| {});
    assert_eq!(fe.fpu.status() & 0x0241, 0x241);
    assert_eq!(fe.fpu.get(0), Some(F80::INDEFINITE));
    // Unmasked zero divide: the next waiting x87 instruction faults (#MF).
    let mut fe = X86Frontend::from_code(
        &[0xd9, 0x6b, 0x00, 0xd9, 0xe8, 0xd9, 0xee, 0xde, 0xf9, 0xdf, 0xe0, 0xd9, 0xe8, 0xc3],
        BASE,
    );
    fe.gpr[3] = DATA;
    fe.mem.write_u16(DATA, 0x037b);
    let mut v = Vec::new();
    for _ in 0..5 {
        fe.step(&mut v).unwrap(); // fldcw, fld1, fldz, fdivp, fnstsw (no-wait)
    }
    assert_eq!(fe.gpr[0] as u16 & 0x8084, 0x8084, "B, ES and ZE pending");
    let err = fe.step(&mut v).unwrap_err();
    assert!(format!("{err}").contains("#MF"), "{err}");
    assert!(format!("{err}").contains("zero-divide"), "{err}");
    // fnclex clears the pending exception.
    let fe = x86(&[0xd9, 0x6b, 0x00, 0xd9, 0xe8, 0xd9, 0xee, 0xde, 0xf9, 0xdb, 0xe2, 0xd9, 0xe8], |fe| {
        fe.gpr[3] = DATA;
        fe.mem.write_u16(DATA, 0x037b);
    });
    assert_eq!(fe.fpu.status() & 0x80ff, 0);
}

#[test]
fn x87_environment_and_control_words() {
    // fnstcw [rbx]; fld1; fldz; fnstenv [rbx+8]; fninit; fldenv [rbx+8]; fnstsw [rbx+40]; fnstcw [rbx+42]
    let mut fe = x86(
        &[
            0xd9, 0x3b, 0xd9, 0xe8, 0xd9, 0xee, 0xd9, 0x73, 0x08, 0xdb, 0xe3, 0xd9, 0x63, 0x08, 0xdd, 0x7b, 0x28, 0xd9,
            0x7b, 0x2a,
        ],
        |fe| fe.gpr[3] = DATA,
    );
    assert_eq!(fe.mem.read_u16(DATA), 0x037f, "Linux initial FCW");
    // Tags: R7 = 1.0 (valid 00), R6 = 0.0 (zero 01), others empty.
    assert_eq!(fe.mem.read_u16(DATA + 16), 0x1fff);
    assert_eq!((fe.mem.read_u16(DATA + 12) >> 11) & 7, 6, "TOP in the stored status word");
    assert_eq!((fe.mem.read_u16(DATA + 40) >> 11) & 7, 6, "fldenv restored TOP");
    assert_eq!(fe.mem.read_u16(DATA + 42), 0x037f);
    assert_eq!(fe.fpu.get(0), Some(F80::ZERO));
    assert_eq!(fe.fpu.get(1), Some(F80::ONE));
    // fnsave / frstor round trip, with fninit in between done by fnsave.
    let mut fe = x86(&[0xd9, 0xeb, 0xd9, 0xe8, 0xdd, 0x33, 0xd9, 0xee, 0xdd, 0x23, 0xdd, 0x5b, 0x70], |fe| {
        fe.gpr[3] = DATA;
    });
    assert_eq!(get_f64(&mut fe, 0x70), 1.0);
    assert_eq!(fe.fpu.get(0).map(|x| x.sig), Some(0xc90f_daa2_2168_c235), "fldpi survives the round trip");
}

#[test]
fn x87_misc_operations() {
    let run1 = |code: &[u8], x: f64, y: f64| -> X86Frontend {
        // fld qword [rbx+8] (y); fld qword [rbx] (x); <op>
        let mut c = vec![0xdd, 0x43, 0x08, 0xdd, 0x03];
        c.extend_from_slice(code);
        x86(&c, |fe| {
            fe.gpr[3] = DATA;
            put_f64(fe, 0, x);
            put_f64(fe, 8, y);
        })
    };
    let st0 = |fe: &X86Frontend| fe.fpu.get(0).unwrap();
    assert_eq!(st0(&run1(&[0xd9, 0xe0], 2.0, 0.0)), ext(-2.0), "fchs");
    assert_eq!(st0(&run1(&[0xd9, 0xe1], -2.0, 0.0)), ext(2.0), "fabs");
    assert_eq!(st0(&run1(&[0xd9, 0xfa], 6.25, 0.0)), ext(2.5), "fsqrt");
    assert_eq!(st0(&run1(&[0xd9, 0xfc], 2.5, 0.0)), ext(2.0), "frndint");
    assert_eq!(st0(&run1(&[0xd9, 0xfd], 3.0, 4.7)), ext(48.0), "fscale by trunc(4.7)");
    let fe = run1(&[0xd9, 0xf4], 12.0, 0.0);
    assert_eq!((fe.fpu.get(0).unwrap(), fe.fpu.get(1).unwrap()), (ext(1.5), ext(3.0)), "fxtract");
    // fprem: 7 mod 2 = 1, quotient 3 -> C1 = 1 (Q0), C3 = 1 (Q1), C0 = 0 (Q2).
    let fe = run1(&[0xd9, 0xf8], 7.0, 2.0);
    assert_eq!(st0(&fe), ext(1.0));
    assert_eq!(fe.fpu.status() & 0x4700, 0x4200);
    // fprem on a huge exponent difference is partial (C2 = 1); a loop finishes it.
    for (x, y, want) in [(1e300, 7.0, 1.0), (1e200, 3.0, 2.0), (1e300, 3.0, 0.0)] {
        let fe = run1(&[0xd9, 0xf8, 0xdf, 0xe0, 0xf6, 0xc4, 0x04, 0x75, 0xf7], x, y);
        let r = f64::from_bits(f80m::to_f64(st0(&fe), &mut f80m::Env::new(0, 64)));
        assert_eq!(r, want, "{x} mod {y}");
    }
    // ftst / fxam.
    let fe = run1(&[0xd9, 0xe4], -1.0, 0.0);
    assert_eq!(fe.fpu.status() & 0x4500, 0x0100, "ftst: negative");
    for (x, cc) in
        [(1.0, 0x0400u16), (0.0, 0x4000), (f64::INFINITY, 0x0500), (f64::NAN, 0x0100), (5e-324, 0x0400), (-1.0, 0x0600)]
    {
        let fe = run1(&[0xd9, 0xe5], x, 0.0);
        assert_eq!(fe.fpu.status() & 0x4700, cc, "fxam {x}");
    }
    // fxam of an empty register: C3 C0.
    let fe = x86(&[0xd9, 0xe5], |_| {});
    assert_eq!(fe.fpu.status() & 0x4500, 0x4100);
    // fcmovb takes st(1) when CF is set; fcmovnb does not.
    let fe = run1(&[0xf9, 0xda, 0xc1], 1.0, 2.0);
    assert_eq!(st0(&fe), ext(2.0));
    let fe = run1(&[0xf9, 0xdb, 0xc1], 1.0, 2.0);
    assert_eq!(st0(&fe), ext(1.0));
    // Constants under rounding control: fldl2e rounds up to ...F0BC when
    // rounding to nearest, down to ...F0BB toward zero.
    let fe = x86(&[0xd9, 0xea], |_| {});
    assert_eq!(st0(&fe).sig, 0xb8aa_3b29_5c17_f0bc);
    let fe = x86(&[0xd9, 0x6b, 0x00, 0xd9, 0xea], |fe| {
        fe.gpr[3] = DATA;
        fe.mem.write_u16(DATA, 0x0f7f);
    });
    assert_eq!(st0(&fe).sig, 0xb8aa_3b29_5c17_f0bb);
    // fincstp / ffree / fdecstp.
    let fe = x86(&[0xd9, 0xe8, 0xdd, 0xc0, 0xd9, 0xf7], |_| {});
    assert_eq!(((fe.fpu.status() >> 11) & 7, fe.fpu.tag_word()), (0, 0xffff));
    // fld m32 of a signaling NaN raises invalid and loads it quieted; fld m80 does not.
    let fe = x86(&[0xd9, 0x03], |fe| {
        fe.gpr[3] = DATA;
        fe.mem.write_u32(DATA, 0x7f80_0001);
    });
    assert_eq!(fe.fpu.status() & 1, 1);
    assert_eq!(st0(&fe), F80::new(false, 0x7fff, 0xc000_0100_0000_0000));
}

#[test]
fn x87_uops_rename_the_stack() {
    let (fe, per) = x86_uops(
        &[
            0xdd, 0x03, // fld qword [rbx]
            0xd9, 0xe8, // fld1
            0xd9, 0xc9, // fxch st(1)
            0xde, 0xc1, // faddp st(1), st
            0xd9, 0xfa, // fsqrt
            0xdc, 0x73, 0x08, // fdiv qword [rbx+8]
            0xdd, 0x5b, 0x10, // fstp qword [rbx+16]
        ],
        |fe| {
            fe.gpr[3] = DATA;
            put_f64(fe, 0, 3.0);
            put_f64(fe, 8, 2.0);
        },
    );
    let (r_a, r_b) = (per[0][0].dsts[0], per[1][0].dsts[0]);
    assert_eq!(per[0][0].class, OpClass::Load);
    assert_eq!(per[0][0].mem.unwrap().size, 8);
    assert!((48..56).contains(&r_a) && (48..56).contains(&r_b) && r_a != r_b);
    // fxch is eliminated: a nop, and faddp then reads both renamed registers
    // and writes st(1), which after the exchange is the fld1 register.
    assert_eq!(per[2].len(), 1);
    assert_eq!(per[2][0].class, OpClass::Nop);
    assert_eq!(per[3][0].class, OpClass::FpAdd);
    assert_eq!(per[3][0].dsts[0], r_b);
    assert!(per[3][0].src_iter().any(|r| r == r_a) && per[3][0].src_iter().any(|r| r == r_b));
    assert_eq!(per[4][0].class, OpClass::FpSqrt);
    assert_eq!(per[4][0].dsts[0], r_b);
    assert_eq!(per[5].iter().map(|u| u.class).collect::<Vec<_>>(), [OpClass::Load, OpClass::FpDiv]);
    assert_eq!(per[6].iter().map(|u| u.class).collect::<Vec<_>>(), [OpClass::FpCvt, OpClass::Store]);
    assert_eq!(per[6][0].srcs[0], r_b);
    let mut fe = fe;
    assert_eq!(get_f64(&mut fe, 16), 1.0, "sqrt(3 + 1) / 2");
}

#[test]
fn x87_fld_m80_is_an_eight_and_a_two_byte_access() {
    let (_, per) = x86_uops(&[0xdb, 0x2b, 0xdb, 0x7b, 0x10, 0xd9, 0x33], |fe| fe.gpr[3] = DATA);
    let mems = |k: usize| per[k].iter().map(|u| (u.class, u.mem.unwrap())).collect::<Vec<_>>();
    assert_eq!(
        mems(0),
        [(OpClass::Load, MemInfo { addr: DATA, size: 8 }), (OpClass::Load, MemInfo { addr: DATA + 8, size: 2 })]
    );
    assert_eq!(
        mems(1),
        [
            (OpClass::Store, MemInfo { addr: DATA + 16, size: 8 }),
            (OpClass::Store, MemInfo { addr: DATA + 24, size: 2 })
        ]
    );
    // fnstenv: 28 bytes as 16 + 8 + 4.
    let sizes: Vec<u8> = per[2].iter().filter_map(|u| u.mem.map(|m| m.size)).collect();
    assert_eq!(sizes, [16, 8, 4]);
}

#[test]
fn x87_disassembly() {
    for (code, text) in [
        (&[0xdd, 0x03][..], "fld qword ptr [rbx]"),
        (&[0xdb, 0x6b, 0x10], "fld tbyte ptr [rbx+0x10]"),
        (&[0xde, 0xe9], "fsubp st(1), st"),
        (&[0xde, 0xe1], "fsubrp st(1), st"),
        (&[0xd8, 0xc1], "fadd st, st(1)"),
        (&[0xd9, 0xe8], "fld1"),
        (&[0xdf, 0xe0], "fnstsw ax"),
        (&[0xdb, 0xf1], "fcomi st, st(1)"),
        (&[0xd9, 0x7c, 0x24, 0xfe], "fnstcw word ptr [rsp-0x2]"),
        (&[0x9b], "fwait"),
    ] {
        let i = decode::decode(code, BASE).unwrap();
        assert_eq!(disasm::format(&i, BASE), text, "{code:02x?}");
        assert_eq!(i.len as usize, code.len());
    }
    // Invalid x87 encodings are #UD; transcendentals are unsupported.
    assert!(matches!(decode::decode(&[0xd9, 0xd1], BASE), Err(SimError::IllegalInstruction { .. })));
    assert!(matches!(decode::decode(&[0xd9, 0x08], BASE), Err(SimError::IllegalInstruction { .. })));
    assert!(matches!(decode::decode(&[0xd9, 0xf3], BASE), Err(SimError::Unsupported { .. })));
}

#[test]
fn fxsave_fxrstor_round_trip() {
    // fldpi; fld1; fxsave [rbx]; fninit; pxor xmm3,xmm3; fxrstor [rbx]
    let fe =
        x86(&[0xd9, 0xeb, 0xd9, 0xe8, 0x0f, 0xae, 0x03, 0xdb, 0xe3, 0x66, 0x0f, 0xef, 0xdb, 0x0f, 0xae, 0x0b], |fe| {
            fe.gpr[3] = DATA;
            fe.xmm[3] = 0x1234_5678_9abc_def0_1122_3344_5566_7788;
        });
    assert_eq!(fe.fpu.get(0), Some(F80::ONE));
    assert_eq!(fe.fpu.get(1).map(|x| x.sig), Some(0xc90f_daa2_2168_c235));
    assert_eq!(fe.xmm[3], 0x1234_5678_9abc_def0_1122_3344_5566_7788);
    let mut fe = fe;
    assert_eq!(fe.mem.read_u32(DATA + 24), 0x1f80, "MXCSR");
    assert_eq!(fe.mem.read_u8(DATA + 4), 0xc0, "abridged tags: R6 and R7 valid");
    // Misaligned operand: #GP.
    let e = x86_err(&[0x0f, 0xae, 0x03], |fe| fe.gpr[3] = DATA + 8);
    assert!(format!("{e}").contains("#GP"), "{e}");
}

#[test]
fn sse_follows_mxcsr_rounding_and_flags() {
    // ldmxcsr [rbx]; divsd xmm0, xmm1; stmxcsr [rbx+4]
    let code = [0x0f, 0xae, 0x13, 0xf2, 0x0f, 0x5e, 0xc1, 0x0f, 0xae, 0x5b, 0x04];
    let mut res = Vec::new();
    for rc in 0..4u32 {
        let mut fe = x86(&code, |fe| {
            fe.gpr[3] = DATA;
            fe.mem.write_u32(DATA, 0x1f80 | (rc << 13));
            fe.xmm[0] = 1.0f64.to_bits() as u128;
            fe.xmm[1] = 3.0f64.to_bits() as u128;
        });
        assert_eq!(fe.mem.read_u32(DATA + 4) & 0x3f, 0x20, "precision flag, rc {rc}");
        res.push(fe.xmm[0] as u64);
    }
    let third = (1.0f64 / 3.0).to_bits();
    assert_eq!(res, [third, third, third + 1, third], "nearest, down, up, toward zero");
    // cvtsd2si rounds with RC; cvttsd2si truncates.
    let fe = x86(&[0x0f, 0xae, 0x13, 0xf2, 0x0f, 0x2d, 0xc1, 0xf2, 0x0f, 0x2c, 0xd1], |fe| {
        fe.gpr[3] = DATA;
        fe.mem.write_u32(DATA, 0x1f80 | (2 << 13));
        fe.xmm[1] = 2.25f64.to_bits() as u128;
    });
    assert_eq!((fe.gpr[0], fe.gpr[2]), (3, 2));
    // comisd signals invalid on a quiet NaN, ucomisd does not.
    for (op, ie) in [(0x2f, 1), (0x2e, 0)] {
        let mut fe = x86(&[0x66, 0x0f, op, 0xc1, 0x0f, 0xae, 0x1b], |fe| {
            fe.gpr[3] = DATA;
            fe.xmm[1] = f64::NAN.to_bits() as u128;
        });
        assert_eq!(fe.mem.read_u32(DATA) & 1, ie, "{op:#x}");
    }
    // An unmasked exception is a SIMD floating-point fault (#XM).
    let mut fe = X86Frontend::from_code(&[0x0f, 0xae, 0x13, 0xf2, 0x0f, 0x5e, 0xc1, 0xc3], BASE);
    fe.gpr[3] = DATA;
    fe.mem.write_u32(DATA, 0x1f80 & !(1 << 9)); // unmask zero divide
    fe.xmm[0] = 1.0f64.to_bits() as u128;
    let mut v = Vec::new();
    fe.step(&mut v).unwrap();
    let err = fe.step(&mut v).unwrap_err();
    assert!(format!("{err}").contains("#XM"), "{err}");
    assert_eq!(fe.xmm[0], 1.0f64.to_bits() as u128, "destination not written");
}

#[test]
fn fxsave_keeps_software_bytes_and_stores_the_renamed_registers() {
    // fldpi; fld1; fxsave [rbx]
    let (mut fe, per) = x86_uops(&[0xd9, 0xeb, 0xd9, 0xe8, 0x0f, 0xae, 0x03], |fe| {
        fe.gpr[3] = DATA;
        fe.mem.write_bytes(DATA, &[0xaa; 512]);
    });
    // Bytes 464..511 are available to software: fxsave leaves them alone.
    let mut b = [0u8; 48];
    fe.mem.read_bytes(DATA + 464, &mut b);
    assert_eq!(b, [0xaa; 48]);
    assert_eq!(fe.mem.read_u8(DATA + 463), 0, "reserved bytes below 464 are written");
    // The ST(0) and ST(1) slots are stored from the registers holding them.
    let (st0, st1) = (per[1][0].dsts[0], per[0][0].dsts[0]);
    let store_at = |off: u64| per[2].iter().find(|u| u.mem.unwrap().addr == DATA + off).unwrap();
    assert!(store_at(32).src_iter().any(|r| r == st0));
    assert!(store_at(48).src_iter().any(|r| r == st1));
    assert!(per[2].iter().all(|u| u.mem.unwrap().addr < DATA + 464));
}

#[test]
fn fnsave_stores_depend_on_the_registers_they_save() {
    // fldpi; fld1; fnsave [rbx]
    let (mut fe, per) = x86_uops(&[0xd9, 0xeb, 0xd9, 0xe8, 0xdd, 0x33], |fe| fe.gpr[3] = DATA);
    let (st0, st1) = (per[1][0].dsts[0], per[0][0].dsts[0]);
    let stores: Vec<(u64, u8, bool, bool)> = per[2]
        .iter()
        .filter(|u| u.class == OpClass::Store)
        .map(|u| {
            let m = u.mem.unwrap();
            (m.addr - DATA, m.size, u.src_iter().any(|r| r == st0), u.src_iter().any(|r| r == st1))
        })
        .collect();
    // 28-byte environment, then ST(k) at 28 + 10k as 8 + 2 bytes.
    assert_eq!(stores.iter().map(|s| s.1 as u64).sum::<u64>(), 108);
    assert!(stores.contains(&(28, 8, true, false)) && stores.contains(&(36, 2, true, false)));
    assert!(stores.contains(&(38, 8, false, true)) && stores.contains(&(46, 2, false, true)));
    let mut b = [0u8; 10];
    fe.mem.read_bytes(DATA + 28, &mut b);
    assert_eq!(F80::from_bytes(&b), F80::ONE);
    assert_eq!(fe.fpu.tag_word(), 0xffff, "fnsave reinitialises the FPU");
}

#[test]
fn accesses_at_the_top_of_the_address_space_wrap() {
    // movups xmm0, [rax]; movups [rax], xmm0: the second 8 bytes wrap to 0.
    let mut fe = x86(&[0x0f, 0x10, 0x00, 0x0f, 0x11, 0x00], |fe| {
        fe.gpr[0] = 0u64.wrapping_sub(8);
        fe.mem.write_u64(0, 0x1122);
    });
    assert_eq!(fe.xmm[0] >> 64, 0x1122);
    assert_eq!(fe.mem.read_u64(0), 0x1122);
    // fld/fstp tbyte, fnsave and fxsave pieces past the top wrap too.
    for (code, rax) in [(&[0xdb, 0x28, 0xdb, 0x38][..], 8u64), (&[0xdd, 0x30], 16), (&[0x0f, 0xae, 0x00], 16)] {
        let (_, per) = x86_uops(code, |fe| fe.gpr[0] = rax.wrapping_neg());
        assert!(per.iter().flatten().filter_map(|u| u.mem).any(|m| m.addr < 0x1000), "{code:02x?}");
    }
}

/// Random instruction sequences (biased toward x87, SSE and prefixes, over
/// random x87 control words, MXCSR modes and register stacks) decode,
/// disassemble and execute without panicking. `FUZZ_ITERS` and `FUZZ_SEED`
/// run it longer.
#[test]
fn random_instruction_sequences_never_panic() {
    let iters: u64 = std::env::var("FUZZ_ITERS").ok().and_then(|s| s.parse().ok()).unwrap_or(20000);
    let seed: u64 = std::env::var("FUZZ_SEED").ok().and_then(|s| s.parse().ok()).unwrap_or(1);
    let mut r = Lcg(seed);
    let mut fails = Vec::new();
    let mut steps = 0u64;
    for n in 0..iters {
        let mut code: Vec<u8> = Vec::new();
        // fldcw [r15]; ldmxcsr [r15+4]; then up to eight fld tbyte [r15+16/32/48]
        code.extend_from_slice(&[0x41, 0xd9, 0x2f, 0x41, 0x0f, 0xae, 0x57, 0x04]);
        let pushes = r.next() % 9;
        for k in 0..pushes {
            code.extend_from_slice(&[0x41, 0xdb, 0x6f, (16 + 16 * (k % 3)) as u8]);
        }
        let ninst = 1 + r.next() % 6;
        for _ in 0..ninst {
            for _ in 0..(r.next() % 3) {
                let p = [0x66, 0xf2, 0xf3, 0x67, 0x2e, 0x64, 0x9b, 0xf0][(r.next() % 8) as usize];
                code.push(p);
            }
            if r.next().is_multiple_of(3) {
                code.push(0x40 | (r.next() % 16) as u8);
            }
            match r.next() % 4 {
                0 | 1 => code.push(0xd8 + (r.next() % 8) as u8),
                2 => {
                    code.push(0x0f);
                    code.push((r.next() % 256) as u8);
                }
                _ => code.push((r.next() % 256) as u8),
            }
            // ModRM, then SIB, displacement and immediate bytes.
            let modrm = (r.next() % 256) as u8;
            code.push(modrm);
            for _ in 0..(r.next() % 6) {
                code.push((r.next() % 256) as u8);
            }
        }
        code.push(0xc3);
        let fcw = (r.next() as u16) & 0x1f7f;
        let mx = (r.next() as u32) & 0xffff;
        let vals: Vec<u64> = (0..6).map(|_| r.next()).collect();
        let regs: Vec<u64> = (0..16)
            .map(|k| match r.next() % 4 {
                0 => DATA + 0x100 + (r.next() % 0x800),
                1 => r.next() % 64,
                2 => r.next(),
                _ => DATA + 0x200 + 8 * k,
            })
            .collect();
        let c2 = code.clone();
        let res = std::panic::catch_unwind(move || {
            for k in 0..c2.len() {
                if let Ok(i) = decode::decode(&c2[k..], BASE) {
                    let _ = disasm::format(&i, BASE);
                }
            }
            let mut fe = X86Frontend::from_code(&c2, BASE);
            let sp = fe.gpr[4];
            for (k, v) in regs.iter().enumerate() {
                if k != 4 {
                    fe.gpr[k] = *v;
                }
            }
            fe.gpr[15] = DATA;
            fe.gpr[4] = sp;
            for k in 0..16 {
                fe.xmm[k] = (vals[k % 6] as u128) << 64 | vals[(k + 1) % 6] as u128;
            }
            fe.mem.write_u16(DATA, fcw);
            fe.mem.write_u32(DATA + 4, mx);
            for k in 0..3u64 {
                fe.mem.write_u64(DATA + 16 + 16 * k, vals[k as usize]);
                fe.mem.write_u16(DATA + 24 + 16 * k, vals[3 + k as usize] as u16);
            }
            let mut v = Vec::new();
            let mut ok = 0u64;
            for _ in 0..40 {
                v.clear();
                match fe.step(&mut v) {
                    Ok(true) => ok += 1,
                    _ => break,
                }
            }
            ok
        });
        if let Ok(k) = res {
            steps += k;
        }
        if res.is_err() {
            fails.push(format!("iter {n}: {:02x?}", code));
            if fails.len() > 20 {
                break;
            }
        }
    }
    assert!(steps > iters, "too few instructions executed: {steps}");
    assert!(fails.is_empty(), "{} panics:\n{}", fails.len(), fails.join("\n"));
}

#[test]
fn rep_string_iterations_follow_the_microop_contract() {
    // rep stosb x3: each iteration is one dynamic instruction whose store
    // writes no register, with the pointer and count updates as ALU
    // micro-ops and a branch back to the instruction while it repeats.
    let (fe, per) = x86_uops(&[0xf3, 0xaa], |fe| {
        fe.gpr[7] = DATA;
        fe.gpr[1] = 3;
        fe.gpr[0] = 0x5a;
    });
    assert_eq!((fe.gpr[1], fe.gpr[7]), (0, DATA + 3));
    let it: Vec<&Vec<MicroOp>> = per.iter().filter(|v| v[0].pc == BASE).collect();
    assert_eq!(it.len(), 3);
    for (k, v) in it.iter().enumerate() {
        let classes: Vec<OpClass> = v.iter().map(|u| u.class).collect();
        assert_eq!(classes, [OpClass::Store, OpClass::IntAlu, OpClass::IntAlu, OpClass::Branch]);
        assert_eq!(v[0].dst_iter().count(), 0, "the store writes no register");
        assert_eq!(v[0].mem.unwrap().addr, DATA + k as u64);
        assert_eq!(v[1].dst_iter().collect::<Vec<_>>(), [7]);
        assert_eq!(v[2].dst_iter().collect::<Vec<_>>(), [1]);
        let b = v[3].branch.unwrap();
        assert_eq!((b.kind, b.taken, b.target), (BranchKind::Cond, k < 2, BASE));
    }
    // A comparing rep also waits for the flags; rcx = 0 exits at once.
    let (_, per) = x86_uops(&[0xf3, 0xa6], |fe| {
        fe.mem.write_bytes(DATA, b"ab");
        fe.mem.write_bytes(DATA + 8, b"aX");
        fe.gpr[6] = DATA;
        fe.gpr[7] = DATA + 8;
        fe.gpr[1] = 5;
    });
    let it: Vec<&Vec<MicroOp>> = per.iter().filter(|v| v[0].pc == BASE).collect();
    assert_eq!(it.len(), 2);
    let last = it[1].last().unwrap();
    assert_eq!(last.src_iter().collect::<Vec<_>>(), [1, REG_RFLAGS]);
    assert!(!last.branch.unwrap().taken);
    let (_, per) = x86_uops(&[0xf3, 0xa4], |fe| fe.gpr[1] = 0);
    let u = &per[0];
    assert_eq!(u.len(), 1);
    assert_eq!(u[0].class, OpClass::Branch);
    assert!(!u[0].branch.unwrap().taken);
}

#[test]
fn address_size_prefix_on_string_ops_and_jecxz() {
    // f3 67 a4: rep movsb with ECX/ESI/EDI; the upper halves are ignored
    // and the registers are written back as 32-bit values.
    let mut fe = x86(&[0xf3, 0x67, 0xa4], |fe| {
        fe.mem.write_bytes(DATA, b"ABCDEFGH");
        fe.gpr[1] = 0x1_0000_0002;
        fe.gpr[6] = 0x5_0000_0000 | DATA;
        fe.gpr[7] = 0x5_0000_0000 | (DATA + 0x100);
    });
    let mut b = [0u8; 4];
    fe.mem.read_bytes(DATA + 0x100, &mut b);
    assert_eq!(&b, b"AB\0\0");
    assert_eq!((fe.gpr[1], fe.gpr[6], fe.gpr[7]), (0, DATA + 2, DATA + 0x102));
    // ECX = 0 with RCX != 0: the 32-bit rep does nothing.
    let fe = x86(&[0xf3, 0x67, 0xaa], |fe| {
        fe.gpr[1] = 0x1_0000_0000;
        fe.gpr[7] = DATA;
    });
    assert_eq!((fe.gpr[1], fe.gpr[7]), (0x1_0000_0000, DATA));
    // 67 e3: jecxz tests ECX only (taken when RCX = 1 << 32); plain jrcxz
    // tests all of RCX.
    let (_, per) = x86_uops(&[0x67, 0xe3, 0x00], |fe| fe.gpr[1] = 1 << 32);
    assert!(per[0][0].branch.unwrap().taken);
    let (_, per) = x86_uops(&[0xe3, 0x00], |fe| fe.gpr[1] = 1 << 32);
    assert!(!per[0][0].branch.unwrap().taken);
}

#[test]
fn roi_marker_syscall_as_simpipe_roi_h_emits_it() {
    // simpipe_roi.h on x86-64: syscall with rax = 0x5150 and the flag in rdi.
    let h = include_str!("../../../../../examples/third_party/simpipe_roi.h");
    assert!(h.contains("__x86_64__") && h.contains("0x5150L"), "the header marks x86-64 too");
    let fe = x86(
        &[
            0xb8, 0x50, 0x51, 0, 0, // mov eax, 0x5150
            0xbf, 1, 0, 0, 0, // mov edi, 1
            0x0f, 0x05, // syscall
            0xb8, 0x50, 0x51, 0, 0, // mov eax, 0x5150
            0x31, 0xff, // xor edi, edi
            0x0f, 0x05, // syscall
        ],
        |_| {},
    );
    let ev: Vec<bool> = Frontend::roi_events(&fe).iter().map(|e| e.1).collect();
    assert_eq!(ev, [true, false]);
}

#[test]
fn x87_memory_operand_nans_and_denormals_follow_the_priority_rules() {
    const QNAN: [u8; 10] = [0, 0, 0, 0, 0, 0, 0, 0xc0, 0xff, 0xff]; // the indefinite
    const SNAN: [u8; 10] = [1, 0, 0, 0, 0, 0, 0, 0x80, 0xff, 0x7f];
    // fld tbyte [rbx]; <op> [rbx+16]; fstp tbyte [rbx+32]. Returns the
    // result and the exception flags.
    let run = |st0: [u8; 10], op: &[u8], m: u64| {
        let mut code = vec![0xdb, 0x2b];
        code.extend_from_slice(op);
        code.extend_from_slice(&[0xdb, 0x7b, 0x20]);
        let mut fe = x86(&code, |fe| {
            fe.gpr[3] = DATA;
            fe.mem.write_bytes(DATA, &st0);
            fe.mem.write_u64(DATA + 16, m);
        });
        let mut b = [0u8; 10];
        fe.mem.read_bytes(DATA + 32, &mut b);
        (F80::from_bytes(&b), fe.fpu.status() & 0x3f)
    };
    let fadd_m32 = [0xd8, 0x43, 0x10];
    let fmul_m64 = [0xdc, 0x4b, 0x10];
    let fsubr_m32 = [0xd8, 0x6b, 0x10];
    // A QNaN in ST(0) wins over a signalling NaN operand (SDM table 4-7);
    // the operand still raises IE.
    let qnan = F80::from_bytes(&QNAN);
    assert_eq!(run(QNAN, &fadd_m32, 0x7f80_0001), (qnan, 0x01));
    assert_eq!(run(QNAN, &fmul_m64, 0x7ff0_0000_0000_0001), (qnan, 0x01));
    assert_eq!(run(QNAN, &fsubr_m32, 0x7f80_0001), (qnan, 0x01));
    // Two quiet NaNs: the larger significand.
    assert_eq!(run(QNAN, &fadd_m32, 0x7fc0_0001), (F80::new(false, 0x7fff, 0xc000_0100_0000_0000), 0));
    // A NaN operand takes priority over the denormal-operand exception.
    let quiet_snan = F80::new(false, 0x7fff, 0xc000_0000_0000_0001);
    assert_eq!(run(SNAN, &fadd_m32, 1), (quiet_snan, 0x01));
    assert_eq!(run(QNAN, &fmul_m64, 1), (qnan, 0));
    // A denormal with an ordinary ST(0) raises DE.
    let one = [0, 0, 0, 0, 0, 0, 0, 0x80, 0xff, 0x3f];
    assert_eq!(run(one, &fmul_m64, 1).1 & 0x03, 0x02);
}

#[test]
fn x86_instructions_over_15_bytes_fault() {
    // Ten CS prefixes, then add rax, 1 (REX.W 05 imm32): 16 bytes.
    let mut long = vec![0x2e; 10];
    long.extend_from_slice(&[0x48, 0x05, 0x01, 0x00, 0x00, 0x00]);
    assert!(matches!(x86_err(&long, |_| {}), SimError::IllegalInstruction { .. }));
    // Nine prefixes: 15 bytes, which is allowed.
    let fe = x86(&long[1..], |_| {});
    assert_eq!(fe.gpr[0], 1);
}

#[test]
fn legacy_sse_m128_operands_must_be_aligned() {
    let at = |off: u64| move |fe: &mut X86Frontend| fe.gpr[3] = DATA + off;
    let gp = |code: &[u8]| {
        let e = x86_err(code, at(8));
        assert!(e.to_string().contains("#GP") && e.to_string().contains("misaligned"), "{code:x?}: {e}");
    };
    gp(&[0x0f, 0x28, 0x03]); // movaps xmm0, [rbx]
    gp(&[0x66, 0x0f, 0x29, 0x03]); // movapd [rbx], xmm0
    gp(&[0x66, 0x0f, 0x6f, 0x03]); // movdqa xmm0, [rbx]
    gp(&[0x0f, 0x2b, 0x03]); // movntps [rbx], xmm0
    gp(&[0x0f, 0x58, 0x03]); // addps xmm0, [rbx]
    gp(&[0x66, 0x0f, 0xfe, 0x03]); // paddd xmm0, [rbx]
    gp(&[0x66, 0x0f, 0xef, 0x03]); // pxor xmm0, [rbx]
    gp(&[0x66, 0x0f, 0x70, 0x03, 0x1b]); // pshufd xmm0, [rbx], 0x1b
    gp(&[0x66, 0x0f, 0x60, 0x03]); // punpcklbw xmm0, [rbx]
                                   // Unaligned moves, scalar and 64-bit operands may be anywhere.
    for code in [
        &[0x0f, 0x10, 0x03][..],   // movups xmm0, [rbx]
        &[0x66, 0x0f, 0x11, 0x03], // movupd [rbx], xmm0
        &[0xf3, 0x0f, 0x6f, 0x03], // movdqu xmm0, [rbx]
        &[0xf3, 0x0f, 0x58, 0x03], // addss xmm0, [rbx]
        &[0xf2, 0x0f, 0x10, 0x03], // movsd xmm0, [rbx]
        &[0x0f, 0x5a, 0x03],       // cvtps2pd xmm0, [rbx]
        &[0x0f, 0x12, 0x03],       // movlps xmm0, [rbx]
        &[0x66, 0x0f, 0x2f, 0x03], // comisd xmm0, [rbx]
    ] {
        let mut fe = X86Frontend::from_code(code, BASE);
        at(8)(&mut fe);
        let mut v = Vec::new();
        fe.step(&mut v).unwrap_or_else(|e| panic!("{code:x?}: {e}"));
    }
    // Aligned operands are fine.
    let fe = x86(&[0x66, 0x0f, 0xfe, 0x03], |fe| {
        fe.gpr[3] = DATA;
        fe.mem.write_u32(DATA, 7);
    });
    assert_eq!(fe.xmm[0] as u32, 7);
}

#[test]
fn full_width_sse_moves_disassemble_with_their_own_names() {
    for (code, want) in [
        (&[0x0f, 0x28, 0x03][..], "movaps xmm0, xmmword ptr [rbx]"),
        (&[0x66, 0x0f, 0x29, 0x03], "movapd xmmword ptr [rbx], xmm0"),
        (&[0x0f, 0x10, 0x03], "movups xmm0, xmmword ptr [rbx]"),
        (&[0x66, 0x0f, 0x11, 0x03], "movupd xmmword ptr [rbx], xmm0"),
        (&[0x66, 0x0f, 0x6f, 0xc1], "movdqa xmm0, xmm1"),
        (&[0xf3, 0x0f, 0x7f, 0x03], "movdqu xmmword ptr [rbx], xmm0"),
        (&[0x66, 0x0f, 0xe7, 0x03], "movntdq xmmword ptr [rbx], xmm0"),
        (&[0x0f, 0x2b, 0x03], "movntps xmmword ptr [rbx], xmm0"),
    ] {
        let mut fe = X86Frontend::from_code(code, BASE);
        assert_eq!(fe.disasm(BASE).0, want, "{code:x?}");
    }
}

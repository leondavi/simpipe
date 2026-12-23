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

#[test]
fn unsupported_reports_error() {
    // x87 fld1 (d9 e8) is outside the supported subset.
    let mut fe = X86Frontend::from_code(&[0xd9, 0xe8, 0xc3], BASE);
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
    // Rounding modes other than round-to-nearest, FTZ and DAZ are not modelled.
    for v in [0x7f80u64, 0x9f80, 0x1fc0] {
        let e = x86_err(&[0x0f, 0xae, 0x13], |fe| {
            fe.gpr[3] = DATA;
            fe.mem.write_u64(DATA, v);
        });
        assert!(matches!(e, SimError::Unsupported { .. }), "{v:#x}: {e}");
    }
    // Reserved MXCSR bits raise #GP.
    let e = x86_err(&[0x0f, 0xae, 0x13], |fe| {
        fe.gpr[3] = DATA;
        fe.mem.write_u64(DATA, 0x1_1f80);
    });
    assert!(format!("{e}").contains("#GP"), "{e}");
    // fxsave / xsave state saves are not supported: clear error, not silent nop.
    for code in [[0x0f, 0xae, 0x03], [0x0f, 0xae, 0x0b], [0x0f, 0xae, 0x23]] {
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
    // Leaf 7 and the extended leaves report nothing beyond the maximum.
    let fe = x86(&[0x0f, 0xa2], |fe| {
        fe.gpr[0] = 7;
        fe.gpr[1] = 0;
    });
    assert_eq!((fe.gpr[0], fe.gpr[3], fe.gpr[1], fe.gpr[2]), (0, 0, 0, 0));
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

/// Compile C to an x86-64 relocatable object with SIMPIPE_CLANG (skipped when unset).
fn compile_x86_object(src: &str, flags: &[&str]) -> Option<Vec<u8>> {
    let cc = std::env::var("SIMPIPE_CLANG").ok()?;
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

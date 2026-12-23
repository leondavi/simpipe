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

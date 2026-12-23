//! Built-in demo programs so the app is useful with zero files on disk.

pub struct Demo {
    pub name: &'static str,
    pub about: &'static str,
    pub kind: DemoKind,
    pub tags: &'static [&'static str],
    pub source: &'static str,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum DemoKind {
    RiscvAsm,
    Simt,
}

pub const DEMOS: &[Demo] = &[
    Demo {
        name: "ILP: dependent vs independent",
        about: "A dependent add chain followed by the same work spread over 8 registers — watch IPC jump.",
        kind: DemoKind::RiscvAsm,
        tags: &["ILP", "Out-of-order"],
        source: r#"# Phase 1: one long dependency chain (IPC ~1).
# Phase 2: eight independent chains (IPC limited by machine width).
.text
_start:
    li t6, 3000
chain:
    addi a0, a0, 1
    addi a0, a0, 1
    addi a0, a0, 1
    addi a0, a0, 1
    addi a0, a0, 1
    addi a0, a0, 1
    addi a0, a0, 1
    addi a0, a0, 1
    addi t6, t6, -1
    bnez t6, chain
    li t6, 3000
wide:
    addi a0, a0, 1
    addi a1, a1, 1
    addi a2, a2, 1
    addi a3, a3, 1
    addi a4, a4, 1
    addi a5, a5, 1
    addi a6, a6, 1
    addi a7, a7, 1
    addi t6, t6, -1
    bnez t6, wide
    li a0, 0
    li a7, 93
    ecall
"#,
    },
    Demo {
        name: "Branchy: unpredictable branches",
        about: "A xorshift random bit drives a branch: ~50% mispredictions show up as bad speculation.",
        kind: DemoKind::RiscvAsm,
        tags: &["Branch prediction"],
        source: r#"# Data-dependent branch on a pseudo-random bit.
.text
_start:
    li a0, 88172645463325252
    li t6, 20000
loop:
    slli t0, a0, 13
    xor a0, a0, t0
    srli t0, a0, 7
    xor a0, a0, t0
    slli t0, a0, 17
    xor a0, a0, t0
    andi t1, a0, 1
    beqz t1, skip
    addi a1, a1, 1
skip:
    addi t6, t6, -1
    bnez t6, loop
    li a0, 0
    li a7, 93
    ecall
"#,
    },
    Demo {
        name: "Pointer chase: memory latency",
        about: "Builds a 4 MiB linked ring with a large stride, then chases it: dominated by DRAM latency.",
        kind: DemoKind::RiscvAsm,
        tags: &["Memory", "Latency"],
        source: r#"# Build a ring of 64 KiB nodes spaced 4160 bytes apart, then chase it.
.text
_start:
    li s0, 0x40000000      # base of a large region
    li s1, 1000            # nodes
    li s2, 4160            # stride (defeats spatial locality)
    mv t0, s0
    li t1, 0
build:
    add t2, t0, s2
    sd t2, 0(t0)
    mv t0, t2
    addi t1, t1, 1
    blt t1, s1, build
    sd s0, 0(t0)           # close the ring
    li t6, 20000
    mv a0, s0
chase:
    ld a0, 0(a0)
    addi t6, t6, -1
    bnez t6, chase
    li a0, 0
    li a7, 93
    ecall
"#,
    },
    Demo {
        name: "Store-to-load forwarding",
        about: "Stores immediately reloaded from the same address: watch store-to-load forwards in the dashboard.",
        kind: DemoKind::RiscvAsm,
        tags: &["Memory", "Forwarding"],
        source: r#".text
_start:
    addi sp, sp, -64
    li t6, 10000
loop:
    addi a1, a1, 3
    sd a1, 0(sp)
    ld a2, 0(sp)
    add a3, a3, a2
    sw a3, 8(sp)
    lw a4, 8(sp)
    xor a5, a5, a4
    addi t6, t6, -1
    bnez t6, loop
    li a0, 0
    li a7, 93
    ecall
"#,
    },
    Demo {
        name: "GPU: vector add",
        about: "c[i] = a[i] + b[i] — the hello world of SIMT.",
        kind: DemoKind::Simt,
        tags: &["GPU", "SIMT"],
        source: r#"// c[i] = a[i] + b[i]; params: a, b, c, n
.kernel vector_add
    ld.param r0, [0]        // a
    ld.param r1, [1]        // b
    ld.param r2, [2]        // c
    ld.param r3, [3]        // n
    mov r4, %ctaid.x
    mov r5, %ntid.x
    mov r6, %tid.x
    mad.lo.u32 r7, r4, r5, r6  // global thread index
    setp.ge.u32 p0, r7, r3
    @p0 exit
    shl r8, r7, 2
    add r9, r0, r8
    add r10, r1, r8
    add r11, r2, r8
    ld.global.f32 r12, [r9]
    ld.global.f32 r13, [r10]
    add.f32 r14, r12, r13
    st.global.f32 [r11], r14
    exit
"#,
    },
];

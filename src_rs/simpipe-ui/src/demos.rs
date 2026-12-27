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
        about: "Links 2048 nodes spread over 32 MiB in a scrambled order, then chases them: every load waits for DRAM.",
        kind: DemoKind::RiscvAsm,
        tags: &["Memory", "Latency"],
        source: r#"# Build a ring of 2048 nodes, one every 16 KiB: a 32 MiB span, larger
# than the L3 of every preset. The nodes share their offset in the page,
# so they compete for a few sets of each cache and do not fit in any
# level. The ring is linked in a scrambled order (an LCG that visits
# every index once), so the stride prefetchers find no pattern. Then
# chase it for two laps: each load needs the address the previous one
# returned, so the misses cannot overlap.
.text
_start:
    li s0, 0x40000000      # base of the ring
    li s1, 2047            # index mask (2048 nodes)
    li s2, 1029            # next = (1029 * i + 1) mod 2048: a full cycle
    li t0, 0               # i = 0
    li t3, 2048
build:
    mul t1, t0, s2
    addi t1, t1, 1
    and t1, t1, s1         # next index
    slli t2, t0, 14
    add t2, t2, s0         # node i
    slli t4, t1, 14
    add t4, t4, s0         # node next
    sd t4, 0(t2)
    mv t0, t1
    addi t3, t3, -1
    bnez t3, build         # back at i = 0: the ring is closed
    li t6, 4096            # two laps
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
    ld.arg r0, [0]          // a
    ld.arg r1, [1]          // b
    ld.arg r2, [2]          // c
    ld.arg r3, [3]          // n
    mov r4, %wgid.x
    mov r5, %wgsize.x
    mov r6, %lid.x
    mad.u32 r7, r4, r5, r6     // global thread index
    cmp.ge.u32 p0, r7, r3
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

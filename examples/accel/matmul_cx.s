# matmul_cx.s -- a 4x4 int8 MAC array reached by the custom instruction `cx`.
#
# C (4x4 int32) += A (4x16 int8) x B (16x4 int8), REPS times, on the unit in
# slot 0 (`builtin:mac_array` or a Python component with the same interface),
# then the same product with scalar instructions as the reference. Exits 0
# and prints "ok" when they agree.
#
#   simpipe run examples/accel/matmul_cx.s -c examples/accel/mac_soc.toml
#
# Operands of `cx.0.0` (mma): rs1 = A, rs2 = B, and through `cx.setarg.0`:
# arg0 = row stride of A, arg1 = row stride of B, arg2 = C, arg3 = row
# stride of C (bytes; 0 = dense rows). `cx.0.1 x0, rs1, rs2` (zero) clears C.
    .equ M, 4
    .equ N, 4
    .equ K, 16
    .equ REPS, 64
    .text
_start:
    # A[i] = 3*i + 1, B[i] = 100 - 5*i (as int8).
    la   s0, mat_a
    la   s1, mat_b
    li   t0, 0
    li   t1, M*K
1:  slli t2, t0, 1
    add  t2, t2, t0
    addi t2, t2, 1
    add  t3, s0, t0
    sb   t2, 0(t3)
    li   t2, 100
    slli t4, t0, 2
    add  t4, t4, t0
    sub  t2, t2, t4
    add  t3, s1, t0
    sb   t2, 0(t3)
    addi t0, t0, 1
    blt  t0, t1, 1b

    # The MAC array: dense A and B, C at mat_c.
    la   s2, mat_c
    li   t0, K
    cx.setarg.0 t0, 0          # row stride of A: K bytes
    li   t0, N
    cx.setarg.0 t0, 1          # row stride of B: N bytes
    cx.setarg.0 s2, 2          # C
    li   t0, N*4
    cx.setarg.0 t0, 3          # row stride of C: N int32
    li   t0, N*4
    cx.0.1 x0, s2, t0          # C = 0
    li   s3, REPS
2:  cx.0.0 x0, s0, s1          # C += A x B
    addi s3, s3, -1
    bnez s3, 2b

    # Reference: REPS * (A x B), element by element.
    li   s4, 0                 # i
3:  li   s5, 0                 # j
4:  li   t5, 0                 # sum
    li   t6, 0                 # k
5:  li   t0, K
    mul  t1, s4, t0
    add  t1, t1, t6
    add  t1, t1, s0
    lb   t2, 0(t1)             # A[i][k]
    li   t0, N
    mul  t1, t6, t0
    add  t1, t1, s5
    add  t1, t1, s1
    lb   t3, 0(t1)             # B[k][j]
    mul  t2, t2, t3
    addw t5, t5, t2
    addi t6, t6, 1
    li   t0, K
    blt  t6, t0, 5b
    li   t0, REPS
    mulw t5, t5, t0
    li   t0, N
    mul  t1, s4, t0
    add  t1, t1, s5
    slli t1, t1, 2
    add  t1, t1, s2
    lw   t2, 0(t1)             # C[i][j]
    bne  t2, t5, fail
    addi s5, s5, 1
    li   t0, N
    blt  s5, t0, 4b
    addi s4, s4, 1
    li   t0, M
    blt  s4, t0, 3b

    li   a0, 1
    la   a1, ok
    li   a2, 3
    li   a7, 64                # write(1, "ok\n", 3)
    ecall
    li   a0, 0
    li   a7, 93
    ecall
fail:
    li   a0, 1
    li   a7, 93
    ecall

    .data
ok: .ascii "ok\n"
    .balign 64
mat_a: .zero M*K
mat_b: .zero K*N
mat_c: .zero M*N*4

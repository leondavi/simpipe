# dot_cx.s -- an int32 dot-product unit reached by `cx`.
#
# Dot products of two 64-element int32 vectors on the unit in slot 1
# (`builtin:dot`, dtype "i32"), checked against a scalar loop. Exits 0 and
# prints "ok" when they agree.
#
#   simpipe run examples/accel/dot_cx.s -c examples/accel/dot_unit.toml
#
# Operands of `cx.1.0 rd, rs1, rs2`: rs1 = a, rs2 = b, and arg0 (set with
# `cx.setarg.1`) = the length; rd = the sum (wrapping 64-bit).
    .equ LEN, 64
    .equ REPS, 32
    .text
_start:
    # a[i] = 7*i - 100, b[i] = 3 - 2*i
    la   s0, va
    la   s1, vb
    li   t0, 0
1:  li   t1, 7
    mul  t1, t1, t0
    addi t1, t1, -100
    slli t2, t0, 2
    add  t3, s0, t2
    sw   t1, 0(t3)
    li   t1, 3
    slli t4, t0, 1
    sub  t1, t1, t4
    add  t3, s1, t2
    sw   t1, 0(t3)
    addi t0, t0, 1
    li   t1, LEN
    blt  t0, t1, 1b

    li   t0, LEN
    cx.setarg.1 t0, 0          # arg0 = length
    li   s3, REPS
    li   s4, 0
2:  cx.1.0 t5, s0, s1          # t5 = a . b
    add  s4, s4, t5
    addi s3, s3, -1
    bnez s3, 2b

    # Reference.
    li   t0, 0
    li   s5, 0
3:  slli t2, t0, 2
    add  t3, s0, t2
    lw   t1, 0(t3)
    add  t3, s1, t2
    lw   t4, 0(t3)
    mul  t1, t1, t4
    add  s5, s5, t1
    addi t0, t0, 1
    li   t1, LEN
    blt  t0, t1, 3b
    li   t1, REPS
    mul  s5, s5, t1
    bne  s4, s5, fail

    li   a0, 1
    la   a1, ok
    li   a2, 3
    li   a7, 64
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
va: .zero LEN*4
vb: .zero LEN*4

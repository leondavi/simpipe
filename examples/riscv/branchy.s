# branchy.s -- branch prediction demo.
#
# A loop whose inner branch follows a pseudo-random bit (xorshift64), followed
# by a loop whose branch has a short periodic pattern. Predictors with global
# history (gshare, TAGE) learn the periodic branch; nothing can learn the
# random one. Compare:
#   simpipe run examples/riscv/branchy.s -s bpred.kind=bimodal
#   simpipe run examples/riscv/branchy.s -s bpred.kind=tage
#   simpipe run examples/riscv/branchy.s -s bpred.kind=perfect
    .text
_start:
    li   a0, 88172645463325252
    li   t6, 5000
random:
    slli t0, a0, 13
    xor  a0, a0, t0
    srli t0, a0, 7
    xor  a0, a0, t0
    slli t0, a0, 17
    xor  a0, a0, t0
    andi t1, a0, 1
    beqz t1, 1f
    addi a1, a1, 1
1:  addi t6, t6, -1
    bnez t6, random

    li   t6, 5000
    li   t2, 0
periodic:                   # taken, taken, not-taken, taken, not-taken (period 5)
    addi t2, t2, 1
    li   t3, 5
    blt  t2, t3, 2f
    li   t2, 0
2:  andi t4, t2, 1
    beqz t4, 3f
    addi a2, a2, 1
3:  addi t6, t6, -1
    bnez t6, periodic

    li   a0, 0
    li   a7, 93
    ecall

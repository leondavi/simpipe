# dep_chain.s -- instruction-level parallelism demo.
#
# Two loops with the same instruction count: the first is one long chain of
# dependent adds (IPC <= 1 on any machine), the second spreads the work over
# eight independent registers (IPC approaches the machine width on an
# out-of-order core). Compare with:
#   simpipe run examples/riscv/dep_chain.s -p inorder-scalar
#   simpipe run examples/riscv/dep_chain.s -p ooo-medium
    .text
_start:
    li   t6, 2000
chain:                      # 8 dependent adds per iteration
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

    li   t6, 2000
indep:                      # 8 independent adds per iteration
    addi a1, a1, 1
    addi a2, a2, 1
    addi a3, a3, 1
    addi a4, a4, 1
    addi a5, a5, 1
    addi a6, a6, 1
    addi s1, s1, 1
    addi s2, s2, 1
    addi t6, t6, -1
    bnez t6, indep

    li   a0, 0
    li   a7, 93             # exit
    ecall

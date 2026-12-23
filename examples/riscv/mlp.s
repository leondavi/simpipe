# mlp.s -- memory-level parallelism: why big out-of-order windows matter.
#
# Loads from pseudo-random addresses in a 64 MiB region. Addresses come from
# an LCG, not from previous loads, so the misses are independent: a larger
# ROB/LQ (and more L1D MSHRs) keeps more misses in flight and IPC grows with
# the window -- until MSHRs or DRAM bandwidth saturate.
#   simpipe sweep examples/riscv/mlp.s --param ooo.rob_size=32,64,128,256,512
    .text
_start:
    li   s0, 0x40000000     # region base
    li   s1, 0x3ffffc0      # 64 MiB mask, 64-byte aligned
    li   s2, 6364136223846793005
    li   s3, 1442695040888963407
    li   a0, 12345          # LCG state
    li   t6, 20000
loop:
    mul  a0, a0, s2         # a0 = a0 * A + C
    add  a0, a0, s3
    srli t0, a0, 20
    and  t0, t0, s1
    add  t0, t0, s0
    ld   t1, 0(t0)          # independent miss
    add  a1, a1, t1
    addi t6, t6, -1
    bnez t6, loop

    li   a0, 0
    li   a7, 93
    ecall

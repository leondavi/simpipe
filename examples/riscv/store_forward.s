# store_forward.s -- memory disambiguation demo.
#
# Each iteration stores to a slot whose address depends on a slow divide and
# then loads from the same slot. With `ooo.mem_dep=store_sets` the load first
# speculates past the store, causing memory-order violations (squash and
# re-fetch) until the store-set predictor learns the pair; `conservative`
# never violates but waits for every older store address; `oracle` is the
# upper bound.
#   simpipe run examples/riscv/store_forward.s -s ooo.mem_dep=store_sets
#   simpipe run examples/riscv/store_forward.s -s ooo.mem_dep=conservative
    .text
_start:
    addi sp, sp, -64
    li   t3, 0
    li   t4, 1
    li   t6, 3000
loop:
    div  t2, t3, t4         # slow: t2 = 0
    add  t5, sp, t2
    sd   t6, 0(t5)          # store address resolves late
    ld   a2, 0(sp)          # same address, ready early
    add  a3, a3, a2
    addi t6, t6, -1
    bnez t6, loop

    li   a0, 0
    li   a7, 93
    ecall

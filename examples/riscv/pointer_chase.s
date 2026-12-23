# pointer_chase.s -- memory latency vs. memory-level parallelism.
#
# Builds a linked list whose nodes are 4 KiB apart (32 MiB footprint, larger
# than every cache), then walks it. Each load depends on the previous one, so
# the core cannot overlap the misses: without prefetching the runtime is
# ~ hops x memory latency. The constant stride is caught by the L1D stride
# prefetcher -- disable it to see the raw latency:
#   simpipe run examples/riscv/pointer_chase.s
#   simpipe run examples/riscv/pointer_chase.s -s mem.l1d.prefetcher='{"kind":"none"}'
    .text
_start:
    li   s0, 0x40000000     # list base
    li   s1, 4096           # node stride
    li   s2, 8192           # nodes (32 MiB footprint)
    mv   t0, s0
    mv   t1, s2
build:
    add  t2, t0, s1         # next node address
    sd   t2, 0(t0)
    mv   t0, t2
    addi t1, t1, -1
    bnez t1, build
    sd   s0, 0(t0)          # close the ring

    li   t6, 20000          # hops
    mv   a0, s0
walk:
    ld   a0, 0(a0)
    addi t6, t6, -1
    bnez t6, walk

    li   a0, 0
    li   a7, 93
    ecall

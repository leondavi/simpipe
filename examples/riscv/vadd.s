# vadd.s -- a strip-mined RISC-V vector loop: c[i] = a[i] + 3 * b[i].
#
# vsetvli returns how many elements fit this pass, so the same code runs at
# every VLEN. Compare register lengths and vector datapath widths:
#   simpipe run examples/riscv/vadd.s -s vector.vlen=128
#   simpipe run examples/riscv/vadd.s -s vector.vlen=512
#   simpipe run examples/riscv/vadd.s -s vector.vlen=512 -s vector.datapath_bits=256
# The exit code is the sum of the results mod 256 (the same at every VLEN).
    .text
_start:
    la   a1, a
    la   a2, b
    li   a0, 1000
    li   t2, 0
init:                                  # a[i] = i, b[i] = 2 * i
    slli t3, t2, 2
    add  t4, a1, t3
    sw   t2, 0(t4)
    add  t4, a2, t3
    slli t5, t2, 1
    sw   t5, 0(t4)
    addi t2, t2, 1
    blt  t2, a0, init
loop:
    vsetvli t0, a0, e32, m4, ta, ma    # t0 = elements this pass
    vle32.v  v8, (a1)
    vle32.v  v16, (a2)
    vsll.vi  v24, v16, 1               # 2 * b
    vadd.vv  v16, v16, v24             # 3 * b
    vadd.vv  v8, v8, v16
    vse32.v  v8, (a1)
    slli t1, t0, 2
    add  a1, a1, t1
    add  a2, a2, t1
    sub  a0, a0, t0
    bnez a0, loop
    # Sum the results with a vector reduction.
    la   a1, a
    li   a0, 1000
    vsetivli zero, 1, e32, m1, ta, ma
    vmv.s.x  v4, zero
sum:
    vsetvli t0, a0, e32, m4, ta, ma
    vle32.v  v8, (a1)
    vredsum.vs v4, v8, v4
    slli t1, t0, 2
    add  a1, a1, t1
    sub  a0, a0, t0
    bnez a0, sum
    vmv.x.s  a0, v4
    andi a0, a0, 255
    li   a7, 93
    ecall
    .data
    .align 4
a:  .zero 4000
b:  .zero 4000

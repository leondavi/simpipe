# hello.s -- minimal Linux user-mode program using the built-in assembler.
#   simpipe run examples/riscv/hello.s
    .text
_start:
    li   a0, 1              # fd = stdout
    la   a1, msg
    li   a2, 20             # length
    li   a7, 64             # write
    ecall
    li   a0, 0
    li   a7, 93             # exit
    ecall

    .data
msg:
    .string "Hello from simpipe!\n"

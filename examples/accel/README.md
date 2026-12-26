# Custom units (`cx`)

Examples of CPU custom units: hardware blocks reached by the RISC-V custom-0
instruction `cx` (see the guide's chapter on custom architectures).

| File | What |
|---|---|
| `matmul_cx.s` | 4x4x16 int8 MAC array (`builtin:mac_array`, slot 0) against a scalar reference |
| `dot_cx.s` | int32 dot-product unit (`builtin:dot`, slot 1) |
| `mac_soc.toml`, `dot_unit.toml` | architectures that run them |
| `simpipe_cx.h` | `SIMPIPE_CX`, `SIMPIPE_CX_SETARG`, `SIMPIPE_CX_FENCE` for C, with the `SIMPIPE_CX` system call for x86-64 |
| `matmul_cx.c` | a tiled matrix multiply in C (needs a RISC-V toolchain with `.insn`) |

```
simpipe run examples/accel/matmul_cx.s -c examples/accel/mac_soc.toml
simpipe run examples/accel/dot_cx.s -c examples/accel/dot_unit.toml
```

Instruction forms (`funct3` = slot, `funct7` = function):

| Assembly | Meaning |
|---|---|
| `cx.<slot>.<func> rd, rs1, rs2` | call function 0..123 of the unit in the slot |
| `cx.setarg.<slot> rs1, <n>` | argument register n (0..7) of the slot = rs1 |
| `cx.fence.<slot>` | wait for the slot's queued operations (serializing) |
| `.insn r CUSTOM_0, <slot>, <func>, rd, rs1, rs2` | the GNU form of any of them |

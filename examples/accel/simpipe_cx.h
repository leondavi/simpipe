/* simpipe_cx.h -- call the custom units of a simulated core from C.
 *
 * A configuration lists up to four custom units (custom.units), one per
 * slot 0..3: built-in units (builtin:mac_array, builtin:dot) or Python
 * components. A program reaches them with the RISC-V custom-0 instruction
 * `cx` (timed like any other instruction, on the unit's own functional-unit
 * pool):
 *
 *   SIMPIPE_CX(slot, func, a, b)    call function `func` (0..123) of the unit
 *                                   in `slot` with rs1 = a, rs2 = b; returns rd.
 *   SIMPIPE_CX_SETARG(slot, n, v)   set argument register n (0..7) of the
 *                                   slot (addresses, strides, lengths).
 *   SIMPIPE_CX_FENCE(slot)          wait for the slot's queued operations;
 *                                   read their outputs only after it.
 *
 * `slot`, `func` and `n` must be integer constants. Programs for x86-64 (or
 * any target without the instruction) use the system call instead, which
 * has the same effect and the timing of a system call:
 *
 *   SIMPIPE_CX_SYSCALL(slot, func, a, b)   returns rd, or -ENODEV (-19)
 *                                          for an empty slot; func 127 is
 *                                          setarg (a = value, b = n), 126
 *                                          is fence.
 *
 * Build for RISC-V with a toolchain that knows `.insn` (GNU as, or clang
 * through `zig cc -target riscv64-linux-musl`).
 */
#ifndef SIMPIPE_CX_H
#define SIMPIPE_CX_H

#define SIMPIPE_CX_NR 0x5170
#define SIMPIPE_CX_FUNC_FENCE 126
#define SIMPIPE_CX_FUNC_SETARG 127

static inline long simpipe_cx_syscall(long slot, long func, long a, long b) {
#if defined(__riscv)
    register long r0 __asm__("a0") = slot;
    register long r1 __asm__("a1") = func;
    register long r2 __asm__("a2") = a;
    register long r3 __asm__("a3") = b;
    register long r7 __asm__("a7") = SIMPIPE_CX_NR;
    __asm__ volatile("ecall" : "+r"(r0) : "r"(r1), "r"(r2), "r"(r3), "r"(r7) : "memory");
    return r0;
#elif defined(__x86_64__)
    long ret;
    register long r10 __asm__("r10") = b;
    __asm__ volatile("syscall"
                     : "=a"(ret)
                     : "a"((long)SIMPIPE_CX_NR), "D"(slot), "S"(func), "d"(a), "r"(r10)
                     : "rcx", "r11", "memory");
    return ret;
#else
#error "simpipe_cx.h supports RISC-V (rv64) and x86-64"
#endif
}

#define SIMPIPE_CX_SYSCALL(slot, func, a, b) simpipe_cx_syscall((slot), (func), (long)(a), (long)(b))

#if defined(__riscv)
#define SIMPIPE_CX_STR_(x) #x
#define SIMPIPE_CX_STR(x) SIMPIPE_CX_STR_(x)

#define SIMPIPE_CX(slot, func, a, b)                                                                   \
    __extension__({                                                                                    \
        long simpipe_cx_rd_;                                                                           \
        __asm__ volatile(".insn r 0x0b, " SIMPIPE_CX_STR(slot) ", " SIMPIPE_CX_STR(func) ", %0, %1, %2" \
                         : "=r"(simpipe_cx_rd_)                                                        \
                         : "r"((long)(a)), "r"((long)(b))                                              \
                         : "memory");                                                                  \
        simpipe_cx_rd_;                                                                                \
    })

#define SIMPIPE_CX_SETARG(slot, n, v)                                                                    \
    __asm__ volatile(".insn r 0x0b, " SIMPIPE_CX_STR(slot) ", 127, x0, %0, x" SIMPIPE_CX_STR(n)::"r"( \
        (long)(v))                                                                                       \
                     : "memory")

#define SIMPIPE_CX_FENCE(slot) __asm__ volatile(".insn r 0x0b, " SIMPIPE_CX_STR(slot) ", 126, x0, x0, x0" ::: "memory")
#else
#define SIMPIPE_CX(slot, func, a, b) SIMPIPE_CX_SYSCALL(slot, func, a, b)
#define SIMPIPE_CX_SETARG(slot, n, v) ((void)SIMPIPE_CX_SYSCALL(slot, SIMPIPE_CX_FUNC_SETARG, v, n))
#define SIMPIPE_CX_FENCE(slot) ((void)SIMPIPE_CX_SYSCALL(slot, SIMPIPE_CX_FUNC_FENCE, 0, 0))
#endif

#endif /* SIMPIPE_CX_H */

/* Region-of-interest markers understood by simpipe (simulate only the ROI
 * with `-s sim.roi_only=true`): the simpipe system call 0x5150 with 1 (begin)
 * or 0 (end), on RISC-V and on x86-64. Outside simpipe the system call fails
 * with ENOSYS and changes nothing. */
#ifndef SIMPIPE_ROI_H
#define SIMPIPE_ROI_H
static inline void simpipe_roi(long on) {
#if defined(__riscv)
    register long a0 __asm__("a0") = on;
    register long a7 __asm__("a7") = 0x5150;
    __asm__ volatile("ecall" : "+r"(a0) : "r"(a7) : "memory");
#elif defined(__x86_64__)
    long ret;
    __asm__ volatile("syscall" : "=a"(ret) : "a"(0x5150L), "D"(on) : "rcx", "r11", "memory");
    (void)ret;
#else
    (void)on;
#endif
}
#endif

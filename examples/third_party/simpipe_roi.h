/* Region-of-interest markers understood by simpipe (simulate only the ROI
 * with `-s sim.roi_only=true`). Outside simpipe the syscall fails harmlessly. */
#ifndef SIMPIPE_ROI_H
#define SIMPIPE_ROI_H
static inline void simpipe_roi(long on) {
#if defined(__riscv)
    register long a0 __asm__("a0") = on;
    register long a7 __asm__("a7") = 0x5150;
    __asm__ volatile("ecall" : "+r"(a0) : "r"(a7) : "memory");
#else
    (void)on;
#endif
}
#endif

/* Minimal freestanding runtime for simpipe x86-64 examples.
 * Programs define `int main(void)`; output goes through raw Linux syscalls,
 * so no libc is needed. Build with -DHOST to run the same program natively
 * (useful to obtain reference output).
 */
#ifndef SP_SYS_H
#define SP_SYS_H

#ifdef HOST
#include <stdio.h>
#include <string.h>
static void sp_write(const char *s, long n) { fwrite(s, 1, (size_t)n, stdout); }
#else
typedef unsigned long size_t;

static inline long sp_syscall3(long n, long a, long b, long c) {
    long r;
    __asm__ volatile("syscall" : "=a"(r) : "a"(n), "D"(a), "S"(b), "d"(c) : "rcx", "r11", "memory");
    return r;
}
static void sp_write(const char *s, long n) { sp_syscall3(1, 1, (long)s, n); }
static __attribute__((noreturn)) void sp_exit(int code) {
    sp_syscall3(60, code, 0, 0);
    __builtin_unreachable();
}

/* The compiler may emit calls to these even in freestanding code. */
__attribute__((used)) void *memset(void *d, int c, size_t n) {
    unsigned char *p = d;
    while (n--) *p++ = (unsigned char)c;
    return d;
}
__attribute__((used)) void *memcpy(void *d, const void *s, size_t n) {
    unsigned char *p = d;
    const unsigned char *q = s;
    while (n--) *p++ = *q++;
    return d;
}

int main(void);
__attribute__((used, noreturn)) void sp_cstart(void) { sp_exit(main()); }
__asm__(".globl _start\n"
        "_start:\n"
        "  xor %ebp, %ebp\n"
        "  and $-16, %rsp\n"
        "  call sp_cstart\n"
        "  hlt\n");
#endif

static long sp_strlen(const char *s) {
    long n = 0;
    while (s[n]) n++;
    return n;
}
static void sp_puts(const char *s) { sp_write(s, sp_strlen(s)); }
static void sp_putu(unsigned long v, int base) {
    char buf[32];
    int i = 31;
    buf[i] = 0;
    do {
        int d = (int)(v % (unsigned long)base);
        buf[--i] = (char)(d < 10 ? '0' + d : 'a' + d - 10);
        v /= (unsigned long)base;
    } while (v);
    sp_puts(&buf[i]);
}
/* Print a non-negative double with 6 decimals. */
static void sp_putf(double x) {
    unsigned long ip = (unsigned long)x;
    unsigned long fp = (unsigned long)((x - (double)ip) * 1000000.0 + 0.5);
    if (fp >= 1000000) { ip++; fp -= 1000000; }
    sp_putu(ip, 10);
    sp_puts(".");
    char buf[7];
    for (int i = 5; i >= 0; i--) { buf[i] = (char)('0' + fp % 10); fp /= 10; }
    buf[6] = 0;
    sp_puts(buf);
}
#endif

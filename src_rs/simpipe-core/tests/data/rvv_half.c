/* Half-precision (_Float16) loops: auto-vectorized with Zvfh, or scalar
 * Zfh code. Both builds must print the same checksums. Freestanding.
 * Build: see build_rvv.sh in this directory. */
#include <stddef.h>
#include <stdint.h>

static long sys3(long n, long a, long b, long c) {
    register long a0 __asm__("a0") = a;
    register long a1 __asm__("a1") = b;
    register long a2 __asm__("a2") = c;
    register long a7 __asm__("a7") = n;
    __asm__ volatile("ecall" : "+r"(a0) : "r"(a1), "r"(a2), "r"(a7) : "memory");
    return a0;
}

static void hex(const char *name, uint64_t v) {
    char buf[40];
    int k = 0;
    while (name[k]) {
        buf[k] = name[k];
        k++;
    }
    buf[k++] = ' ';
    for (int i = 15; i >= 0; i--) buf[k++] = "0123456789abcdef"[(v >> (4 * i)) & 15];
    buf[k++] = '\n';
    sys3(64, 1, (long)buf, k);
}

void *memset(void *d, int c, size_t n) {
    volatile unsigned char *dd = d;
    for (size_t i = 0; i < n; i++) dd[i] = (unsigned char)c;
    return d;
}

static uint64_t fnv(const void *p, size_t n) {
    const unsigned char *b = p;
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; i++) {
        h ^= b[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

static uint32_t seed = 777;
static uint32_t rnd(void) {
    seed = seed * 1664525u + 1013904223u;
    return seed >> 8;
}

#define N 517
static _Float16 x[N], y[N], z[N];
static float f[N];

__attribute__((noinline)) static void haxpy(_Float16 a) {
    for (int i = 0; i < N; i++) y[i] = a * x[i] + y[i];
}
__attribute__((noinline)) static void hdiv(void) {
    for (int i = 0; i < N; i++) z[i] = x[i] / (y[i] * y[i] + (_Float16)1.0f);
}
__attribute__((noinline)) static void widen(void) {
    for (int i = 0; i < N; i++) f[i] = (float)x[i] * (float)z[i] + 0.125f;
}
__attribute__((noinline)) static void narrow(void) {
    for (int i = 0; i < N; i++) z[i] = (_Float16)(f[i] * 3.0f);
}
__attribute__((noinline)) static float hsum(void) {
    float s = 0;
    for (int i = 0; i < N; i++) s += (float)(z[i] > x[i] ? z[i] : x[i]);
    return s;
}

void _start(void) {
    for (int i = 0; i < N; i++) {
        x[i] = (_Float16)((float)((int)(rnd() % 4001) - 2000) / 64.0f);
        y[i] = (_Float16)((float)((int)(rnd() % 4001) - 2000) / 128.0f);
    }
    haxpy((_Float16)0.375f);
    hex("haxpy", fnv(y, sizeof y));
    hdiv();
    hex("hdiv", fnv(z, sizeof z));
    widen();
    hex("widen", fnv(f, sizeof f));
    narrow();
    hex("narrow", fnv(z, sizeof z));
    float s = hsum();
    hex("hsum", fnv(&s, sizeof s));
    sys3(93, 0, 0, 0);
    for (;;) {
    }
}

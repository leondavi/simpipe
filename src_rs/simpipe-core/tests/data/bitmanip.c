/* Scalar extensions: Zba, Zbb, Zbs, Zbc, Zicond, Zfh, Zicbom/Zicboz/Zicbop
 * and Zcb, as clang emits them. Prints checksums; freestanding (no libc).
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

static uint64_t s = 0x9e3779b97f4a7c15ull;
static uint64_t rnd(void) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

static uint64_t mix(uint64_t h, uint64_t v) { return (h ^ v) * 0x100000001b3ull; }

__attribute__((noinline)) static uint64_t bits(uint64_t a, uint64_t b) {
    unsigned k = (unsigned)(b & 63);
    uint64_t h = 0xcbf29ce484222325ull;
    h = mix(h, a | (1ull << k));             /* bset */
    h = mix(h, a & ~(1ull << k));            /* bclr */
    h = mix(h, a ^ (1ull << k));             /* binv */
    h = mix(h, (a >> k) & 1);                /* bext */
    h = mix(h, a | (1ull << 37));            /* bseti */
    h = mix(h, (a >> 11) & 1);               /* bexti */
    h = mix(h, (uint64_t)__builtin_popcountll(a)); /* cpop */
    h = mix(h, (uint64_t)__builtin_clzll(a | 1));
    h = mix(h, (uint64_t)__builtin_ctzll(a | (1ull << 63)));
    h = mix(h, (a << 7) | (a >> 57));        /* rori */
    h = mix(h, a < b ? a : b);               /* minu */
    h = mix(h, (int64_t)a > (int64_t)b ? a : b); /* max */
    h = mix(h, a + (b << 3));                /* sh3add */
    h = mix(h, (uint32_t)a + b);             /* add.uw */
    h = mix(h, a & ~b);                      /* andn */
    h = mix(h, __builtin_bswap64(a));        /* rev8 */
    h = mix(h, (a & 1) ? b : 0);             /* czero */
    return h;
}

__attribute__((noinline)) static uint64_t clmul_mix(uint64_t a, uint64_t b) {
    uint64_t lo, hi, r;
    __asm__("clmul %0, %1, %2" : "=r"(lo) : "r"(a), "r"(b));
    __asm__("clmulh %0, %1, %2" : "=r"(hi) : "r"(a), "r"(b));
    __asm__("clmulr %0, %1, %2" : "=r"(r) : "r"(a), "r"(b));
    return mix(mix(mix(0, lo), hi), r);
}

static _Float16 hv[64];

__attribute__((noinline)) static uint64_t half_ops(void) {
    uint64_t h = 0;
    _Float16 acc = (_Float16)0.0f;
    for (int i = 0; i < 64; i++) {
        _Float16 x = hv[i];
        _Float16 y = hv[(i * 7) % 64];
        acc += x * y;
        _Float16 q = x / (y + (_Float16)3.0f);
        float f = (float)q;
        int iv = (int)(x * (_Float16)16.0f);
        uint16_t b;
        __builtin_memcpy(&b, &q, 2);
        h = mix(h, b);
        h = mix(h, (uint64_t)(int64_t)iv);
        h = mix(h, (uint64_t)(f > 0.5f));
        h = mix(h, (uint64_t)(x < y) | ((uint64_t)(x == y) << 1));
        _Float16 mn = x < y ? x : y;
        __builtin_memcpy(&b, &mn, 2);
        h = mix(h, b);
    }
    uint16_t b;
    __builtin_memcpy(&b, &acc, 2);
    return mix(h, b);
}

static unsigned char block[256] __attribute__((aligned(64)));

__attribute__((noinline)) static uint64_t cbo(void) {
    for (int i = 0; i < 256; i++) block[i] = (unsigned char)(i * 7 + 1);
    __builtin_prefetch(block + 128, 0);
    __builtin_prefetch(block + 192, 1);
    __asm__ volatile("cbo.zero (%0)" : : "r"(block + 64) : "memory");
    __asm__ volatile("cbo.clean (%0)" : : "r"(block) : "memory");
    __asm__ volatile("cbo.flush (%0)" : : "r"(block + 128) : "memory");
    uint64_t h = 0;
    for (int i = 0; i < 256; i++) h = mix(h, block[i]);
    return h;
}

/* Byte and halfword loads/stores of a struct array (Zcb c.lbu/c.lh/c.sb). */
struct rec {
    uint8_t a, b;
    uint16_t c;
    int16_t d;
};
static struct rec recs[100];

__attribute__((noinline)) static uint64_t zcb(void) {
    uint64_t h = 0;
    for (int i = 0; i < 100; i++) {
        recs[i].a = (uint8_t)rnd();
        recs[i].b = (uint8_t)~recs[i].a;
        recs[i].c = (uint16_t)rnd();
        recs[i].d = (int16_t)rnd();
    }
    for (int i = 0; i < 100; i++) {
        struct rec *r = &recs[i];
        h = mix(h, (uint64_t)(r->a * r->c) + (uint64_t)(int64_t)r->d + (uint8_t)~r->b);
    }
    return h;
}

void _start(void) {
    uint64_t h = 0;
    for (int i = 0; i < 200; i++) {
        uint64_t a = rnd(), b = rnd();
        h = mix(h, bits(a, b));
        h = mix(h, clmul_mix(a, b));
    }
    hex("bits", h);
    for (int i = 0; i < 64; i++) hv[i] = (_Float16)((float)((int)(rnd() % 2001) - 1000) / 37.0f);
    hex("half", half_ops());
    hex("cbo", cbo());
    hex("zcb", zcb());
    sys3(93, 0, 0, 0);
    for (;;) {
    }
}

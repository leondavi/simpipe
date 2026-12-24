/* Vectorizable kernels for the RISC-V vector unit. Built twice, with the
 * vector extension (auto-vectorized by clang, plus a strlen and a memcpy
 * written with the RVV intrinsics) and without it (scalar code); both builds
 * must print the same checksums. Freestanding: no C library.
 * Build: see build_rvv.sh in this directory. */
#include <stddef.h>
#include <stdint.h>
#ifdef __riscv_vector
#include <riscv_vector.h>
#endif

static long sys3(long n, long a, long b, long c) {
    register long a0 __asm__("a0") = a;
    register long a1 __asm__("a1") = b;
    register long a2 __asm__("a2") = c;
    register long a7 __asm__("a7") = n;
    __asm__ volatile("ecall" : "+r"(a0) : "r"(a1), "r"(a2), "r"(a7) : "memory");
    return a0;
}

static void put(const char *s, size_t n) { sys3(64, 1, (long)s, (long)n); }

static void puts_(const char *s) {
    size_t n = 0;
    while (s[n]) n++;
    put(s, n);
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
    put(buf, (size_t)k);
}

/* FNV-1a over bytes. */
static uint64_t fnv(const void *p, size_t n) {
    const unsigned char *b = p;
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; i++) {
        h ^= b[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

/* The compiler may emit calls to these. */
void *memcpy(void *d, const void *s, size_t n) {
    unsigned char *dd = d;
    const unsigned char *ss = s;
    for (size_t i = 0; i < n; i++) dd[i] = ss[i];
    return d;
}
void *memset(void *d, int c, size_t n) {
    unsigned char *dd = d;
    for (size_t i = 0; i < n; i++) dd[i] = (unsigned char)c;
    return d;
}

static uint32_t seed = 12345;
static uint32_t rnd(void) {
    seed = seed * 1664525u + 1013904223u;
    return seed >> 8;
}

#define N 1003
#define M 24

static float fa[N], fb[N], fc[N];
static double da[N], db[N];
static int32_t ia[N], ib[N], ic[N];
static int8_t ca[N], cb[N];
static int16_t sa[N];
static uint32_t idx[N];
static unsigned char src[4096], dst[4096];
static float ma[M][M], mb[M][M], mc[M][M];
static int32_t ima[M][M], imb[M][M], imc[M][M];
static char text[2048];

__attribute__((noinline)) static void saxpy(int n, float a, const float *x, float *y) {
    for (int i = 0; i < n; i++) y[i] = a * x[i] + y[i];
}

__attribute__((noinline)) static void daxpy(int n, double a, const double *x, double *y) {
    for (int i = 0; i < n; i++) y[i] = a * x[i] + y[i];
}

__attribute__((noinline)) static void copy_bytes(unsigned char *restrict d, const unsigned char *restrict s, int n) {
    for (int i = 0; i < n; i++) d[i] = s[i];
}

__attribute__((noinline)) static size_t my_strlen(const char *s) {
#ifdef __riscv_vector
    /* Fault-only-first loads: safe to run past the terminator. */
    size_t n = 0;
    for (;;) {
        size_t vl = __riscv_vsetvlmax_e8m8();
        vuint8m8_t v = __riscv_vle8ff_v_u8m8((const uint8_t *)s + n, &vl, vl);
        vbool1_t z = __riscv_vmseq_vx_u8m8_b1(v, 0, vl);
        long first = __riscv_vfirst_m_b1(z, vl);
        if (first >= 0) return n + (size_t)first;
        n += vl;
    }
#else
    size_t n = 0;
    while (s[n]) n++;
    return n;
#endif
}

__attribute__((noinline)) static void vcopy(unsigned char *d, const unsigned char *s, size_t n) {
#ifdef __riscv_vector
    while (n > 0) {
        size_t vl = __riscv_vsetvl_e8m4(n);
        vuint8m4_t v = __riscv_vle8_v_u8m4(s, vl);
        __riscv_vse8_v_u8m4(d, v, vl);
        s += vl;
        d += vl;
        n -= vl;
    }
#else
    for (size_t i = 0; i < n; i++) d[i] = s[i];
#endif
}

__attribute__((noinline)) static int32_t isum(const int32_t *x, int n) {
    int32_t s = 0;
    for (int i = 0; i < n; i++) s += x[i];
    return s;
}

__attribute__((noinline)) static int32_t imax(const int32_t *x, int n) {
    int32_t m = INT32_MIN;
    for (int i = 0; i < n; i++) m = x[i] > m ? x[i] : m;
    return m;
}

__attribute__((noinline)) static float fsum(const float *x, int n) {
    float s = 0;
    for (int i = 0; i < n; i++) s += x[i];
    return s;
}

__attribute__((noinline)) static double ddot(const double *x, const double *y, int n) {
    double s = 0;
    for (int i = 0; i < n; i++) s += x[i] * y[i];
    return s;
}

__attribute__((noinline)) static void fmatmul(void) {
    for (int i = 0; i < M; i++)
        for (int j = 0; j < M; j++) {
            float s = 0;
            for (int k = 0; k < M; k++) s += ma[i][k] * mb[k][j];
            mc[i][j] = s;
        }
}

__attribute__((noinline)) static void imatmul(void) {
    for (int i = 0; i < M; i++)
        for (int j = 0; j < M; j++) imc[i][j] = 0;
    for (int i = 0; i < M; i++)
        for (int k = 0; k < M; k++) {
            int32_t a = ima[i][k];
            for (int j = 0; j < M; j++) imc[i][j] += a * imb[k][j];
        }
}

/* Conditional (masked) loop. */
__attribute__((noinline)) static void cond(const int32_t *a, int32_t *b, int n) {
    for (int i = 0; i < n; i++) b[i] = a[i] > 0 ? a[i] * 3 : -a[i] + 7;
}

/* Gather through an index array and a strided read. */
__attribute__((noinline)) static void gather(const int32_t *a, const uint32_t *ix, int32_t *b, int n) {
    for (int i = 0; i < n; i++) b[i] = a[ix[i]] + a[(2 * i) % N];
}

/* Widening multiply-accumulate on bytes, and clamping. */
__attribute__((noinline)) static void widen(const int8_t *a, const int8_t *b, int16_t *s, int n) {
    for (int i = 0; i < n; i++) {
        int v = s[i] + a[i] * b[i];
        s[i] = (int16_t)(v > 2000 ? 2000 : v < -2000 ? -2000 : v);
    }
}

/* Integer to float conversion, scaling and float to integer. */
__attribute__((noinline)) static void convert(const int32_t *a, float *f, int32_t *o, int n) {
    for (int i = 0; i < n; i++) {
        f[i] = (float)a[i] * 0.5f;
        o[i] = (int32_t)(f[i] * 0.25f);
    }
}

void _start(void) {
    for (int i = 0; i < N; i++) {
        fa[i] = (float)(int)(rnd() % 2001 - 1000) / 64.0f;
        fb[i] = (float)(int)(rnd() % 2001 - 1000) / 32.0f;
        da[i] = (double)(int)(rnd() % 20001 - 10000) / 128.0;
        db[i] = (double)(int)(rnd() % 20001 - 10000) / 256.0;
        ia[i] = (int32_t)(rnd() % 200001) - 100000;
        ib[i] = (int32_t)(rnd() % 2001) - 1000;
        ca[i] = (int8_t)rnd();
        cb[i] = (int8_t)rnd();
        sa[i] = (int16_t)(rnd() % 4001) - 2000;
        idx[i] = rnd() % N;
    }
    for (int i = 0; i < 4096; i++) src[i] = (unsigned char)rnd();
    for (int i = 0; i < M; i++)
        for (int j = 0; j < M; j++) {
            ma[i][j] = (float)(int)(rnd() % 201 - 100) / 16.0f;
            mb[i][j] = (float)(int)(rnd() % 201 - 100) / 8.0f;
            ima[i][j] = (int32_t)(rnd() % 2001) - 1000;
            imb[i][j] = (int32_t)(rnd() % 2001) - 1000;
        }
    for (int i = 0; i < 1500; i++) text[i] = (char)('a' + rnd() % 26);
    text[1500] = 0;

    puts_("rvv kernels\n");
    saxpy(N, 1.5f, fa, fb);
    hex("saxpy", fnv(fb, sizeof fb));
    daxpy(N, -0.75, da, db);
    hex("daxpy", fnv(db, sizeof db));
    copy_bytes(dst, src, 4093);
    hex("copy", fnv(dst, sizeof dst));
    vcopy(dst + 1, src + 3, 3001);
    hex("vcopy", fnv(dst, sizeof dst));
    hex("strlen", my_strlen(text) + 1000 * my_strlen(text + 1499) + 100000 * my_strlen(text + 7));
    hex("isum", (uint32_t)isum(ia, N));
    hex("imax", (uint32_t)imax(ia, N));
    float s = fsum(fa, N);
    hex("fsum", fnv(&s, sizeof s));
    double d = ddot(da, db, N);
    hex("ddot", fnv(&d, sizeof d));
    fmatmul();
    hex("fmatmul", fnv(mc, sizeof mc));
    imatmul();
    hex("imatmul", fnv(imc, sizeof imc));
    cond(ia, ic, N);
    hex("cond", fnv(ic, sizeof ic));
    gather(ia, idx, ic, N);
    hex("gather", fnv(ic, sizeof ic));
    widen(ca, cb, sa, N);
    hex("widen", fnv(sa, sizeof sa));
    convert(ia, fc, ic, N);
    hex("convert", fnv(fc, sizeof fc) ^ fnv(ic, sizeof ic));
    sys3(93, 0, 0, 0);
    for (;;) {
    }
}

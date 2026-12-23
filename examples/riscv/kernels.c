// A suite of small but characteristic kernels used for simpipe demos,
// validation and performance testing. Each kernel prints a checksum.
//   matmul   - dense FP compute, cache-friendly blocking
//   stream   - streaming loads/stores (memory bandwidth)
//   chase    - dependent pointer chasing (memory latency)
//   branchy  - data-dependent unpredictable branches
//   crc      - integer bit manipulation in a tight loop
//   sort     - insertion + merge sort (mixed control/memory)
// Usage: kernels [name] [scale]   (default: all, scale 1)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef SIMPIPE_ROI
// Region-of-interest markers understood by simpipe (`sim.roi_only = true`).
static inline void roi(long on) {
    register long a0 asm("a0") = on;
    register long a7 asm("a7") = 0x5150;
    asm volatile("ecall" : "+r"(a0) : "r"(a7) : "memory");
}
#else
static inline void roi(long on) { (void)on; }
#endif

static unsigned rng = 12345;
static unsigned rnd(void) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; }

static double matmul(int n) {
    double *a = malloc(sizeof(double) * n * n), *b = malloc(sizeof(double) * n * n), *c = calloc(n * n, sizeof(double));
    for (int i = 0; i < n * n; i++) { a[i] = (rnd() % 100) / 10.0; b[i] = (rnd() % 100) / 10.0; }
    const int B = 16;
    for (int ii = 0; ii < n; ii += B)
        for (int kk = 0; kk < n; kk += B)
            for (int jj = 0; jj < n; jj += B)
                for (int i = ii; i < ii + B && i < n; i++)
                    for (int k = kk; k < kk + B && k < n; k++) {
                        double r = a[i * n + k];
                        for (int j = jj; j < jj + B && j < n; j++) c[i * n + j] += r * b[k * n + j];
                    }
    double s = 0; for (int i = 0; i < n * n; i++) s += c[i];
    free(a); free(b); free(c);
    return s;
}

static long stream(int n, int reps) {
    long *x = malloc(sizeof(long) * n), *y = malloc(sizeof(long) * n);
    for (int i = 0; i < n; i++) { x[i] = i; y[i] = 2 * i; }
    long s = 0;
    for (int r = 0; r < reps; r++) {
        for (int i = 0; i < n; i++) y[i] = y[i] + 3 * x[i];
        s += y[n / 2];
    }
    free(x); free(y);
    return s;
}

static long chase(int n, int steps) {
    int *next = malloc(sizeof(int) * n);
    for (int i = 0; i < n; i++) next[i] = i;
    for (int i = n - 1; i > 0; i--) { int j = rnd() % i; int t = next[i]; next[i] = next[j]; next[j] = t; }
    long s = 0; int p = 0;
    for (int i = 0; i < steps; i++) { p = next[p]; s += p; }
    free(next);
    return s;
}

static long branchy(int n) {
    long s = 0;
    for (int i = 0; i < n; i++) {
        unsigned v = rnd();
        if (v & 1) s += v >> 3; else s -= v >> 5;
        if ((v >> 7) % 3 == 0) s ^= i;
    }
    return s;
}

static unsigned crc32(int n) {
    unsigned crc = 0xffffffff;
    for (int i = 0; i < n; i++) {
        crc ^= (unsigned char)(i * 7);
        for (int b = 0; b < 8; b++) crc = (crc >> 1) ^ (0xedb88320 & -(crc & 1));
    }
    return ~crc;
}

static void merge(int *a, int *t, int lo, int mid, int hi) {
    int i = lo, j = mid, k = lo;
    while (i < mid && j < hi) t[k++] = a[i] <= a[j] ? a[i++] : a[j++];
    while (i < mid) t[k++] = a[i++];
    while (j < hi) t[k++] = a[j++];
    memcpy(a + lo, t + lo, sizeof(int) * (hi - lo));
}
static void msort(int *a, int *t, int lo, int hi) {
    if (hi - lo <= 16) {
        for (int i = lo + 1; i < hi; i++) { int v = a[i], j = i - 1; while (j >= lo && a[j] > v) { a[j + 1] = a[j]; j--; } a[j + 1] = v; }
        return;
    }
    int mid = (lo + hi) / 2;
    msort(a, t, lo, mid); msort(a, t, mid, hi); merge(a, t, lo, mid, hi);
}
static long sort(int n) {
    int *a = malloc(sizeof(int) * n), *t = malloc(sizeof(int) * n);
    for (int i = 0; i < n; i++) a[i] = rnd() % 100000;
    msort(a, t, 0, n);
    long s = 0; for (int i = 0; i < n; i++) s += (long)a[i] * (i & 7);
    for (int i = 1; i < n; i++) if (a[i - 1] > a[i]) return -1;
    free(a); free(t);
    return s;
}

int main(int argc, char **argv) {
    const char *which = argc > 1 ? argv[1] : "all";
    int scale = argc > 2 ? atoi(argv[2]) : 1;
    int all = !strcmp(which, "all");
    roi(1);
    if (all || !strcmp(which, "matmul")) printf("matmul  %.3f\n", matmul(48 * scale));
    if (all || !strcmp(which, "stream")) printf("stream  %ld\n", stream(64 * 1024 * scale, 4));
    if (all || !strcmp(which, "chase")) printf("chase   %ld\n", chase(256 * 1024 * scale, 100000));
    if (all || !strcmp(which, "branchy")) printf("branchy %ld\n", branchy(200000 * scale));
    if (all || !strcmp(which, "crc")) printf("crc     %08x\n", crc32(50000 * scale));
    if (all || !strcmp(which, "sort")) printf("sort    %ld\n", sort(50000 * scale));
    roi(0);
    return 0;
}

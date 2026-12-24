/* mem-stream: sustained memory bandwidth with four streaming kernels over
 * arrays of doubles.
 *
 *   copy   c[i] = a[i]               2 memory streams (1 load, 1 store)
 *   scale  b[i] = q * c[i]           2 streams
 *   add    c[i] = a[i] + b[i]        3 streams
 *   triad  a[i] = b[i] + q * c[i]    3 streams
 *
 * One repetition runs the four kernels in that order over n elements; the
 * timed region is all repetitions. With q = 0.5 one repetition multiplies
 * a[] by 5/4, so every value stays an exact multiple of a power of two and
 * the result can be checked exactly against a closed form.
 *
 *   mem-stream [small|medium]
 *     small   n = 4096   (3 x 32 KiB arrays), 4 repetitions
 *     medium  n = 65536  (3 x 512 KiB arrays), 8 repetitions
 */
#include "bench.h"

#define Q 0.5

static __attribute__((noinline)) void copy(double *restrict c, const double *restrict a, long n) {
    for (long i = 0; i < n; i++)
        c[i] = a[i];
}

static __attribute__((noinline)) void scale(double *restrict b, const double *restrict c, long n) {
    for (long i = 0; i < n; i++)
        b[i] = Q * c[i];
}

static __attribute__((noinline)) void add(double *restrict c, const double *restrict a, const double *restrict b,
                                          long n) {
    for (long i = 0; i < n; i++)
        c[i] = a[i] + b[i];
}

static __attribute__((noinline)) void triad(double *restrict a, const double *restrict b, const double *restrict c,
                                            long n) {
    for (long i = 0; i < n; i++)
        a[i] = b[i] + Q * c[i];
}

int main(int argc, char **argv) {
    const char *prog = "mem-stream";
    int size = bench_size(argc, argv, prog);
    long n = size == SIZE_SMALL ? 4096 : 65536;
    int reps = size == SIZE_SMALL ? 4 : 8;

    double *a = bench_alloc(sizeof(double) * n, prog);
    double *b = bench_alloc(sizeof(double) * n, prog);
    double *c = bench_alloc(sizeof(double) * n, prog);
    for (long i = 0; i < n; i++) {
        a[i] = (double)(1 + (i & 7));
        b[i] = 0.0;
        c[i] = 0.0;
    }

    simpipe_roi(1);
    for (int r = 0; r < reps; r++) {
        copy(c, a, n);
        scale(b, c, n);
        add(c, a, b, n);
        triad(a, b, c, n);
    }
    simpipe_roi(0);

    /* Before the last repetition a[i] was k * 5^(R-1) / 4^(R-1), k = 1 + (i & 7).
     * The last one leaves b = a/2, c = 3a/2 of that value and a = 5/4 of it.
     * Scaled by 2 * 4^(R-1) (exact), b and c are integers; a scaled by 4^R. */
    int64_t p5 = 1, p4 = 1;
    for (int r = 1; r < reps; r++) {
        p5 *= 5;
        p4 *= 4;
    }
    double sa = (double)(p4 * 4), sbc = (double)(p4 * 2);
    uint64_t h = CK_INIT;
    for (long i = 0; i < n; i++) {
        int64_t k = 1 + (i & 7);
        int64_t ia = (int64_t)(a[i] * sa), ib = (int64_t)(b[i] * sbc), ic = (int64_t)(c[i] * sbc);
        if ((double)ia != a[i] * sa || ia != k * p5 * 5)
            bench_fail(prog, "a[] differs from k * (5/4)^R");
        if ((double)ib != b[i] * sbc || ib != k * p5)
            bench_fail(prog, "b[] differs from the expected value");
        if ((double)ic != c[i] * sbc || ic != 3 * k * p5)
            bench_fail(prog, "c[] differs from the expected value");
        h = ck_add(h, ia);
        h = ck_add(h, ib);
        h = ck_add(h, ic);
    }
    printf("%s %s n=%ld reps=%d checksum=%016llx\n", prog, size_names[size], n, reps, (unsigned long long)h);
    return 0;
}

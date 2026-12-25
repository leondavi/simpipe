/* Parallel matrix multiply with row partitioning.
 *
 * Usage: par-matmul [threads] [n]
 * C = A x B for n x n matrices of 32-bit integers (arithmetic modulo 2^32,
 * so the result is exact on every ISA). Thread t computes a contiguous
 * block of rows of C; it reads its rows of A and all of B, which every
 * core then shares read-only. The main thread fills A and B before the
 * parallel region and checks every diagonal element and one full row
 * after it. */
#include "par_common.h"

static uint32_t *a, *b, *c;
static long n;
static int nt;

static void *rows(void *p) {
    long lo, hi;
    block_range(n, (int)(size_t)p, nt, &lo, &hi);
    for (long i = lo; i < hi; i++) {
        uint32_t *ci = c + i * n;
        for (long j = 0; j < n; j++) ci[j] = 0;
        for (long k = 0; k < n; k++) {
            uint32_t aik = a[i * n + k];
            const uint32_t *bk = b + k * n;
            for (long j = 0; j < n; j++) ci[j] += aik * bk[j];
        }
    }
    return 0;
}

static uint32_t element(long i, long j) {
    uint32_t s = 0;
    for (long k = 0; k < n; k++) s += a[i * n + k] * b[k * n + j];
    return s;
}

int main(int argc, char **argv) {
    nt = thread_count(argc, argv, 1);
    n = arg_long(argc, argv, 2, 64, 1);
    a = xmalloc(n * n, sizeof *a);
    b = xmalloc(n * n, sizeof *b);
    c = xmalloc(n * n, sizeof *c);
    for (long i = 0; i < n * n; i++) {
        a[i] = (uint32_t)mix64(i) & 0xffff;
        b[i] = (uint32_t)mix64(i + n * n) & 0xffff;
    }
    par_roi(1);
    run_threads(nt, rows);
    par_roi(0);
    int ok = 1;
    for (long i = 0; i < n; i++) ok &= c[i * n + i] == element(i, i);
    for (long j = 0; j < n; j++) ok &= c[(n / 2) * n + j] == element(n / 2, j);
    uint64_t h = FNV_INIT;
    for (long i = 0; i < n * n; i++) h = fnv_add(h, c[i]);
    char what[96];
    snprintf(what, sizeof what, "matmul threads %d n %ld", nt, n);
    return finish(what, h, ok);
}

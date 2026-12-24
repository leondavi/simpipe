/* mem-spmv: sparse matrix-vector multiply in compressed sparse row (CSR)
 * form, the core of iterative solvers.
 *
 * Each row holds its diagonal entry plus a random number of entries at
 * uniformly random columns, so the loads of x[] are indirect and scattered
 * (a gather) while the row pointers, column indices and values stream. The
 * timed region runs y += A x `iters` times.
 *
 *   mem-spmv [small|medium]
 *     small   2048 rows, 8 entries per row on average, 4 multiplies
 *     medium  32768 rows, 12 entries per row on average, 4 multiplies
 *
 * Matrix values and x[] are small integers stored as doubles, so every sum
 * is exact. Self-check: the generator is run again from its seed and the
 * product is accumulated in 64-bit integers straight from the generator's
 * entries, without the CSR arrays; y must equal iters times that product.
 */
#include "bench.h"

static __attribute__((noinline)) void spmv(long rows, const int *restrict rowp, const int *restrict col,
                                           const double *restrict val, const double *restrict x,
                                           double *restrict y) {
    for (long i = 0; i < rows; i++) {
        double s = 0.0;
        for (int k = rowp[i]; k < rowp[i + 1]; k++)
            s += val[k] * x[col[k]];
        y[i] += s;
    }
}

/* Row i of the matrix, drawn in order: the number of off-diagonal
 * entries, then (column, value) pairs. */
static inline int row_len(int avg) { return (int)rng_below((uint32_t)(2 * avg - 1)); }

/* A nonzero integer in [-9, 9]. */
static inline int entry_value(void) {
    int v = (int)rng_below(18) - 9;
    return v < 0 ? v : v + 1;
}

static inline double x_of(long j) { return (double)((j * 7) % 13 - 6); }

int main(int argc, char **argv) {
    const char *prog = "mem-spmv";
    int size = bench_size(argc, argv, prog);
    long rows = size == SIZE_SMALL ? 2048 : 32768;
    int avg = size == SIZE_SMALL ? 8 : 12;
    int iters = 4;
    const uint64_t seed = 0x5eed0002ULL;

    int *rowp = bench_alloc(sizeof(int) * (rows + 1), prog);
    long cap = rows * (2L * avg - 1); /* at most 2 * avg - 2 entries plus the diagonal per row */
    int *col = bench_alloc(sizeof(int) * cap, prog);
    double *val = bench_alloc(sizeof(double) * cap, prog);
    double *x = bench_alloc(sizeof(double) * rows, prog);
    double *y = bench_alloc(sizeof(double) * rows, prog);

    rng_seed(seed);
    long e = 0;
    for (long i = 0; i < rows; i++) {
        rowp[i] = (int)e;
        int m = row_len(avg);
        for (int k = 0; k < m; k++) {
            col[e] = (int)rng_below((uint32_t)rows);
            val[e] = (double)entry_value();
            e++;
        }
        col[e] = (int)i; /* the diagonal, last in the row */
        val[e] = (double)entry_value();
        e++;
    }
    rowp[rows] = (int)e;
    long nnz = e;
    for (long j = 0; j < rows; j++) {
        x[j] = x_of(j);
        y[j] = 0.0;
    }

    simpipe_roi(1);
    for (int it = 0; it < iters; it++)
        spmv(rows, rowp, col, val, x, y);
    simpipe_roi(0);

    rng_seed(seed);
    uint64_t h = CK_INIT;
    for (long i = 0; i < rows; i++) {
        int64_t ref = 0;
        int m = row_len(avg);
        for (int k = 0; k < m; k++) {
            long j = (long)rng_below((uint32_t)rows);
            int64_t v = entry_value();
            ref += v * ((j * 7) % 13 - 6);
        }
        ref += (int64_t)entry_value() * ((i * 7) % 13 - 6);
        ref *= iters;
        if (y[i] != (double)ref)
            bench_fail(prog, "y differs from the reference product");
        h = ck_add(h, ref);
    }
    h = ck_add(h, nnz);
    printf("%s %s rows=%ld nnz=%ld iters=%d checksum=%016llx\n", prog, size_names[size], rows, nnz, iters,
           (unsigned long long)h);
    return 0;
}

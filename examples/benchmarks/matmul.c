/* loop-matmul: dense matrix multiply C = A * B, written as a plain affine
 * loop nest over static arrays (i, j, then the k reduction).
 *
 * The inner loop walks a row of A with unit stride and a column of B with a
 * stride of one row, so the kernel mixes floating-point multiply-add
 * throughput with a strided access pattern whose cost depends on the cache
 * and the prefetcher. The timed region is one multiply.
 *
 *   loop-matmul [small|medium]
 *     small   n = 48   (110592 multiply-adds)
 *     medium  n = 128  (2097152 multiply-adds)
 *
 * Inputs are small integers stored as doubles, so every sum is exact.
 * Self-check: the same product computed in 32-bit integers with the loops
 * in a different order (i, k, j) must match element for element.
 */
#include "bench.h"

#define NMAX 128

static double A[NMAX][NMAX], B[NMAX][NMAX], C[NMAX][NMAX];
static int32_t Ai[NMAX][NMAX], Bi[NMAX][NMAX], Ci[NMAX][NMAX];

static __attribute__((noinline)) void matmul(int n) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            double s = 0.0;
            for (int k = 0; k < n; k++)
                s += A[i][k] * B[k][j];
            C[i][j] = s;
        }
}

/* An integer in [-4, 4], a fixed function of (matrix, row, column). */
static int32_t element(uint64_t matrix, int i, int j) {
    return (int32_t)(mix64(matrix << 32 | (uint64_t)(i * NMAX + j)) % 9) - 4;
}

int main(int argc, char **argv) {
    const char *prog = "loop-matmul";
    int size = bench_size(argc, argv, prog);
    int n = size == SIZE_SMALL ? 48 : 128;

    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            Ai[i][j] = element(1, i, j);
            Bi[i][j] = element(2, i, j);
            A[i][j] = Ai[i][j];
            B[i][j] = Bi[i][j];
        }

    simpipe_roi(1);
    matmul(n);
    simpipe_roi(0);

    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            Ci[i][j] = 0;
    for (int i = 0; i < n; i++)
        for (int k = 0; k < n; k++)
            for (int j = 0; j < n; j++)
                Ci[i][j] += Ai[i][k] * Bi[k][j];

    uint64_t h = CK_INIT;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            if (C[i][j] != (double)Ci[i][j])
                bench_fail(prog, "C differs from the integer product");
            h = ck_add(h, Ci[i][j]);
        }
    printf("%s %s n=%d checksum=%016llx\n", prog, size_names[size], n, (unsigned long long)h);
    return 0;
}

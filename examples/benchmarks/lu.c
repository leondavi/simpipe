/* loop-lu: in-place LU decomposition without pivoting, written as plain
 * affine loops over a static matrix (right-looking: for each column k,
 * divide the column below the diagonal by the pivot, then update the
 * trailing submatrix).
 *
 * The work is a shrinking triangular loop nest: about n^3 / 3 multiply-adds
 * whose inner loop runs along a row, with a division per row per step. The
 * timed region is one decomposition.
 *
 *   loop-lu [small|medium]
 *     small   n = 48
 *     medium  n = 160
 *
 * The input is built as A = L0 * U0 from known factors: U0 is upper
 * triangular with 4n on the diagonal and -1, 0 or 1 above it, and L0 is
 * unit lower triangular with +-1/8 or +-1/16 on its first two
 * subdiagonals. The program verifies that A is strictly diagonally
 * dominant, so elimination without pivoting is safe. All intermediate
 * values are small multiples of 1/16, so the arithmetic is exact.
 * Self-check: the decomposition must reproduce L0 below the diagonal and U0
 * on and above it, exactly.
 */
#include "bench.h"

#define NMAX 160

static double A[NMAX][NMAX], L0[NMAX][NMAX], U0[NMAX][NMAX];

static __attribute__((noinline)) void lu(int n) {
    for (int k = 0; k < n; k++)
        for (int i = k + 1; i < n; i++) {
            A[i][k] = A[i][k] / A[k][k];
            for (int j = k + 1; j < n; j++)
                A[i][j] -= A[i][k] * A[k][j];
        }
}

static double u0(int n, int i, int j) {
    if (j < i)
        return 0.0;
    if (j == i)
        return 4.0 * n;
    return (double)(int)(mix64(1ULL << 32 | (uint64_t)(i * NMAX + j)) % 3) - 1.0;
}

static double l0(int i, int j) {
    if (j == i)
        return 1.0;
    if (j > i || i - j > 2)
        return 0.0;
    uint64_t r = mix64(2ULL << 32 | (uint64_t)(i * NMAX + j));
    double v = (r & 1) ? 0.125 : 0.0625;
    return (r & 2) ? -v : v;
}

int main(int argc, char **argv) {
    const char *prog = "loop-lu";
    int size = bench_size(argc, argv, prog);
    int n = size == SIZE_SMALL ? 48 : 160;

    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            L0[i][j] = l0(i, j);
            U0[i][j] = u0(n, i, j);
        }
    /* A = L0 * U0; L0 has only three nonzero diagonals. */
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            double s = 0.0;
            for (int k = i < 2 ? 0 : i - 2; k <= (i < j ? i : j); k++)
                s += L0[i][k] * U0[k][j];
            A[i][j] = s;
        }
    for (int i = 0; i < n; i++) {
        double off = 0.0;
        for (int j = 0; j < n; j++)
            if (j != i)
                off += A[i][j] < 0 ? -A[i][j] : A[i][j];
        double d = A[i][i] < 0 ? -A[i][i] : A[i][i];
        if (!(d > off))
            bench_fail(prog, "the input matrix is not strictly diagonally dominant");
    }

    simpipe_roi(1);
    lu(n);
    simpipe_roi(0);

    uint64_t h = CK_INIT;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            double want = j < i ? L0[i][j] : U0[i][j];
            if (A[i][j] != want)
                bench_fail(prog, "the factors differ from L0 and U0");
            h = ck_add(h, (int64_t)(A[i][j] * 16.0));
        }
    printf("%s %s n=%d checksum=%016llx\n", prog, size_names[size], n, (unsigned long long)h);
    return 0;
}

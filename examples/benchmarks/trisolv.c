/* loop-trisolv: lower-triangular solve L x = b by forward substitution,
 * written as plain affine loops over static arrays.
 *
 * Row i needs every x[j] for j < i: the inner loop is a dot product along
 * a row of L (a serial floating-point reduction), followed by a division.
 * The timed region solves for several right-hand sides in turn, each one
 * reading the whole lower triangle of L again.
 *
 *   loop-trisolv [small|medium]
 *     small   n = 128, 8 right-hand sides
 *     medium  n = 512, 16 right-hand sides
 *
 * L has integers in [-2, 2] below the diagonal and 1 to 4 on it. Each
 * right-hand side is b = L x0 for a known integer vector x0, computed in
 * 64-bit integers, so every partial sum of the substitution is an integer
 * and each division is exact. Self-check: x must equal x0 exactly.
 */
#include "bench.h"

#define NMAX 512
#define RMAX 16

static double L[NMAX][NMAX];
static double Bv[RMAX][NMAX], X[RMAX][NMAX];
static int32_t Li[NMAX][NMAX], X0[RMAX][NMAX];

static __attribute__((noinline)) void trisolv(int n, int nrhs) {
    for (int r = 0; r < nrhs; r++)
        for (int i = 0; i < n; i++) {
            double s = Bv[r][i];
            for (int j = 0; j < i; j++)
                s -= L[i][j] * X[r][j];
            X[r][i] = s / L[i][i];
        }
}

static int64_t l_of(int i, int j) {
    uint64_t v = mix64(1ULL << 32 | (uint64_t)(i * NMAX + j));
    return i == j ? (int64_t)(1 + v % 4) : (int64_t)(v % 5) - 2;
}

static int64_t x0_of(int r, int i) { return (int64_t)(mix64(2ULL << 32 | (uint64_t)(r * NMAX + i)) % 17) - 8; }

int main(int argc, char **argv) {
    const char *prog = "loop-trisolv";
    int size = bench_size(argc, argv, prog);
    int n = size == SIZE_SMALL ? 128 : 512;
    int nrhs = size == SIZE_SMALL ? 8 : 16;

    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            Li[i][j] = j <= i ? (int32_t)l_of(i, j) : 0;
            L[i][j] = Li[i][j];
        }
    for (int r = 0; r < nrhs; r++)
        for (int i = 0; i < n; i++)
            X0[r][i] = (int32_t)x0_of(r, i);
    uint64_t h = CK_INIT;
    for (int r = 0; r < nrhs; r++)
        for (int i = 0; i < n; i++) {
            int64_t b = 0;
            for (int j = 0; j <= i; j++)
                b += (int64_t)Li[i][j] * X0[r][j];
            Bv[r][i] = (double)b;
            X[r][i] = 0.0;
            h = ck_add(h, b);
        }

    simpipe_roi(1);
    trisolv(n, nrhs);
    simpipe_roi(0);

    for (int r = 0; r < nrhs; r++)
        for (int i = 0; i < n; i++) {
            if (X[r][i] != (double)X0[r][i])
                bench_fail(prog, "x differs from the known solution");
            h = ck_add(h, (int64_t)X[r][i]);
        }
    printf("%s %s n=%d rhs=%d checksum=%016llx\n", prog, size_names[size], n, nrhs, (unsigned long long)h);
    return 0;
}

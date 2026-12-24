/* loop-stencil2d: a 2D Jacobi-style five-point stencil, written as plain
 * affine loops over two static grids.
 *
 * Each sweep replaces every interior point by the mean of its four
 * neighbours, reading one grid and writing the other; the boundary stays
 * fixed. One time step is two sweeps (A to B, then B to A). The kernel
 * streams three rows of the source grid at once, so its cost depends on
 * whether those rows stay in the cache between sweeps. The timed region is
 * all time steps.
 *
 *   loop-stencil2d [small|medium]
 *     small   64 x 64 grid, 5 time steps (10 sweeps)
 *     medium  256 x 256 grid, 8 time steps (16 sweeps)
 *
 * The grid starts with integers below 256 and a sweep only adds and divides
 * by four, so after S sweeps every value is an exact multiple of 4^-S.
 * Self-check: the same sweeps on 64-bit integers holding 4^s times each
 * value (a sweep then just sums the four neighbours and multiplies the
 * boundary by four) must give exactly 4^S times the final grid.
 */
#include "bench.h"

#define NMAX 256

static double A[NMAX][NMAX], B[NMAX][NMAX];
static int64_t U[NMAX][NMAX], V[NMAX][NMAX];

static __attribute__((noinline)) void jacobi(int n, int steps) {
    for (int t = 0; t < steps; t++) {
        for (int i = 1; i < n - 1; i++)
            for (int j = 1; j < n - 1; j++)
                B[i][j] = (A[i - 1][j] + A[i + 1][j] + A[i][j - 1] + A[i][j + 1]) * 0.25;
        for (int i = 1; i < n - 1; i++)
            for (int j = 1; j < n - 1; j++)
                A[i][j] = (B[i - 1][j] + B[i + 1][j] + B[i][j - 1] + B[i][j + 1]) * 0.25;
    }
}

/* One scaled integer sweep: dst = 4^(s+1) * grid(s+1) from src = 4^s * grid(s). */
static void sweep_scaled(int n, int64_t (*dst)[NMAX], int64_t (*src)[NMAX]) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            if (i == 0 || j == 0 || i == n - 1 || j == n - 1)
                dst[i][j] = 4 * src[i][j];
            else
                dst[i][j] = src[i - 1][j] + src[i + 1][j] + src[i][j - 1] + src[i][j + 1];
        }
}

int main(int argc, char **argv) {
    const char *prog = "loop-stencil2d";
    int size = bench_size(argc, argv, prog);
    int n = size == SIZE_SMALL ? 64 : 256;
    int steps = size == SIZE_SMALL ? 5 : 8;

    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            int64_t v = (int64_t)(mix64((uint64_t)(i * NMAX + j)) & 255);
            A[i][j] = (double)v;
            B[i][j] = (double)v; /* the boundary of B must match A */
            U[i][j] = v;
        }

    simpipe_roi(1);
    jacobi(n, steps);
    simpipe_roi(0);

    for (int t = 0; t < steps; t++) {
        sweep_scaled(n, V, U);
        sweep_scaled(n, U, V);
    }
    double scale = 1.0;
    for (int s = 0; s < 2 * steps; s++)
        scale *= 4.0;
    uint64_t h = CK_INIT;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            double scaled = A[i][j] * scale; /* exact: a power of two */
            if (scaled != (double)U[i][j])
                bench_fail(prog, "the grid differs from the scaled integer sweeps");
            h = ck_add(h, U[i][j]);
        }
    printf("%s %s n=%d steps=%d checksum=%016llx\n", prog, size_names[size], n, steps, (unsigned long long)h);
    return 0;
}

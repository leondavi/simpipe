/* A barrier-heavy iterative 2-D stencil (Jacobi relaxation).
 *
 * Usage: par-stencil [threads] [n] [steps]
 * An n x n grid of integers relaxes for `steps` steps: every interior point
 * becomes (4 x itself + its four neighbours) / 8, the border stays fixed.
 * Threads own blocks of rows, read one row of each neighbouring block per
 * step (true sharing at the block edges) and meet at a pthread barrier
 * after every step, so small grids are dominated by the barrier. The
 * result is compared with a serial run. */
#include "par_common.h"

static int32_t *grid[2];
static long n, steps;
static int nt;
static pthread_barrier_t bar;

static void relax(int32_t *dst, const int32_t *src, long lo, long hi) {
    for (long i = lo; i < hi; i++) {
        for (long j = 0; j < n; j++) {
            long k = i * n + j;
            if (i == 0 || j == 0 || i == n - 1 || j == n - 1)
                dst[k] = src[k];
            else
                dst[k] = (4 * src[k] + src[k - 1] + src[k + 1] + src[k - n] + src[k + n]) / 8;
        }
    }
}

static void *work(void *p) {
    long lo, hi;
    block_range(n, (int)(size_t)p, nt, &lo, &hi);
    for (long s = 0; s < steps; s++) {
        relax(grid[(s + 1) & 1], grid[s & 1], lo, hi);
        pthread_barrier_wait(&bar);
    }
    return 0;
}

int main(int argc, char **argv) {
    nt = thread_count(argc, argv, 1);
    n = arg_long(argc, argv, 2, 64, 3);
    steps = arg_long(argc, argv, 3, 16, 0);
    int32_t *check[2];
    for (int k = 0; k < 2; k++) {
        grid[k] = xmalloc(n * n, sizeof(int32_t));
        check[k] = xmalloc(n * n, sizeof(int32_t));
    }
    for (long k = 0; k < n * n; k++) grid[0][k] = check[0][k] = (int32_t)(mix64(k) % 100000);
    pthread_barrier_init(&bar, 0, nt);
    par_roi(1);
    run_threads(nt, work);
    par_roi(0);
    for (long s = 0; s < steps; s++) relax(check[(s + 1) & 1], check[s & 1], 0, n);
    int ok = 1;
    uint64_t h = FNV_INIT;
    const int32_t *out = grid[steps & 1];
    for (long k = 0; k < n * n; k++) {
        ok &= out[k] == check[steps & 1][k];
        h = fnv_add(h, (uint32_t)out[k]);
    }
    char what[96];
    snprintf(what, sizeof what, "stencil threads %d n %ld steps %ld", nt, n, steps);
    return finish(what, h, ok);
}

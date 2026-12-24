/* A barrier-synchronized 1-D stencil (Jacobi relaxation).
 *
 * Usage: mt-stencil [threads] [points] [steps]
 * Each step every point becomes the mean of its neighbours (integer
 * arithmetic, fixed ends). Threads own contiguous blocks and meet at a
 * pthread barrier after each step; the result is compared with a serial
 * computation. */
#include "mt_common.h"

static long *grid[2];
static long points, steps;
static int nthreads;
static pthread_barrier_t bar;

static void relax(long *dst, const long *src, long lo, long hi) {
    for (long i = lo; i < hi; i++) {
        if (i == 0 || i == points - 1)
            dst[i] = src[i];
        else
            dst[i] = (src[i - 1] + 2 * src[i] + src[i + 1]) / 4;
    }
}

static void *work(void *p) {
    long id = (long)(size_t)p;
    long lo = points * id / nthreads, hi = points * (id + 1) / nthreads;
    for (long s = 0; s < steps; s++) {
        relax(grid[(s + 1) & 1], grid[s & 1], lo, hi);
        pthread_barrier_wait(&bar);
    }
    return 0;
}

int main(int argc, char **argv) {
    nthreads = thread_count(argc, argv, 1);
    points = argc > 2 ? strtol(argv[2], 0, 10) : 4096;
    steps = argc > 3 ? strtol(argv[3], 0, 10) : 40;
    long *check[2];
    for (int k = 0; k < 2; k++) {
        grid[k] = calloc(points, sizeof(long));
        check[k] = calloc(points, sizeof(long));
        if (!grid[k] || !check[k]) return 2;
    }
    for (long i = 0; i < points; i++) grid[0][i] = check[0][i] = (i * 7919) % 100000;
    pthread_barrier_init(&bar, 0, nthreads);
    pthread_t t[MAX_THREADS];
    for (long i = 0; i < nthreads; i++) spawn(&t[i], work, (void *)(size_t)i);
    join_all(t, nthreads);
    for (long s = 0; s < steps; s++) relax(check[(s + 1) & 1], check[s & 1], 0, points);
    long sum = 0, bad = 0;
    for (long i = 0; i < points; i++) {
        sum += grid[steps & 1][i];
        bad += grid[steps & 1][i] != check[steps & 1][i];
    }
    printf("threads %d points %ld steps %ld checksum %ld %s\n", nthreads, points, steps, sum, bad ? "WRONG" : "ok");
    return bad ? 1 : 0;
}

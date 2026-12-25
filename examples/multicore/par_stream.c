/* Memory-bandwidth scaling: one STREAM-style triad stream per thread.
 *
 * Usage: par-stream [threads] [elements] [passes]
 * Three arrays of 64-bit integers, a = b + 3 c, `passes` times. Each thread
 * initializes and then streams through its own contiguous block of the
 * three arrays, meeting the others at a barrier after every pass. The
 * default size (6 MiB in all) is larger than a typical L3, so every pass
 * goes to memory and adding threads adds requests, not bandwidth, once the
 * memory system is saturated. The result has a closed form. */
#include "par_common.h"

static uint64_t *a, *b, *c;
static long elems, passes;
static int nt;
static pthread_barrier_t bar;

static void *stream(void *p) {
    long lo, hi;
    block_range(elems, (int)(size_t)p, nt, &lo, &hi);
    for (long i = lo; i < hi; i++) {
        b[i] = (uint64_t)i;
        c[i] = 2 * (uint64_t)i + 1;
    }
    pthread_barrier_wait(&bar);
    for (long s = 0; s < passes; s++) {
        for (long i = lo; i < hi; i++) a[i] = b[i] + 3 * c[i];
        pthread_barrier_wait(&bar);
    }
    return 0;
}

int main(int argc, char **argv) {
    nt = thread_count(argc, argv, 1);
    elems = arg_long(argc, argv, 2, 1L << 18, 1);
    passes = arg_long(argc, argv, 3, 2, 1);
    a = xmalloc(elems, sizeof *a);
    b = xmalloc(elems, sizeof *b);
    c = xmalloc(elems, sizeof *c);
    pthread_barrier_init(&bar, 0, nt);
    par_roi(1);
    run_threads(nt, stream);
    par_roi(0);
    /* a[i] = 7 i + 3 */
    uint64_t n = (uint64_t)elems, sum = 0, h = FNV_INIT;
    int ok = 1;
    for (long i = 0; i < elems; i++) {
        ok &= a[i] == 7 * (uint64_t)i + 3;
        sum += a[i];
    }
    ok &= sum == 7 * (n * (n - 1) / 2) + 3 * n;
    h = fnv_add(fnv_add(h, n), sum);
    char what[112];
    snprintf(what, sizeof what, "stream threads %d elements %ld passes %ld bytes %llu", nt, elems, passes,
             (unsigned long long)(24 * n * (uint64_t)passes));
    return finish(what, h, ok);
}

/* First-touch placement: who initializes the data decides where it lives.
 *
 * Usage: par-firsttouch [threads] [elements] [serial|parallel] [passes]
 * An array of 64-bit integers is initialized either by thread 0 alone
 * (serial) or by every thread for its own block (parallel). After a
 * barrier, in the measured region, every thread sums its own block
 * `passes` times. The same threads do both phases, so each block is summed
 * on the core that initialized it in the parallel case.
 *
 * On a NUMA machine the operating system places each page in the memory
 * of the node that touches it first. simpipe has one flat memory, but the
 * same choice decides where the data sits in the caches: initialized
 * serially, the array is dirty in thread 0's core, so the other cores'
 * first reads are coherence transfers from that core (and cross the
 * interconnect when there is one); initialized in parallel, each block is
 * already in the cache of the core that uses it. Keep each block smaller
 * than the L2 to see the effect. */
#include "par_common.h"

static uint64_t *data;
static long elems, passes;
static int nt, parallel_init;
static pthread_barrier_t bar;
static struct padded partial[MAX_THREADS];

static void fill(long lo, long hi) {
    for (long i = lo; i < hi; i++) data[i] = (uint64_t)i * 3 + 1;
}

static void *worker(void *p) {
    int id = (int)(size_t)p;
    long lo, hi;
    block_range(elems, id, nt, &lo, &hi);
    if (parallel_init)
        fill(lo, hi);
    else if (id == 0)
        fill(0, elems);
    pthread_barrier_wait(&bar);
    if (id == 0) par_roi(1);
    uint64_t s = 0;
    for (long k = 0; k < passes; k++)
        for (long i = lo; i < hi; i++) s += data[i];
    partial[id].v = s;
    pthread_barrier_wait(&bar);
    if (id == 0) par_roi(0);
    return 0;
}

int main(int argc, char **argv) {
    nt = thread_count(argc, argv, 1);
    elems = arg_long(argc, argv, 2, 1L << 15, 1);
    const char *mode = arg_str(argc, argv, 3, "parallel");
    passes = arg_long(argc, argv, 4, 1, 1);
    if (strcmp(mode, "parallel") == 0) {
        parallel_init = 1;
    } else if (strcmp(mode, "serial") != 0) {
        fprintf(stderr, "usage: par-firsttouch [threads] [elements] [serial|parallel] [passes]\n");
        return 2;
    }
    data = xmalloc(elems, sizeof *data);
    pthread_barrier_init(&bar, 0, nt);
    run_threads(nt, worker);
    /* sum of 3 i + 1 for i < n, `passes` times */
    uint64_t n = (uint64_t)elems, total = 0;
    for (int i = 0; i < nt; i++) total += partial[i].v;
    uint64_t want = (3 * (n * (n - 1) / 2) + n) * (uint64_t)passes;
    uint64_t h = fnv_add(fnv_add(FNV_INIT, n), total);
    char what[112];
    snprintf(what, sizeof what, "firsttouch %s threads %d elements %ld passes %ld", mode, nt, elems, passes);
    return finish(what, h, total == want);
}

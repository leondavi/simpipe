/* Parallel histogram: shared bins updated with atomics, or private
 * per-thread histograms merged at the end.
 *
 * Usage: par-histogram [threads] [items] [atomic|private]
 * Item i falls into bin mix64(i) mod 256. Each thread hashes a contiguous
 * block of the items (so there is no input to load) and counts them:
 *   atomic   every count is an atomic add on one shared array of 256 bins,
 *            whose lines (8 bins each) move between the cores;
 *   private  every thread counts in its own array, then adds it to the
 *            shared bins under a mutex once.
 * Both give the same histogram; the main thread recounts it serially. */
#include "par_common.h"

#define BINS 256

static uint64_t bins[BINS];
static long items;
static int nt, private_mode;
static pthread_mutex_t merge_lock = PTHREAD_MUTEX_INITIALIZER;

static inline unsigned bin_of(long i) {
    return (unsigned)(mix64((uint64_t)i) & (BINS - 1));
}

static void *count(void *p) {
    long lo, hi;
    block_range(items, (int)(size_t)p, nt, &lo, &hi);
    if (private_mode) {
        uint64_t mine[BINS];
        memset(mine, 0, sizeof mine);
        for (long i = lo; i < hi; i++) mine[bin_of(i)]++;
        pthread_mutex_lock(&merge_lock);
        for (int k = 0; k < BINS; k++) bins[k] += mine[k];
        pthread_mutex_unlock(&merge_lock);
    } else {
        for (long i = lo; i < hi; i++) __atomic_fetch_add(&bins[bin_of(i)], 1, __ATOMIC_RELAXED);
    }
    return 0;
}

int main(int argc, char **argv) {
    nt = thread_count(argc, argv, 1);
    items = arg_long(argc, argv, 2, 40000, 1);
    const char *mode = arg_str(argc, argv, 3, "atomic");
    if (strcmp(mode, "private") == 0) {
        private_mode = 1;
    } else if (strcmp(mode, "atomic") != 0) {
        fprintf(stderr, "usage: par-histogram [threads] [items] [atomic|private]\n");
        return 2;
    }
    par_roi(1);
    run_threads(nt, count);
    par_roi(0);
    uint64_t check[BINS];
    memset(check, 0, sizeof check);
    for (long i = 0; i < items; i++) check[bin_of(i)]++;
    int ok = 1;
    uint64_t h = FNV_INIT, total = 0;
    for (int k = 0; k < BINS; k++) {
        ok &= bins[k] == check[k];
        total += bins[k];
        h = fnv_add(h, bins[k]);
    }
    ok &= total == (uint64_t)items;
    char what[96];
    snprintf(what, sizeof what, "histogram %s threads %d items %ld", mode, nt, items);
    return finish(what, h, ok);
}

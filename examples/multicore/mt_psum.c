/* Parallel sum with a reduction.
 *
 * Usage: mt-psum [threads] [elements]
 * Each thread fills and sums its own slice of an array, then adds its
 * partial sum to the total under a mutex. The result is checked against the
 * closed form, so the program fails (exit 1) if any update is lost. */
#include "mt_common.h"

static long *data;
static long n_elem;
static long total;
static pthread_mutex_t total_lock = PTHREAD_MUTEX_INITIALIZER;

struct slice { long lo, hi; };

static void *work(void *p) {
    struct slice *s = p;
    for (long i = s->lo; i < s->hi; i++) data[i] = i % 1000;
    long sum = 0;
    for (long i = s->lo; i < s->hi; i++) sum += data[i];
    pthread_mutex_lock(&total_lock);
    total += sum;
    pthread_mutex_unlock(&total_lock);
    return 0;
}

int main(int argc, char **argv) {
    int nt = thread_count(argc, argv, 1);
    n_elem = argc > 2 ? strtol(argv[2], 0, 10) : 1L << 18;
    data = malloc(n_elem * sizeof *data);
    if (!data) return 2;
    pthread_t t[MAX_THREADS];
    struct slice s[MAX_THREADS];
    for (int i = 0; i < nt; i++) {
        s[i].lo = n_elem * i / nt;
        s[i].hi = n_elem * (i + 1) / nt;
    }
    spawn_all(t, nt, work, s, sizeof s[0]);
    join_all(t, nt);
    /* sum of i % 1000 for i < n */
    long full = n_elem / 1000, rest = n_elem % 1000;
    long expect = full * (999L * 1000 / 2) + rest * (rest - 1) / 2;
    printf("threads %d elements %ld sum %ld %s\n", nt, n_elem, total, total == expect ? "ok" : "WRONG");
    return total == expect ? 0 : 1;
}

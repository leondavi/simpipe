/* Lock contention: one shared counter behind a mutex, a spinlock, or no
 * lock at all (an atomic add).
 *
 * Usage: par-locks [threads] [increments] [mutex|spin|atomic]
 * The threads share `increments` increments of one counter, each doing a
 * contiguous share of them, with a little private work between two
 * increments:
 *   mutex    pthread_mutex_lock / unlock around the increment: waiters
 *            sleep on a futex once the lock is contended;
 *   spin     pthread_spin_lock / unlock: waiters spin on the lock's line;
 *   atomic   one atomic add, no lock.
 * The mutex, the spinlock and the counter sit in separate cache lines.
 * The final count must equal `increments`. */
#include "par_common.h"

static struct padded counter;
static _Alignas(64) pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
static _Alignas(64) pthread_spinlock_t spin;
static long increments;
static int nt, mode;
static struct padded work_out[MAX_THREADS];

enum { MUTEX, SPIN, ATOMIC };

static void *hammer(void *p) {
    int id = (int)(size_t)p;
    long lo, hi;
    block_range(increments, id, nt, &lo, &hi);
    const int how = mode;
    uint64_t local = 0;
    for (long i = lo; i < hi; i++) {
        local = mix64(local + (uint64_t)i); /* private work */
        switch (how) {
        case MUTEX:
            pthread_mutex_lock(&mutex);
            counter.v++;
            pthread_mutex_unlock(&mutex);
            break;
        case SPIN:
            pthread_spin_lock(&spin);
            counter.v++;
            pthread_spin_unlock(&spin);
            break;
        default:
            __atomic_fetch_add(&counter.v, 1, __ATOMIC_RELAXED);
        }
    }
    work_out[id].v = local;
    return 0;
}

int main(int argc, char **argv) {
    nt = thread_count(argc, argv, 1);
    increments = arg_long(argc, argv, 2, 20000, 0);
    const char *name = arg_str(argc, argv, 3, "mutex");
    if (strcmp(name, "mutex") == 0) {
        mode = MUTEX;
    } else if (strcmp(name, "spin") == 0) {
        mode = SPIN;
    } else if (strcmp(name, "atomic") == 0) {
        mode = ATOMIC;
    } else {
        fprintf(stderr, "usage: par-locks [threads] [increments] [mutex|spin|atomic]\n");
        return 2;
    }
    pthread_spin_init(&spin, PTHREAD_PROCESS_PRIVATE);
    par_roi(1);
    run_threads(nt, hammer);
    par_roi(0);
    int ok = counter.v == (uint64_t)increments;
    uint64_t h = fnv_add(FNV_INIT, counter.v);
    char what[96];
    snprintf(what, sizeof what, "locks %s threads %d increments %ld counter %llu", name, nt, increments,
             (unsigned long long)counter.v);
    return finish(what, h, ok);
}

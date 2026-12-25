/* Task parallelism: a work queue with condition variables.
 *
 * Usage: par-workqueue [workers] [tasks]
 * The main thread puts tasks 0..tasks-1 into a bounded queue of 16 slots
 * guarded by a mutex and two condition variables (not full, not empty),
 * then one stop marker per worker. The workers take tasks in arrival
 * order; task i costs a loop of 32 x (1 + i mod 8) hash steps, so the work
 * is uneven and dynamic scheduling balances it. Each result goes to its
 * own slot, so the results do not depend on which worker ran which task.
 * The main thread recomputes them serially. */
#include "par_common.h"

#define SLOTS 16
#define STOP (-1L)

static long queue[SLOTS];
static int head, tail, used;
static pthread_mutex_t qlock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t not_full = PTHREAD_COND_INITIALIZER;
static pthread_cond_t not_empty = PTHREAD_COND_INITIALIZER;
static uint64_t *result;
static struct padded done_by[MAX_THREADS];

static uint64_t task(long i) {
    uint64_t h = (uint64_t)i;
    for (long k = 0; k < 32 * (1 + i % 8); k++) h = mix64(h);
    return h;
}

static void put(long v) {
    pthread_mutex_lock(&qlock);
    while (used == SLOTS) pthread_cond_wait(&not_full, &qlock);
    queue[tail] = v;
    tail = (tail + 1) % SLOTS;
    used++;
    pthread_cond_signal(&not_empty);
    pthread_mutex_unlock(&qlock);
}

static long take(void) {
    pthread_mutex_lock(&qlock);
    while (used == 0) pthread_cond_wait(&not_empty, &qlock);
    long v = queue[head];
    head = (head + 1) % SLOTS;
    used--;
    pthread_cond_signal(&not_full);
    pthread_mutex_unlock(&qlock);
    return v;
}

static void *worker(void *p) {
    int id = (int)(size_t)p;
    for (long i; (i = take()) != STOP;) {
        result[i] = task(i);
        done_by[id].v++;
    }
    return 0;
}

int main(int argc, char **argv) {
    int nw = thread_count(argc, argv, 1);
    long tasks = arg_long(argc, argv, 2, 600, 0);
    result = xmalloc(tasks, sizeof *result);
    pthread_t t[MAX_THREADS];
    par_roi(1);
    for (long i = 0; i < nw; i++) spawn(&t[i], worker, (void *)(size_t)i);
    for (long i = 0; i < tasks; i++) put(i);
    for (int i = 0; i < nw; i++) put(STOP);
    join_all(t, nw);
    par_roi(0);
    int ok = 1;
    uint64_t h = FNV_INIT, done = 0;
    for (long i = 0; i < tasks; i++) {
        ok &= result[i] == task(i);
        h = fnv_add(h, result[i]);
    }
    for (int i = 0; i < nw; i++) done += done_by[i].v;
    ok &= done == (uint64_t)tasks;
    char what[96];
    snprintf(what, sizeof what, "workqueue workers %d tasks %ld", nw, tasks);
    return finish(what, h, ok);
}

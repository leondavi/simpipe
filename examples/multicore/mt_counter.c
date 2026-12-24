/* A shared counter protected by a mutex.
 *
 * Usage: mt-counter [threads] [increments per thread]
 * Every thread increments one counter under a pthread mutex; the lock and
 * the counter move between the cores' caches on every critical section. */
#include "mt_common.h"

static long counter;
static long per_thread;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;

static void *work(void *p) {
    (void)p;
    for (long i = 0; i < per_thread; i++) {
        pthread_mutex_lock(&lock);
        counter++;
        pthread_mutex_unlock(&lock);
    }
    return 0;
}

int main(int argc, char **argv) {
    int nt = thread_count(argc, argv, 1);
    per_thread = argc > 2 ? strtol(argv[2], 0, 10) : 2000;
    pthread_t t[MAX_THREADS];
    char dummy[MAX_THREADS];
    spawn_all(t, nt, work, dummy, 1);
    join_all(t, nt);
    long expect = per_thread * nt;
    printf("threads %d counter %ld %s\n", nt, counter, counter == expect ? "ok" : "WRONG");
    return counter == expect ? 0 : 1;
}

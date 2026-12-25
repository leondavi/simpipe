/* POSIX threads primitives, one check each.
 *
 * Usage: mt-pthreads [threads]
 * Mutexes (normal, recursive, error-checking, timed), condition variables
 * (signal, broadcast, timed waits), read-write locks, barriers, semaphores
 * (with timed waits), thread-local storage, pthread_once, detached threads,
 * the values pthread_join returns, sleeping threads, CPU affinity and
 * sched_getcpu. Each check prints its name and "ok"; the program exits 1 if
 * any fails. Timeouts are measured on the simulated clock. */
#define _GNU_SOURCE
#include <errno.h>
#include <pthread.h>
#include <sched.h>
#include <semaphore.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

#define MAX_THREADS 16

static int nthreads;
static int failures;

static void check(const char *name, int ok) {
    printf("%-22s %s\n", name, ok ? "ok" : "FAILED");
    if (!ok) failures++;
}

static void spawn(pthread_t *t, void *(*fn)(void *), void *arg) {
    if (pthread_create(t, 0, fn, arg) != 0) {
        fprintf(stderr, "pthread_create failed (simpipe: run with --multithreaded)\n");
        exit(2);
    }
}

static long long now_ns(clockid_t c) {
    struct timespec ts;
    clock_gettime(c, &ts);
    return ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

/* An absolute time `ns` nanoseconds from now on clock `c`. */
static struct timespec after_ns(clockid_t c, long long ns) {
    long long t = now_ns(c) + ns;
    struct timespec ts = {t / 1000000000LL, t % 1000000000LL};
    return ts;
}

/* ---- mutexes ---------------------------------------------------------- */
static pthread_mutex_t m_normal = PTHREAD_MUTEX_INITIALIZER;
static long counter;
enum { ITERS = 200 };

static void *count_up(void *p) {
    (void)p;
    for (int i = 0; i < ITERS; i++) {
        pthread_mutex_lock(&m_normal);
        counter++;
        pthread_mutex_unlock(&m_normal);
    }
    return 0;
}

static void test_mutexes(void) {
    pthread_t t[MAX_THREADS];
    counter = 0;
    for (int i = 0; i < nthreads; i++) spawn(&t[i], count_up, 0);
    for (int i = 0; i < nthreads; i++) pthread_join(t[i], 0);
    check("mutex normal", counter == (long)nthreads * ITERS);

    pthread_mutexattr_t a;
    pthread_mutex_t m;
    pthread_mutexattr_init(&a);
    pthread_mutexattr_settype(&a, PTHREAD_MUTEX_RECURSIVE);
    pthread_mutex_init(&m, &a);
    int ok = pthread_mutex_lock(&m) == 0 && pthread_mutex_lock(&m) == 0 && pthread_mutex_trylock(&m) == 0;
    ok = ok && pthread_mutex_unlock(&m) == 0 && pthread_mutex_unlock(&m) == 0 && pthread_mutex_unlock(&m) == 0;
    ok = ok && pthread_mutex_unlock(&m) == EPERM;
    check("mutex recursive", ok);
    pthread_mutex_destroy(&m);

    pthread_mutexattr_settype(&a, PTHREAD_MUTEX_ERRORCHECK);
    pthread_mutex_init(&m, &a);
    ok = pthread_mutex_unlock(&m) == EPERM && pthread_mutex_lock(&m) == 0 && pthread_mutex_lock(&m) == EDEADLK;
    ok = ok && pthread_mutex_trylock(&m) == EBUSY && pthread_mutex_unlock(&m) == 0;
    check("mutex errorcheck", ok);
    pthread_mutex_destroy(&m);
    pthread_mutexattr_destroy(&a);
}

static pthread_mutex_t m_held = PTHREAD_MUTEX_INITIALIZER;
static sem_t s_held, s_release;

static void *hold_mutex(void *p) {
    (void)p;
    pthread_mutex_lock(&m_held);
    sem_post(&s_held);
    sem_wait(&s_release);
    pthread_mutex_unlock(&m_held);
    return 0;
}

static void test_timedlock(void) {
    pthread_t t;
    sem_init(&s_held, 0, 0);
    sem_init(&s_release, 0, 0);
    spawn(&t, hold_mutex, 0);
    sem_wait(&s_held);
    long long t0 = now_ns(CLOCK_REALTIME);
    struct timespec until = after_ns(CLOCK_REALTIME, 200000);
    int r = pthread_mutex_timedlock(&m_held, &until);
    long long waited = now_ns(CLOCK_REALTIME) - t0;
    sem_post(&s_release);
    until = after_ns(CLOCK_REALTIME, 1000000000LL);
    int r2 = pthread_mutex_timedlock(&m_held, &until);
    pthread_mutex_unlock(&m_held);
    pthread_join(t, 0);
    check("mutex timedlock", r == ETIMEDOUT && waited >= 200000 && r2 == 0);
}

/* ---- condition variables --------------------------------------------- */
static pthread_mutex_t c_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t c_cond = PTHREAD_COND_INITIALIZER;
static int c_ready, c_go, c_woken;

static void *cond_waiter(void *p) {
    (void)p;
    pthread_mutex_lock(&c_lock);
    c_ready++;
    pthread_cond_broadcast(&c_cond);
    while (!c_go) pthread_cond_wait(&c_cond, &c_lock);
    c_woken++;
    pthread_mutex_unlock(&c_lock);
    return 0;
}

static void test_condvars(void) {
    pthread_t t[MAX_THREADS];
    c_ready = c_go = c_woken = 0;
    for (int i = 0; i < nthreads; i++) spawn(&t[i], cond_waiter, 0);
    pthread_mutex_lock(&c_lock);
    while (c_ready < nthreads) pthread_cond_wait(&c_cond, &c_lock);
    c_go = 1;
    pthread_cond_broadcast(&c_cond);
    pthread_mutex_unlock(&c_lock);
    for (int i = 0; i < nthreads; i++) pthread_join(t[i], 0);
    check("cond broadcast", c_woken == nthreads);

    /* signal: one waiter at a time. */
    c_ready = c_go = c_woken = 0;
    for (int i = 0; i < 2; i++) spawn(&t[i], cond_waiter, 0);
    pthread_mutex_lock(&c_lock);
    while (c_ready < 2) pthread_cond_wait(&c_cond, &c_lock);
    c_go = 1;
    pthread_cond_signal(&c_cond);
    pthread_cond_signal(&c_cond);
    pthread_mutex_unlock(&c_lock);
    for (int i = 0; i < 2; i++) pthread_join(t[i], 0);
    check("cond signal", c_woken == 2);

    /* A timed wait nobody signals: ETIMEDOUT after the time has passed. */
    pthread_mutex_lock(&c_lock);
    long long t0 = now_ns(CLOCK_REALTIME);
    struct timespec until = after_ns(CLOCK_REALTIME, 300000);
    int r = 0;
    while (r == 0) r = pthread_cond_timedwait(&c_cond, &c_lock, &until);
    long long waited = now_ns(CLOCK_REALTIME) - t0;
    pthread_mutex_unlock(&c_lock);
    check("cond timedwait", r == ETIMEDOUT && waited >= 300000);

    /* The same on CLOCK_MONOTONIC (pthread_condattr_setclock). */
    pthread_condattr_t ca;
    pthread_cond_t mc;
    pthread_condattr_init(&ca);
    pthread_condattr_setclock(&ca, CLOCK_MONOTONIC);
    pthread_cond_init(&mc, &ca);
    pthread_mutex_lock(&c_lock);
    t0 = now_ns(CLOCK_MONOTONIC);
    until = after_ns(CLOCK_MONOTONIC, 150000);
    r = 0;
    while (r == 0) r = pthread_cond_timedwait(&mc, &c_lock, &until);
    waited = now_ns(CLOCK_MONOTONIC) - t0;
    pthread_mutex_unlock(&c_lock);
    pthread_cond_destroy(&mc);
    pthread_condattr_destroy(&ca);
    check("cond timedwait mono", r == ETIMEDOUT && waited >= 150000);
}

/* ---- read-write locks ------------------------------------------------- */
static pthread_rwlock_t rw = PTHREAD_RWLOCK_INITIALIZER;
static int rw_readers, rw_max_readers, rw_writers_inside, rw_bad;
static pthread_mutex_t rw_stat = PTHREAD_MUTEX_INITIALIZER;
static pthread_barrier_t rw_bar;

static void *rw_reader(void *p) {
    (void)p;
    pthread_rwlock_rdlock(&rw);
    pthread_mutex_lock(&rw_stat);
    rw_readers++;
    if (rw_readers > rw_max_readers) rw_max_readers = rw_readers;
    if (rw_writers_inside) rw_bad = 1;
    pthread_mutex_unlock(&rw_stat);
    /* Every reader holds the lock at once. */
    pthread_barrier_wait(&rw_bar);
    pthread_mutex_lock(&rw_stat);
    rw_readers--;
    pthread_mutex_unlock(&rw_stat);
    pthread_rwlock_unlock(&rw);
    return 0;
}

static void *rw_writer(void *p) {
    long *v = p;
    for (int i = 0; i < 50; i++) {
        pthread_rwlock_wrlock(&rw);
        rw_writers_inside++;
        if (rw_writers_inside != 1 || rw_readers) rw_bad = 1;
        (*v)++;
        rw_writers_inside--;
        pthread_rwlock_unlock(&rw);
    }
    return 0;
}

static void test_rwlock(void) {
    pthread_t t[MAX_THREADS];
    int n = nthreads < 2 ? 2 : nthreads;
    if (n > MAX_THREADS) n = MAX_THREADS;
    pthread_barrier_init(&rw_bar, 0, n);
    for (int i = 0; i < n; i++) spawn(&t[i], rw_reader, 0);
    for (int i = 0; i < n; i++) pthread_join(t[i], 0);
    pthread_barrier_destroy(&rw_bar);
    int ok = rw_max_readers == n;
    long value = 0;
    for (int i = 0; i < n; i++) spawn(&t[i], rw_writer, &value);
    for (int i = 0; i < n; i++) pthread_join(t[i], 0);
    ok = ok && value == 50L * n && !rw_bad;
    ok = ok && pthread_rwlock_rdlock(&rw) == 0 && pthread_rwlock_trywrlock(&rw) == EBUSY &&
         pthread_rwlock_tryrdlock(&rw) == 0 && pthread_rwlock_unlock(&rw) == 0 && pthread_rwlock_unlock(&rw) == 0;
    check("rwlock", ok);
}

/* ---- barriers --------------------------------------------------------- */
static pthread_barrier_t bar;
static int bar_phase[MAX_THREADS][4];
static int bar_serial;

static void *bar_worker(void *p) {
    long id = (long)(intptr_t)p;
    for (int k = 0; k < 4; k++) {
        bar_phase[id][k] = k;
        if (pthread_barrier_wait(&bar) == PTHREAD_BARRIER_SERIAL_THREAD) __atomic_add_fetch(&bar_serial, 1, __ATOMIC_SEQ_CST);
        /* After the barrier every thread has finished phase k. */
        for (int j = 0; j < nthreads; j++)
            if (bar_phase[j][k] != k) bar_serial = -1000;
    }
    return 0;
}

static void test_barrier(void) {
    pthread_t t[MAX_THREADS];
    pthread_barrier_init(&bar, 0, nthreads);
    for (long i = 0; i < nthreads; i++) spawn(&t[i], bar_worker, (void *)(intptr_t)i);
    for (int i = 0; i < nthreads; i++) pthread_join(t[i], 0);
    pthread_barrier_destroy(&bar);
    check("barrier", bar_serial == 4);
}

/* ---- semaphores ------------------------------------------------------- */
static sem_t sem_items;
static long sem_consumed;

static void *sem_consumer(void *p) {
    (void)p;
    for (int i = 0; i < 20; i++) {
        sem_wait(&sem_items);
        __atomic_add_fetch(&sem_consumed, 1, __ATOMIC_SEQ_CST);
    }
    return 0;
}

static void test_semaphores(void) {
    pthread_t t[MAX_THREADS];
    sem_init(&sem_items, 0, 0);
    for (int i = 0; i < nthreads; i++) spawn(&t[i], sem_consumer, 0);
    for (int i = 0; i < 20 * nthreads; i++) sem_post(&sem_items);
    for (int i = 0; i < nthreads; i++) pthread_join(t[i], 0);
    int v = -1;
    sem_getvalue(&sem_items, &v);
    int ok = sem_consumed == 20L * nthreads && v == 0 && sem_trywait(&sem_items) == -1 && errno == EAGAIN;
    check("semaphore", ok);

    long long t0 = now_ns(CLOCK_REALTIME);
    struct timespec until = after_ns(CLOCK_REALTIME, 250000);
    int r = sem_timedwait(&sem_items, &until);
    int e = errno;
    long long waited = now_ns(CLOCK_REALTIME) - t0;
    sem_post(&sem_items);
    until = after_ns(CLOCK_REALTIME, 250000);
    int r2 = sem_timedwait(&sem_items, &until);
    check("semaphore timedwait", r == -1 && e == ETIMEDOUT && waited >= 250000 && r2 == 0);
    sem_destroy(&sem_items);
}

/* ---- thread-local storage, once, join values, detached ---------------- */
static __thread long tls_value = 42;
static __thread char tls_buf[64];

static void *tls_worker(void *p) {
    long id = (long)(intptr_t)p;
    int ok = tls_value == 42 && tls_buf[0] == 0;
    tls_value = 1000 + id;
    tls_buf[0] = (char)id;
    sched_yield();
    ok = ok && tls_value == 1000 + id && tls_buf[0] == (char)id;
    return (void *)(intptr_t)ok;
}

static void test_tls(void) {
    pthread_t t[MAX_THREADS];
    tls_value = 7;
    for (long i = 0; i < nthreads; i++) spawn(&t[i], tls_worker, (void *)(intptr_t)i);
    int ok = 1;
    for (int i = 0; i < nthreads; i++) {
        void *r;
        pthread_join(t[i], &r);
        ok = ok && r == (void *)1;
    }
    check("thread-local storage", ok && tls_value == 7);
}

static pthread_once_t once = PTHREAD_ONCE_INIT;
static int once_calls;
static void once_init(void) { once_calls++; }
static void *once_worker(void *p) {
    (void)p;
    pthread_once(&once, once_init);
    return 0;
}

static void test_once(void) {
    pthread_t t[MAX_THREADS];
    for (int i = 0; i < nthreads; i++) spawn(&t[i], once_worker, 0);
    pthread_once(&once, once_init);
    for (int i = 0; i < nthreads; i++) pthread_join(t[i], 0);
    check("pthread_once", once_calls == 1);
}

static void *exit_with(void *p) {
    long v = (long)(intptr_t)p;
    if (v % 2) pthread_exit((void *)(intptr_t)(v * 10));
    return (void *)(intptr_t)(v * 10);
}

static void test_join_values(void) {
    pthread_t t[MAX_THREADS];
    for (long i = 0; i < nthreads; i++) spawn(&t[i], exit_with, (void *)(intptr_t)i);
    int ok = 1;
    for (long i = 0; i < nthreads; i++) {
        void *r = 0;
        ok = ok && pthread_join(t[i], &r) == 0 && r == (void *)(intptr_t)(i * 10);
    }
    check("join return values", ok);
}

static sem_t det_done;
static void *detached(void *p) {
    (void)p;
    sem_post(&det_done);
    return 0;
}

static void test_detached(void) {
    sem_init(&det_done, 0, 0);
    pthread_attr_t a;
    pthread_attr_init(&a);
    pthread_attr_setdetachstate(&a, PTHREAD_CREATE_DETACHED);
    pthread_t t;
    for (int i = 0; i < nthreads; i++) {
        if (pthread_create(&t, &a, detached, 0) != 0) exit(2);
    }
    pthread_t u;
    spawn(&u, detached, 0);
    int ok = pthread_detach(u) == 0;
    for (int i = 0; i <= nthreads; i++) sem_wait(&det_done);
    pthread_attr_destroy(&a);
    check("detached threads", ok);
}

/* ---- sleeping threads ------------------------------------------------- */
static int order[3], order_n;
static pthread_mutex_t order_lock = PTHREAD_MUTEX_INITIALIZER;

static void *sleeper(void *p) {
    long us = (long)(intptr_t)p;
    struct timespec ts = {0, us * 1000};
    nanosleep(&ts, 0);
    pthread_mutex_lock(&order_lock);
    order[order_n++] = (int)us;
    pthread_mutex_unlock(&order_lock);
    return 0;
}

static void test_sleep(void) {
    pthread_t t[3];
    long us[3] = {300, 100, 200};
    long long t0 = now_ns(CLOCK_MONOTONIC);
    for (int i = 0; i < 3; i++) spawn(&t[i], sleeper, (void *)(intptr_t)us[i]);
    for (int i = 0; i < 3; i++) pthread_join(t[i], 0);
    long long took = now_ns(CLOCK_MONOTONIC) - t0;
    /* They wake in the order of their deadlines, and sleep concurrently. */
    check("nanosleep", order_n == 3 && order[0] == 100 && order[1] == 200 && order[2] == 300 && took >= 300000 &&
                           took < 600000);
}

/* ---- affinity --------------------------------------------------------- */
static void *pinned(void *p) {
    int cpu = (int)(intptr_t)p;
    cpu_set_t s;
    CPU_ZERO(&s);
    CPU_SET(cpu, &s);
    if (pthread_setaffinity_np(pthread_self(), sizeof s, &s) != 0) return (void *)0;
    cpu_set_t g;
    CPU_ZERO(&g);
    pthread_getaffinity_np(pthread_self(), sizeof g, &g);
    int ok = CPU_COUNT(&g) == 1 && CPU_ISSET(cpu, &g);
    for (int i = 0; i < 3; i++) {
        sched_yield();
        ok = ok && sched_getcpu() == cpu;
    }
    return (void *)(intptr_t)ok;
}

static void test_affinity(void) {
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    cpu_set_t s;
    CPU_ZERO(&s);
    int ok = sched_getaffinity(0, sizeof s, &s) == 0 && CPU_COUNT(&s) == ncpu && ncpu >= 1;
    pthread_t t[MAX_THREADS];
    int n = ncpu < nthreads ? (int)ncpu : nthreads;
    /* Thread i on CPU n-1-i. */
    for (long i = 0; i < n; i++) spawn(&t[i], pinned, (void *)(intptr_t)(n - 1 - i));
    for (int i = 0; i < n; i++) {
        void *r;
        pthread_join(t[i], &r);
        ok = ok && r == (void *)1;
    }
    check("affinity", ok);
}

int main(int argc, char **argv) {
    long n = argc > 1 ? strtol(argv[1], 0, 10) : sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1) n = 1;
    if (n > MAX_THREADS) n = MAX_THREADS;
    nthreads = (int)n;
    test_mutexes();
    test_timedlock();
    test_condvars();
    test_rwlock();
    test_barrier();
    test_semaphores();
    test_tls();
    test_once();
    test_join_values();
    test_detached();
    test_sleep();
    test_affinity();
    printf("threads %d: %s\n", nthreads, failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}

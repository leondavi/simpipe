/* Shared helpers of the multithreaded examples. */
#ifndef MT_COMMON_H
#define MT_COMMON_H
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#define MAX_THREADS 64

/* Thread count: argv[i] if given, else the number of hardware contexts the
 * machine offers (under simpipe: cores x hardware threads). */
static int thread_count(int argc, char **argv, int i) {
    long n = argc > i ? strtol(argv[i], 0, 10) : sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1) n = 1;
    if (n > MAX_THREADS) n = MAX_THREADS;
    return (int)n;
}

/* pthread_create, or exit with code 2 if no thread can be created (for
 * example when simpipe runs the program without sim.multithreaded). */
static void spawn(pthread_t *t, void *(*fn)(void *), void *arg) {
    if (pthread_create(t, 0, fn, arg) != 0) {
        fprintf(stderr, "pthread_create failed (simpipe: run with --multithreaded)\n");
        exit(2);
    }
}

static void spawn_all(pthread_t *t, int n, void *(*fn)(void *), void *args, size_t arg_size) {
    for (int i = 0; i < n; i++) spawn(&t[i], fn, (char *)args + i * arg_size);
}

static void join_all(pthread_t *t, int n) {
    for (int i = 0; i < n; i++) pthread_join(t[i], 0);
}
#endif

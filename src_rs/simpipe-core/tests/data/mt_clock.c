/* Threads of one process read one simulated clock and share one file system.
 *
 * Four threads each read CLOCK_MONOTONIC 200 times and append a line to one
 * shared file descriptor. Every reading must lie between the main thread's
 * readings before creating and after joining the threads, and each thread's
 * readings must never go backwards. Prints the check, the size of the file
 * (the shared offset keeps all four lines) and the elapsed nanoseconds.
 *
 * Built like examples/multicore (zig cc, riscv64-linux-musl, -pthread):
 *   zig cc -target riscv64-linux-musl -static -O2 -s -fno-pie -no-pie -pthread -o mt_clock.riscv64 mt_clock.c
 */
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define N 4
#define READS 200

static uint64_t t[N][READS];
static int fd;

static uint64_t now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static void *work(void *p) {
    long k = (long)p;
    for (int i = 0; i < READS; i++) {
        t[k][i] = now();
        volatile int x = 0;
        for (int j = 0; j < 50; j++) x += j;
    }
    char b[32];
    int n = snprintf(b, sizeof b, "thread %ld\n", k);
    if (write(fd, b, n) != n) return (void *)1;
    return 0;
}

int main(void) {
    fd = open("/log.txt", O_CREAT | O_WRONLY | O_TRUNC, 0644);
    if (fd < 0) return 2;
    uint64_t t0 = now();
    pthread_t th[N];
    for (long k = 0; k < N; k++) pthread_create(&th[k], 0, work, (void *)k);
    for (int k = 0; k < N; k++) pthread_join(th[k], 0);
    uint64_t t1 = now();
    int ok = t1 > t0;
    for (int k = 0; k < N; k++)
        for (int i = 0; i < READS; i++) {
            if (t[k][i] < t0 || t[k][i] > t1) ok = 0;
            if (i > 0 && t[k][i] < t[k][i - 1]) ok = 0;
        }
    close(fd);
    struct stat st;
    stat("/log.txt", &st);
    printf("clock %s file %ld elapsed %llu\n", ok ? "ok" : "WRONG", (long)st.st_size, (unsigned long long)(t1 - t0));
    return ok ? 0 : 1;
}

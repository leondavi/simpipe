/* A bounded producer/consumer queue with a mutex and condition variables.
 *
 * Usage: mt-prodcons [producers] [consumers] [items]
 * Producers put the numbers 1..items into a small ring buffer; consumers
 * take them out and add them up. The total must be items*(items+1)/2. */
#include "mt_common.h"

#define SLOTS 8

static long ring[SLOTS];
static int head, tail, count;
static long next_item = 1, items, consumed, total;
static pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t not_full = PTHREAD_COND_INITIALIZER;
static pthread_cond_t not_empty = PTHREAD_COND_INITIALIZER;

static void *producer(void *p) {
    (void)p;
    for (;;) {
        pthread_mutex_lock(&m);
        if (next_item > items) {
            pthread_mutex_unlock(&m);
            return 0;
        }
        while (count == SLOTS) pthread_cond_wait(&not_full, &m);
        ring[tail] = next_item++;
        tail = (tail + 1) % SLOTS;
        count++;
        pthread_cond_signal(&not_empty);
        pthread_mutex_unlock(&m);
    }
}

static void *consumer(void *p) {
    (void)p;
    long mine = 0;
    for (;;) {
        pthread_mutex_lock(&m);
        while (count == 0 && consumed < items) pthread_cond_wait(&not_empty, &m);
        if (consumed == items) {
            pthread_mutex_unlock(&m);
            break;
        }
        mine += ring[head];
        head = (head + 1) % SLOTS;
        count--;
        if (++consumed == items) pthread_cond_broadcast(&not_empty);
        pthread_cond_signal(&not_full);
        pthread_mutex_unlock(&m);
    }
    pthread_mutex_lock(&m);
    total += mine;
    pthread_mutex_unlock(&m);
    return 0;
}

int main(int argc, char **argv) {
    int np = argc > 1 ? (int)strtol(argv[1], 0, 10) : 2;
    int nc = argc > 2 ? (int)strtol(argv[2], 0, 10) : 2;
    items = argc > 3 ? strtol(argv[3], 0, 10) : 2000;
    if (np < 1 || nc < 1 || np + nc > MAX_THREADS) return 2;
    pthread_t t[MAX_THREADS];
    for (int i = 0; i < np; i++) spawn(&t[i], producer, 0);
    for (int i = 0; i < nc; i++) spawn(&t[np + i], consumer, 0);
    join_all(t, np + nc);
    long expect = items * (items + 1) / 2;
    printf("producers %d consumers %d items %ld total %ld %s\n", np, nc, items, total, total == expect ? "ok" : "WRONG");
    return total == expect ? 0 : 1;
}

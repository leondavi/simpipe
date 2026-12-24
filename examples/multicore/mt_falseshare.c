/* False sharing: per-thread counters in one cache line, or one line each.
 *
 * Usage: mt-falseshare [packed|padded] [threads] [increments per thread]
 * Every thread increments only its own counter, so the threads share no
 * data. With `packed` the counters are adjacent and share a 64-byte cache
 * line, which then moves between the cores on every increment; `padded`
 * gives each counter a line of its own. */
#include <string.h>
#include "mt_common.h"

#define LINE 64

struct padded { volatile long v; char pad[LINE - sizeof(long)]; };

static volatile long packed[MAX_THREADS] __attribute__((aligned(LINE)));
static struct padded padded[MAX_THREADS] __attribute__((aligned(LINE)));
static long per_thread;
static int use_padding;

static void *work(void *p) {
    long id = (long)(size_t)p;
    volatile long *c = use_padding ? &padded[id].v : &packed[id];
    for (long i = 0; i < per_thread; i++) *c += 1;
    return 0;
}

int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "packed";
    if (strcmp(mode, "packed") && strcmp(mode, "padded")) {
        fprintf(stderr, "usage: mt-falseshare [packed|padded] [threads] [increments]\n");
        return 2;
    }
    use_padding = !strcmp(mode, "padded");
    int nt = thread_count(argc, argv, 2);
    per_thread = argc > 3 ? strtol(argv[3], 0, 10) : 20000;
    pthread_t t[MAX_THREADS];
    for (long i = 0; i < nt; i++) spawn(&t[i], work, (void *)(size_t)i);
    join_all(t, nt);
    long sum = 0;
    for (int i = 0; i < nt; i++) sum += use_padding ? padded[i].v : packed[i];
    long expect = per_thread * nt;
    printf("%s threads %d total %ld %s\n", mode, nt, sum, sum == expect ? "ok" : "WRONG");
    return sum == expect ? 0 : 1;
}

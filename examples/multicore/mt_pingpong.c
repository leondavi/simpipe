/* Ping-pong: two threads hand a token back and forth through memory.
 *
 * Usage: mt-pingpong [round trips]
 * Thread A waits for the token to be even, then increments it; thread B
 * waits for it to be odd, then increments it. Every hand-off moves the
 * cache line holding the token from one core to the other, so the time per
 * round trip is about two cache-to-cache transfers. */
#include <stdatomic.h>
#include "mt_common.h"

static _Atomic long token __attribute__((aligned(64)));
static long rounds;

static void *player(void *p) {
    long parity = (long)(size_t)p;
    for (long r = 0; r < rounds; r++) {
        long want = 2 * r + parity;
        while (atomic_load_explicit(&token, memory_order_acquire) != want) {
        }
        atomic_store_explicit(&token, want + 1, memory_order_release);
    }
    return 0;
}

int main(int argc, char **argv) {
    rounds = argc > 1 ? strtol(argv[1], 0, 10) : 1000;
    pthread_t a, b;
    spawn(&a, player, (void *)0);
    spawn(&b, player, (void *)1);
    pthread_join(a, 0);
    pthread_join(b, 0);
    long t = atomic_load(&token);
    printf("round trips %ld token %ld %s\n", rounds, t, t == 2 * rounds ? "ok" : "WRONG");
    return t == 2 * rounds ? 0 : 1;
}

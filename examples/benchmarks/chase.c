/* mem-chase: load-to-use memory latency with a pointer chase.
 *
 * The footprint is split into 64-byte nodes, one per cache line. The nodes
 * are linked into a single cycle in a random order (a shuffled index list
 * from a deterministic generator), so consecutive loads go to unrelated
 * lines and every load depends on the one before it: no memory-level
 * parallelism, and stride prefetchers find no pattern. The timed region
 * follows the cycle for `laps` full laps; the time per step is the average
 * latency of a load at that footprint.
 *
 *   mem-chase [small|medium|KIB] [LAPS]
 *     small   256 KiB (4096 nodes), 4 laps   (the default)
 *     medium  8 MiB (131072 nodes), 2 laps
 *     KIB     any footprint in KiB (at least 1), 4 laps unless LAPS is given
 *
 * Self-check: one untimed lap first visits every node exactly once and
 * returns to the start (cycle length and index sum against closed forms);
 * after the timed laps the chase must be back at the start node.
 */
#include "bench.h"

struct node {
    struct node *next;
    uint64_t index;
    uint64_t pad[6];
};

_Static_assert(sizeof(struct node) == 64, "a node fills one 64-byte line");

static __attribute__((noinline)) struct node *chase(struct node *p, uint64_t steps) {
    while (steps--)
        p = p->next;
    return p;
}

static void usage(void) {
    fprintf(stderr, "usage: mem-chase [small|medium|KIB] [LAPS]\n");
    exit(2);
}

int main(int argc, char **argv) {
    const char *prog = "mem-chase";
    const char *label = "small";
    uint64_t kib = 256, laps = 4;
    if (argc >= 2) {
        if (strcmp(argv[1], "small") == 0) {
        } else if (strcmp(argv[1], "medium") == 0) {
            label = "medium";
            kib = 8192;
            laps = 2;
        } else {
            char *end;
            kib = strtoull(argv[1], &end, 10);
            if (*end || kib == 0 || kib > (1ULL << 24))
                usage();
            label = "custom";
        }
    }
    if (argc >= 3) {
        char *end;
        laps = strtoull(argv[2], &end, 10);
        if (*end || laps == 0 || laps > 1000000)
            usage();
    }
    if (argc > 3)
        usage();

    uint64_t n = kib * 1024 / sizeof(struct node);
    char *raw = bench_alloc(n * sizeof(struct node) + 64, prog);
    struct node *nodes = (struct node *)(((uintptr_t)raw + 63) & ~(uintptr_t)63);
    uint32_t *order = bench_alloc(n * sizeof(uint32_t), prog);

    /* A random visiting order: shuffle 0..n-1 (Fisher-Yates), then link each
     * node to the next one in that order and the last back to the first. */
    rng_seed(0x5eed0001ULL + n);
    for (uint64_t i = 0; i < n; i++)
        order[i] = (uint32_t)i;
    for (uint64_t i = n - 1; i > 0; i--) {
        uint32_t j = rng_below((uint32_t)(i + 1));
        uint32_t t = order[i];
        order[i] = order[j];
        order[j] = t;
    }
    for (uint64_t i = 0; i < n; i++) {
        struct node *v = &nodes[order[i]];
        v->next = &nodes[order[(i + 1) % n]];
        v->index = order[i];
        for (int k = 0; k < 6; k++)
            v->pad[k] = 0;
    }
    struct node *start = &nodes[order[0]];

    /* Untimed lap: also warms the caches and the TLB like any later lap. */
    uint64_t len = 0, sum = 0;
    uint64_t h = CK_INIT;
    struct node *p = start;
    do {
        if (len < 64)
            h = ck_add(h, (int64_t)p->index);
        sum += p->index;
        p = p->next;
        len++;
    } while (p != start && len <= n);
    if (len != n)
        bench_fail(prog, "the list is not a single cycle through every node");
    if (sum != n * (n - 1) / 2)
        bench_fail(prog, "the cycle does not visit every node exactly once");

    simpipe_roi(1);
    p = chase(start, laps * n);
    simpipe_roi(0);

    if (p != start)
        bench_fail(prog, "the chase did not return to the start after whole laps");
    h = ck_add(h, (int64_t)n);
    h = ck_add(h, (int64_t)laps);
    printf("%s %s footprint=%lluKiB nodes=%llu laps=%llu checksum=%016llx\n", prog, label, (unsigned long long)kib,
           (unsigned long long)n, (unsigned long long)laps, (unsigned long long)h);
    return 0;
}

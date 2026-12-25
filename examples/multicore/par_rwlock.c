/* A reader/writer workload on a pthread rwlock.
 *
 * Usage: par-rwlock [threads] [operations] [read percent]
 * A table of 64 accounts holds 1000 units each. Operation g (0 <= g <
 * operations) is a read or a write, chosen by a hash of g, so the set of
 * operations does not depend on the thread count; each thread performs a
 * contiguous share of them:
 *   read   under the read lock, sum all accounts and check that the total
 *          is still 64000 (readers run concurrently);
 *   write  under the write lock, move 1 to 7 units from one account to
 *          another (writers run alone).
 * Transfers commute, so the final table is the same for every interleaving
 * and every thread count. */
#include "par_common.h"

#define ACCOUNTS 64
#define START 1000

static int64_t table[ACCOUNTS];
static pthread_rwlock_t lock = PTHREAD_RWLOCK_INITIALIZER;
static long ops;
static int nt;
static uint64_t read_pct;
static struct padded reads_done[MAX_THREADS], bad_reads[MAX_THREADS];

static void *client(void *p) {
    int id = (int)(size_t)p;
    long lo, hi;
    block_range(ops, id, nt, &lo, &hi);
    uint64_t reads = 0, bad = 0;
    for (long g = lo; g < hi; g++) {
        uint64_t r = mix64((uint64_t)g);
        if (r % 100 < read_pct) {
            pthread_rwlock_rdlock(&lock);
            int64_t sum = 0;
            for (int k = 0; k < ACCOUNTS; k++) sum += table[k];
            pthread_rwlock_unlock(&lock);
            bad += sum != (int64_t)ACCOUNTS * START;
            reads++;
        } else {
            unsigned from = (unsigned)(r >> 8) % ACCOUNTS;
            unsigned to = (from + 1 + (unsigned)(r >> 16) % (ACCOUNTS - 1)) % ACCOUNTS;
            int64_t amount = 1 + (int64_t)((r >> 24) % 7);
            pthread_rwlock_wrlock(&lock);
            table[from] -= amount;
            table[to] += amount;
            pthread_rwlock_unlock(&lock);
        }
    }
    reads_done[id].v = reads;
    bad_reads[id].v = bad;
    return 0;
}

int main(int argc, char **argv) {
    nt = thread_count(argc, argv, 1);
    ops = arg_long(argc, argv, 2, 4000, 0);
    long pct = arg_long(argc, argv, 3, 90, 0);
    read_pct = (uint64_t)(pct > 100 ? 100 : pct);
    for (int k = 0; k < ACCOUNTS; k++) table[k] = START;
    par_roi(1);
    run_threads(nt, client);
    par_roi(0);
    /* Replay the writes serially. */
    int64_t check[ACCOUNTS];
    uint64_t want_reads = 0;
    for (int k = 0; k < ACCOUNTS; k++) check[k] = START;
    for (long g = 0; g < ops; g++) {
        uint64_t r = mix64((uint64_t)g);
        if (r % 100 < read_pct) {
            want_reads++;
            continue;
        }
        unsigned from = (unsigned)(r >> 8) % ACCOUNTS;
        unsigned to = (from + 1 + (unsigned)(r >> 16) % (ACCOUNTS - 1)) % ACCOUNTS;
        int64_t amount = 1 + (int64_t)((r >> 24) % 7);
        check[from] -= amount;
        check[to] += amount;
    }
    uint64_t reads = 0, bad = 0, h = FNV_INIT;
    for (int i = 0; i < nt; i++) {
        reads += reads_done[i].v;
        bad += bad_reads[i].v;
    }
    int ok = bad == 0 && reads == want_reads;
    for (int k = 0; k < ACCOUNTS; k++) {
        ok &= table[k] == check[k];
        h = fnv_add(h, (uint64_t)table[k]);
    }
    h = fnv_add(h, reads);
    char what[112];
    snprintf(what, sizeof what, "rwlock threads %d operations %ld reads %llu writes %llu", nt, ops,
             (unsigned long long)reads, (unsigned long long)(ops - reads));
    return finish(what, h, ok);
}

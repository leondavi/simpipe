/* MachSuite sort/radix: least-significant-digit radix sort, two bits per
 * pass, with block histograms and a three-step prefix scan.
 * https://github.com/breagen/MachSuite (BSD-3-Clause, see LICENSE)
 *
 * Implementation based on algorithm described in:
 * A. Danalis, G. Marin, C. McCurdy, J. S. Meredith, P. C. Roth, K. Spafford, V. Tipparaju, and J. S. Vetter.
 * The scalable heterogeneous computing (shoc) benchmark suite.
 * In Proceedings of the 3rd Workshop on General-Purpose Computation on Graphics Processing Units, 2010
 *
 * Changes for simpipe (see README.md): the kernel is upstream's, with SIZE
 * and the sizes derived from it turned from constants into variables
 * (`small`, the default, sorts upstream's 2048 keys; `medium` sorts 32768).
 * The bucket array has one spare element: hist() increments
 * bucket[digit * NUMOFBLOCKS + blockID + 1], which is one past the end for
 * digit 3 in the last block (upstream writes past the array there; the
 * value is never read). The harness that read input.data is replaced: the
 * keys are generated in memory (non-negative 31-bit values, as upstream's
 * generator makes them), the sort is the region of interest, and the
 * program checks its own result and prints one line that ends in a
 * checksum.
 *
 * Self-check: the output must be in non-decreasing order and hold the same
 * keys as the input (the count, the sum and a hash of every key that does
 * not depend on their order). Integer arithmetic only.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bench.h"

#define TYPE int32_t
#define TYPE_MAX INT32_MAX

/* simpipe: the sizes are variables. */
static int size_keys;
#define SIZE size_keys
#define NUMOFBLOCKS (SIZE/4)

#define ELEMENTSPERBLOCK 4
#define RADIXSIZE 4
#define BUCKETSIZE NUMOFBLOCKS*RADIXSIZE
#define MASK 0x3

#define SCAN_BLOCK 16
#define SCAN_RADIX BUCKETSIZE/SCAN_BLOCK

void local_scan(int bucket[BUCKETSIZE])
{
    int radixID, i, bucket_indx;
    local_1 : for (radixID=0; radixID<SCAN_RADIX; radixID++) {
        local_2 : for (i=1; i<SCAN_BLOCK; i++){
            bucket_indx = radixID*SCAN_BLOCK + i;
            bucket[bucket_indx] += bucket[bucket_indx-1];
        }
    }
}

void sum_scan(int sum[SCAN_RADIX], int bucket[BUCKETSIZE])
{
    int radixID, bucket_indx;
    sum[0] = 0;
    sum_1 : for (radixID=1; radixID<SCAN_RADIX; radixID++) {
        bucket_indx = radixID*SCAN_BLOCK - 1;
        sum[radixID] = sum[radixID-1] + bucket[bucket_indx];
    }
}

void last_step_scan(int bucket[BUCKETSIZE], int sum[SCAN_RADIX])
{
    int radixID, i, bucket_indx;
    last_1:for (radixID=0; radixID<SCAN_RADIX; radixID++) {
        last_2:for (i=0; i<SCAN_BLOCK; i++) {
            bucket_indx = radixID * SCAN_BLOCK + i;
            bucket[bucket_indx] = bucket[bucket_indx] + sum[radixID];
         }
    }
}

void init(int bucket[BUCKETSIZE])
{
    int i;
    init_1 : for (i=0; i<BUCKETSIZE; i++) {
        bucket[i] = 0;
    }
}

void hist(int bucket[BUCKETSIZE], int a[SIZE], int exp)
{
    int blockID, i, bucket_indx, a_indx;
    blockID = 0;
    hist_1 : for (blockID=0; blockID<NUMOFBLOCKS; blockID++) {
        hist_2 : for(i=0; i<4; i++) {
            a_indx = blockID * ELEMENTSPERBLOCK + i;
            bucket_indx = ((a[a_indx] >> exp) & 0x3)*NUMOFBLOCKS + blockID + 1;
            bucket[bucket_indx]++;
        }
    }
}

void update(int b[SIZE], int bucket[BUCKETSIZE], int a[SIZE], int exp)
{
    int i, blockID, bucket_indx, a_indx;
    blockID = 0;

    update_1 : for (blockID = 0; blockID < NUMOFBLOCKS; blockID++) {
        update_2 : for(i=0; i<4; i++) {
            bucket_indx = ((a[blockID * ELEMENTSPERBLOCK + i] >> exp) & 0x3)*NUMOFBLOCKS + blockID;
            a_indx = blockID * ELEMENTSPERBLOCK + i;
            b[bucket[bucket_indx]] = a[a_indx];
            bucket[bucket_indx]++;
        }
    }
}

void ss_sort(int a[SIZE], int b[SIZE], int bucket[BUCKETSIZE], int sum[SCAN_RADIX]){
    int exp=0;
    int valid_buffer=0;
    #define BUFFER_A 0
    #define BUFFER_B 1

    sort_1 : for (exp=0; exp<32; exp+=2) {
        init(bucket);
        if (valid_buffer == BUFFER_A) {
            hist(bucket, a, exp);
        } else {
            hist(bucket, b, exp);
        }

        local_scan(bucket);
        sum_scan(sum, bucket);
        last_step_scan(bucket, sum);

        if (valid_buffer==BUFFER_A) {
            update(b, bucket, a, exp);
            valid_buffer = BUFFER_B;
        } else {
            update(a, bucket, b, exp);
            valid_buffer = BUFFER_A;
        }
    }
    // If trip count is even, buffer A will be valid at the end.
}

/* simpipe: input generation and the self-check. */

/* An order-independent summary of a set of keys. */
static void summarize(const int *k, int n, int64_t *sum, uint64_t *mixed) {
    *sum = 0;
    *mixed = 0;
    for (int i = 0; i < n; i++) {
        *sum += k[i];
        *mixed += mix64((uint64_t)(uint32_t)k[i]);
    }
}

int main(int argc, char **argv) {
    static const char *const prog = "mach-radix";
    static const int keys_for[] = {2048, 32768};
    int size = bench_size(argc, argv, prog);
    size_keys = keys_for[size];

    int *a = bench_alloc(sizeof(int) * (size_t)SIZE, prog);
    int *b = bench_alloc(sizeof(int) * (size_t)SIZE, prog);
    int *bucket = bench_alloc(sizeof(int) * (size_t)(BUCKETSIZE + 1), prog);
    int *sum = bench_alloc(sizeof(int) * (size_t)(SCAN_RADIX), prog);
    rng_seed(0x7261646978);
    for (int i = 0; i < SIZE; i++)
        a[i] = (int)(rng_next() >> 33);
    int64_t sum_in, sum_out;
    uint64_t mix_in, mix_out;
    summarize(a, SIZE, &sum_in, &mix_in);

    simpipe_roi(1);
    ss_sort(a, b, bucket, sum);
    simpipe_roi(0);

    for (int i = 1; i < SIZE; i++)
        if (a[i - 1] > a[i])
            bench_fail(prog, "the keys are not in order");
    summarize(a, SIZE, &sum_out, &mix_out);
    if (sum_in != sum_out || mix_in != mix_out)
        bench_fail(prog, "the sorted keys are not the input keys");

    uint64_t h = CK_INIT;
    for (int i = 0; i < SIZE; i++)
        h = ck_add(h, a[i]);
    printf("%s %s keys=%d min=%d max=%d checksum=%016llx\n", prog, size_names[size], SIZE, a[0], a[SIZE - 1],
           (unsigned long long)h);
    return 0;
}

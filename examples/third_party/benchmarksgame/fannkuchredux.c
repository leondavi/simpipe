/* The Computer Language Benchmarks Game
 * https://salsa.debian.org/benchmarksgame-team/benchmarksgame/
 *
 * converted to C by Joseph Piché
 * from Java version by Oleg Mazurov and Isaac Gouy
 *
 * Changes for simpipe (see README.md): n comes from an input size
 * (`small`, the default, is n = 7, the published reference output;
 * `medium` is n = 8), the function stores its checksum and permutation
 * count instead of printing them, the search is the region of interest,
 * and the program checks its own result and prints one line that ends in
 * a checksum. The algorithm is unchanged.
 *
 * Self-check: every one of the n! permutations is visited, the maximum
 * number of flips equals the known maxima of the topswops problem (OEIS
 * A000375), and the published checksums (228 for n = 7, 1616 for n = 8)
 * are reproduced. Integer arithmetic only.
 */

#include <stdio.h>
#include <stdlib.h>

#include "bench.h"

static int result_checksum;
static long result_perms;

inline static int max(int a, int b)
{
    return a > b ? a : b;
}

int fannkuchredux(int n)
{
    int perm[n];
    int perm1[n];
    int count[n];
    int maxFlipsCount = 0;
    int permCount = 0;
    int checksum = 0;

    int i;

    for (i=0; i<n; i+=1)
        perm1[i] = i;
    int r = n;

    while (1) {
        while (r != 1) {
            count[r-1] = r;
            r -= 1;
        }

        for (i=0; i<n; i+=1)
            perm[i] = perm1[i];
        int flipsCount = 0;
        int k;

        while ( !((k = perm[0]) == 0) ) {
            int k2 = (k+1) >> 1;
            for (i=0; i<k2; i++) {
                int temp = perm[i]; perm[i] = perm[k-i]; perm[k-i] = temp;
            }
            flipsCount += 1;
        }

        maxFlipsCount = max(maxFlipsCount, flipsCount);
        checksum += permCount % 2 == 0 ? flipsCount : -flipsCount;

        /* Use incremental change to generate another permutation */
        while (1) {
            if (r == n) {
                result_checksum = checksum;
                result_perms = permCount + 1L;
                return maxFlipsCount;
            }

            int perm0 = perm1[0];
            i = 0;
            while (i < r) {
                int j = i + 1;
                perm1[i] = perm1[j];
                i = j;
            }
            perm1[r] = perm0;
            count[r] = count[r] - 1;
            if (count[r] > 0) break;
            r++;
        }
        permCount++;
    }
}

int main(int argc, char *argv[])
{
    static const char *const prog = "bg-fannkuch";
    static const int n_for[] = {7, 8};
    /* OEIS A000375, the maximum flips, indexed by n = 0 .. 12. */
    static const int max_flips[] = {0, 0, 1, 2, 4, 7, 10, 16, 22, 30, 38, 51, 65};
    int size = bench_size(argc, argv, prog);
    int n = n_for[size];

    simpipe_roi(1);
    int flips = fannkuchredux(n);
    simpipe_roi(0);

    long factorial = 1;
    for (int i = 2; i <= n; i++)
        factorial *= i;
    if (result_perms != factorial)
        bench_fail(prog, "not every permutation was visited");
    if (flips != max_flips[n])
        bench_fail(prog, "the maximum flip count is wrong");
    if ((n == 7 && result_checksum != 228) || (n == 8 && result_checksum != 1616))
        bench_fail(prog, "the checksum differs from the published value");

    uint64_t h = CK_INIT;
    h = ck_add(h, n);
    h = ck_add(h, result_checksum);
    h = ck_add(h, flips);
    h = ck_add(h, result_perms);
    printf("%s %s n=%d perms=%ld flips=%d sum=%d checksum=%016llx\n", prog, size_names[size], n, result_perms,
           flips, result_checksum, (unsigned long long)h);
    return 0;
}

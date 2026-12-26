/* MachSuite kmp/kmp: Knuth-Morris-Pratt string matching.
 * https://github.com/breagen/MachSuite (BSD-3-Clause, see LICENSE)
 *
 * Implementation based on http://www-igm.univ-mlv.fr/~lecroq/string/node8.html
 *
 * Changes for simpipe (see README.md):
 * - the pattern and text sizes are variables: an 8-character pattern with
 *   many self-overlaps searched in a text of 64 Ki characters (`small`,
 *   the default) or 1.5 Mi characters (`medium`), generated in memory from a
 *   three-letter alphabet so that partial matches, and with them the
 *   failure links, are frequent; the harness that read input.data is
 *   replaced;
 * - the fallback steps use the textbook failure links kmpNext[k-1] and
 *   kmpNext[q-1] (upstream reads kmpNext[q], which is only right for
 *   patterns without borders, such as its own "bull");
 * - the search is the region of interest, and the program checks its own
 *   result and prints one line that ends in a checksum.
 *
 * Self-check: the failure table must equal the longest borders computed by
 * brute force, and the match count must equal a direct search at every
 * position of the text. Integer arithmetic only.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bench.h"

/* simpipe: the sizes are variables. */
static int32_t pattern_size, string_size;
#define PATTERN_SIZE pattern_size
#define STRING_SIZE string_size

void CPF(char pattern[PATTERN_SIZE], int32_t kmpNext[PATTERN_SIZE]) {
    int32_t k, q;
    k = 0;
    kmpNext[0] = 0;

    c1 : for(q = 1; q < PATTERN_SIZE; q++){
        c2 : while(k > 0 && pattern[k] != pattern[q]){
            k = kmpNext[k - 1];
        }
        if(pattern[k] == pattern[q]){
            k++;
        }
        kmpNext[q] = k;
    }
}


int kmp(char pattern[PATTERN_SIZE], char input[STRING_SIZE], int32_t kmpNext[PATTERN_SIZE], int32_t n_matches[1]) {
    int32_t i, q;
    n_matches[0] = 0;

    CPF(pattern, kmpNext);

    q = 0;
    k1 : for(i = 0; i < STRING_SIZE; i++){
        k2 : while (q > 0 && pattern[q] != input[i]){
            q = kmpNext[q - 1];
        }
        if (pattern[q] == input[i]){
            q++;
        }
        if (q >= PATTERN_SIZE){
            n_matches[0]++;
            q = kmpNext[q - 1];
        }
    }
    return 0;
}

/* simpipe: input generation and the self-check. */

int main(int argc, char **argv) {
    static const char *const prog = "mach-kmp";
    static const int32_t len_for[] = {64 * 1024, 1536 * 1024};
    static char pattern[] = "abaababa";
    int size = bench_size(argc, argv, prog);
    pattern_size = (int32_t)strlen(pattern);
    string_size = len_for[size];

    char *input = bench_alloc((size_t)string_size, prog);
    int32_t kmpNext[16], n_matches[1];
    rng_seed(0x6b6d70);
    /* a: 1/2, b: 3/8, c: 1/8 */
    for (int32_t i = 0; i < string_size; i++) {
        uint32_t r = rng_below(8);
        input[i] = r < 4 ? 'a' : r < 7 ? 'b' : 'c';
    }

    simpipe_roi(1);
    kmp(pattern, input, kmpNext, n_matches);
    simpipe_roi(0);

    for (int32_t q = 0; q < pattern_size; q++) {
        int32_t border = 0;
        for (int32_t b = q; b > 0 && border == 0; b--)
            if (memcmp(pattern, pattern + q + 1 - b, (size_t)b) == 0)
                border = b;
        if (kmpNext[q] != border)
            bench_fail(prog, "the failure table is wrong");
    }
    int32_t direct = 0;
    uint64_t h = CK_INIT;
    for (int32_t i = 0; i + pattern_size <= string_size; i++) {
        int32_t k = 0;
        while (k < pattern_size && input[i + k] == pattern[k])
            k++;
        if (k == pattern_size) {
            direct++;
            h = ck_add(h, i);
        }
    }
    if (direct != n_matches[0])
        bench_fail(prog, "the match count differs from a direct search");

    h = ck_add(h, n_matches[0]);
    printf("%s %s text=%d pattern=%s matches=%d checksum=%016llx\n", prog, size_names[size], string_size, pattern,
           n_matches[0], (unsigned long long)h);
    return 0;
}

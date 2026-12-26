/* MachSuite nw/nw: Needleman-Wunsch global sequence alignment.
 * https://github.com/breagen/MachSuite (BSD-3-Clause, see LICENSE)
 *
 * Changes for simpipe (see README.md): the kernel needwun() is upstream's,
 * with the sequence lengths ALEN and BLEN turned from constants into
 * variables (`small`, the default, aligns 256 x 256 bases; `medium`
 * 1024 x 1024). The harness that read input.data and compared with
 * check.data is replaced: the sequences are generated in memory (a random
 * sequence A, and B derived from it by substitutions, insertions and
 * deletions, so there is a meaningful alignment), the kernel is the region
 * of interest, and the program checks its own result and prints one line
 * that ends in a checksum.
 *
 * Self-check: the score in the last cell must equal the score computed
 * again with a two-row dynamic program in the other loop order; the
 * aligned sequences, with the gaps removed, must give back A and B; and
 * scoring the alignment column by column must give the same score.
 * Integer arithmetic only.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bench.h"

/* simpipe: the lengths are variables. */
static int alen, blen;
#define ALEN alen
#define BLEN blen

#define MATCH_SCORE 1
#define MISMATCH_SCORE -1
#define GAP_SCORE -1

#define ALIGN '\\'
#define SKIPA '^'
#define SKIPB '<'

#define MAX(A,B) ( ((A)>(B))?(A):(B) )

void needwun(char SEQA[ALEN], char SEQB[BLEN],
             char alignedA[ALEN+BLEN], char alignedB[ALEN+BLEN],
             int M[(ALEN+1)*(BLEN+1)], char ptr[(ALEN+1)*(BLEN+1)]){

    int score, up_left, up, left, max;
    int row, row_up, r;
    int a_idx, b_idx;
    int a_str_idx, b_str_idx;

    init_row: for(a_idx=0; a_idx<(ALEN+1); a_idx++){
        M[a_idx] = a_idx * GAP_SCORE;
    }
    init_col: for(b_idx=0; b_idx<(BLEN+1); b_idx++){
        M[b_idx*(ALEN+1)] = b_idx * GAP_SCORE;
    }

    // Matrix filling loop
    fill_out: for(b_idx=1; b_idx<(BLEN+1); b_idx++){
        fill_in: for(a_idx=1; a_idx<(ALEN+1); a_idx++){
            if(SEQA[a_idx-1] == SEQB[b_idx-1]){
                score = MATCH_SCORE;
            } else {
                score = MISMATCH_SCORE;
            }

            row_up = (b_idx-1)*(ALEN+1);
            row = (b_idx)*(ALEN+1);

            up_left = M[row_up + (a_idx-1)] + score;
            up      = M[row_up + (a_idx  )] + GAP_SCORE;
            left    = M[row    + (a_idx-1)] + GAP_SCORE;

            max = MAX(up_left, MAX(up, left));

            M[row + a_idx] = max;
            if(max == left){
                ptr[row + a_idx] = SKIPB;
            } else if(max == up){
                ptr[row + a_idx] = SKIPA;
            } else{
                ptr[row + a_idx] = ALIGN;
            }
        }
    }

    // TraceBack (n.b. aligned sequences are backwards to avoid string appending)
    a_idx = ALEN;
    b_idx = BLEN;
    a_str_idx = 0;
    b_str_idx = 0;

    trace: while(a_idx>0 || b_idx>0) {
        r = b_idx*(ALEN+1);
        if (ptr[r + a_idx] == ALIGN){
            alignedA[a_str_idx++] = SEQA[a_idx-1];
            alignedB[b_str_idx++] = SEQB[b_idx-1];
            a_idx--;
            b_idx--;
        }
        else if (ptr[r + a_idx] == SKIPB){
            alignedA[a_str_idx++] = SEQA[a_idx-1];
            alignedB[b_str_idx++] = '-';
            a_idx--;
        }
        else{ // SKIPA
            alignedA[a_str_idx++] = '-';
            alignedB[b_str_idx++] = SEQB[b_idx-1];
            b_idx--;
        }
    }

    // Pad the result
    pad_a: for( ; a_str_idx<ALEN+BLEN; a_str_idx++ ) {
      alignedA[a_str_idx] = '_';
    }
    pad_b: for( ; b_str_idx<ALEN+BLEN; b_str_idx++ ) {
      alignedB[b_str_idx] = '_';
    }
}

/* simpipe: input generation and the self-check. */

static const char bases[4] = {'a', 'c', 'g', 't'};

/* The score again, with two rows, A in the outer loop. */
static int score_two_rows(const char *a, const char *b, int *prev, int *cur) {
    for (int j = 0; j <= blen; j++)
        prev[j] = j * GAP_SCORE;
    for (int i = 1; i <= alen; i++) {
        cur[0] = i * GAP_SCORE;
        for (int j = 1; j <= blen; j++) {
            int diag = prev[j - 1] + (a[i - 1] == b[j - 1] ? MATCH_SCORE : MISMATCH_SCORE);
            int best = MAX(diag, MAX(prev[j] + GAP_SCORE, cur[j - 1] + GAP_SCORE));
            cur[j] = best;
        }
        int *t = prev;
        prev = cur;
        cur = t;
    }
    return prev[blen];
}

int main(int argc, char **argv) {
    static const char *const prog = "mach-nw";
    static const int len_for[] = {256, 1024};
    int size = bench_size(argc, argv, prog);
    alen = blen = len_for[size];

    char *seqA = bench_alloc((size_t)alen, prog);
    char *seqB = bench_alloc((size_t)blen, prog);
    char *alignedA = bench_alloc((size_t)(alen + blen), prog);
    char *alignedB = bench_alloc((size_t)(alen + blen), prog);
    int *M = bench_alloc(sizeof(int) * (size_t)(alen + 1) * (size_t)(blen + 1), prog);
    char *ptr = bench_alloc((size_t)(alen + 1) * (size_t)(blen + 1), prog);

    rng_seed(0x6e77);
    for (int i = 0; i < alen; i++)
        seqA[i] = bases[rng_below(4)];
    /* B: copy A with about 10% substitutions, 5% insertions and 5%
     * deletions, then pad with random bases to the full length. */
    int ia = 0, ib = 0;
    while (ib < blen) {
        uint32_t r = rng_below(20);
        if (ia >= alen || r == 0) {
            seqB[ib++] = bases[rng_below(4)]; /* insertion */
        } else if (r == 1) {
            ia++; /* deletion */
        } else if (r <= 3) {
            seqB[ib++] = bases[rng_below(4)]; /* substitution (or the same base) */
            ia++;
        } else {
            seqB[ib++] = seqA[ia++];
        }
    }

    simpipe_roi(1);
    needwun(seqA, seqB, alignedA, alignedB, M, ptr);
    simpipe_roi(0);

    int score = M[(alen + 1) * (blen + 1) - 1];
    int *rows = bench_alloc(sizeof(int) * 2 * (size_t)(blen + 1), prog);
    if (score_two_rows(seqA, seqB, rows, rows + blen + 1) != score)
        bench_fail(prog, "the score differs from the two-row recomputation");

    /* The alignment, read backwards, must spell A and B and score `score`. */
    int len = 0, ra = alen, rb = blen, col_score = 0, matches = 0, gaps = 0;
    while (len < alen + blen && alignedA[len] != '_') {
        char ca = alignedA[len], cb = alignedB[len];
        if (ca == '-' && cb == '-')
            bench_fail(prog, "an alignment column has two gaps");
        if (ca != '-' && (ra == 0 || seqA[--ra] != ca))
            bench_fail(prog, "the aligned A does not spell A");
        if (cb != '-' && (rb == 0 || seqB[--rb] != cb))
            bench_fail(prog, "the aligned B does not spell B");
        if (ca == '-' || cb == '-') {
            col_score += GAP_SCORE;
            gaps++;
        } else if (ca == cb) {
            col_score += MATCH_SCORE;
            matches++;
        } else {
            col_score += MISMATCH_SCORE;
        }
        len++;
    }
    if (ra != 0 || rb != 0 || (len < alen + blen && alignedB[len] != '_'))
        bench_fail(prog, "the alignment does not cover both sequences");
    if (col_score != score)
        bench_fail(prog, "the alignment does not have the reported score");

    uint64_t h = ck_add(ck_add(CK_INIT, score), len);
    for (int i = 0; i < len; i++)
        h = ck_add(h, (int64_t)((unsigned char)alignedA[i] << 8 | (unsigned char)alignedB[i]));
    printf("%s %s length=%d score=%d aligned=%d matches=%d gaps=%d checksum=%016llx\n", prog, size_names[size], alen,
           score, len, matches, gaps, (unsigned long long)h);
    return 0;
}

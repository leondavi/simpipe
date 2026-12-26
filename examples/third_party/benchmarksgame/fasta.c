/* The Computer Language Benchmarks Game
 * https://salsa.debian.org/benchmarksgame-team/benchmarksgame/
 *
 * by Paul Hsieh
 *
 * Changes for simpipe (see README.md): n comes from an input size
 * (`small`, the default, is n = 1000, the published reference output;
 * `medium` is n = 25000), and the FASTA text goes to a buffer in memory
 * instead of standard output: printf and puts below are macros for the
 * buffer writers, so the generator code reads as upstream. The generation
 * is the region of interest; afterwards the program checks the buffer and
 * prints one line that ends in a checksum (with `print` as the second
 * argument it also writes the FASTA text first).
 *
 * Self-check: the length of the text follows from n; the first sequence
 * must repeat the ALU string cyclically; the two random sequences are
 * regenerated with an integer replay of the generator and a linear search
 * of the cumulative tables (upstream uses a binary search) and must match
 * character by character; for n = 1000 the whole text must hash to the
 * hash of the published reference output. The program uses only +, *, /
 * on doubles and is built with -ffp-contract=off, so the checksum is the
 * same on every ISA.
 */

#include <stdarg.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>

#include "bench.h"

/* simpipe: the output buffer and its writers. */
static char *out_buf;
static size_t out_len, out_cap;

static int buf_printf(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(out_buf + out_len, out_cap - out_len, fmt, ap);
    va_end(ap);
    if (n < 0 || (size_t)n >= out_cap - out_len) {
        fprintf(stderr, "bg-fasta: output buffer too small\n");
        exit(2);
    }
    out_len += (size_t)n;
    return n;
}

static int buf_puts(const char *s)
{
    return buf_printf("%s\n", s);
}

#define printf buf_printf
#define puts buf_puts

#define IM 139968
#define IA   3877
#define IC  29573

double gen_random (double max) {
    static long last = 42;
    return max * (last = (last * IA + IC) % IM) / IM;
}

struct aminoacids {
    char c;
    double p;
};

/* Weighted selection from alphabet */

void makeCumulative (struct aminoacids * genelist, int count) {
    double cp = 0.0;
    int i;

    for (i=0; i < count; i++) {
        cp += genelist[i].p;
        genelist[i].p = cp;
    }
}

char selectRandom (const struct aminoacids * genelist, int count) {
    double r = gen_random (1);
    int i, lo, hi;

    if (r < genelist[0].p) return genelist[0].c;

    lo = 0;
    hi = count-1;

    while (hi > lo+1) {
        i = (hi + lo) / 2;
        if (r < genelist[i].p) hi = i; else lo = i;
    }
    return genelist[hi].c;
}

/* Generate and write FASTA format */

#define LINE_LENGTH (60)

void makeRandomFasta (const char * id, const char * desc, const struct
aminoacids * genelist, int count, int n) {
   int todo = n;
   int i, m;

   printf (">%s %s\n", id, desc);

   for (; todo > 0; todo -= LINE_LENGTH) {
       char pick[LINE_LENGTH+1];
       if (todo < LINE_LENGTH) m = todo; else m = LINE_LENGTH;
       for (i=0; i < m; i++) pick[i] = selectRandom (genelist, count);
       pick[m] = '\0';
       puts (pick);
   }
}

void makeRepeatFasta (const char * id, const char * desc, const char *
s, int n) {
   char * ss;
   int todo = n, k = 0, kn = strlen (s);
   int m;

   ss = (char *) malloc (kn + 1);
   memcpy (ss, s, kn+1);

   printf (">%s %s\n", id, desc);

   for (; todo > 0; todo -= LINE_LENGTH) {
       if (todo < LINE_LENGTH) m = todo; else m = LINE_LENGTH;

       while (m >= kn - k) {
           printf ("%s", s+k);
           m -= kn - k;
           k = 0;
       }

       ss[k + m] = '\0';
       puts (ss+k);
       ss[k + m] = s[m+k];
       k += m;
   }

   free (ss);
}

/* Main -- define alphabets, make 3 fragments */

struct aminoacids iub[] = {
    { 'a', 0.27 },
    { 'c', 0.12 },
    { 'g', 0.12 },
    { 't', 0.27 },

    { 'B', 0.02 },
    { 'D', 0.02 },
    { 'H', 0.02 },
    { 'K', 0.02 },
    { 'M', 0.02 },
    { 'N', 0.02 },
    { 'R', 0.02 },
    { 'S', 0.02 },
    { 'V', 0.02 },
    { 'W', 0.02 },
    { 'Y', 0.02 }
};

#define IUB_LEN (sizeof (iub) / sizeof (struct aminoacids))

struct aminoacids homosapiens[] = {
    { 'a', 0.3029549426680 },
    { 'c', 0.1979883004921 },
    { 'g', 0.1975473066391 },
    { 't', 0.3015094502008 },
};

#define HOMOSAPIENS_LEN (sizeof (homosapiens) / sizeof (struct aminoacids))

char * alu =
   "GGCCGGGCGCGGTGGCTCACGCCTGTAATCCCAGCACTTTGG" \
   "GAGGCCGAGGCGGGCGGATCACCTGAGGTCAGGAGTTCGAGA" \
   "CCAGCCTGGCCAACATGGTGAAACCCCGTCTCTACTAAAAAT" \
   "ACAAAAATTAGCCGGGCGTGGTGGCGCGCGCCTGTAATCCCA" \
   "GCTACTCGGGAGGCTGAGGCAGGAGAATCGCTTGAACCCGGG" \
   "AGGCGGAGGTTGCAGTGAGCCGAGATCGCGCCACTGCACTCC" \
   "AGCCTGGGCGACAGAGCGAGACTCCGTCTCAAAAA";

#undef printf
#undef puts

/* simpipe: the self-check. */

static const char *pos;
static long replay_state = 42;

/* Consume one header line, which must be `header`. */
static int expect_header(const char *header)
{
    size_t n = strlen(header);
    if (strncmp(pos, header, n) != 0 || pos[n] != '\n')
        return 0;
    pos += n + 1;
    return 1;
}

/* Consume one sequence of n characters in lines of LINE_LENGTH, where
 * char_at(i) gives character i. */
static int expect_sequence(int n, char (*char_at)(int, const struct aminoacids *, int),
                           const struct aminoacids *list, int count)
{
    for (int i = 0; i < n; i++) {
        if (*pos++ != char_at(i, list, count))
            return 0;
        if ((i + 1) % LINE_LENGTH == 0 || i + 1 == n)
            if (*pos++ != '\n')
                return 0;
    }
    return 1;
}

static char alu_at(int i, const struct aminoacids *list, int count)
{
    (void)list;
    (void)count;
    return alu[i % (int)strlen(alu)];
}

/* The generator replayed in integers, and a linear search; `list` holds
 * the cumulative probabilities. */
static char random_at(int i, const struct aminoacids *list, int count)
{
    (void)i;
    replay_state = (replay_state * IA + IC) % IM;
    double r = 1.0 * (double)replay_state / IM;
    for (int k = 0; k < count; k++)
        if (r < list[k].p)
            return list[k].c;
    return list[count - 1].c;
}

int main (int argc, char * argv[]) {
    static const char *const prog = "bg-fasta";
    static const int n_for[] = {1000, 25000};
    int size = bench_size(argc, argv, prog);
    int n = n_for[size];
    int print = argc > 2 && strcmp(argv[2], "print") == 0;

    /* 10 n characters, a newline per 60 and three short headers. */
    out_cap = (size_t)n * 11 + 256;
    out_buf = bench_alloc(out_cap, prog);
    out_len = 0;

    makeCumulative (iub, IUB_LEN);
    makeCumulative (homosapiens, HOMOSAPIENS_LEN);

    simpipe_roi(1);
    makeRepeatFasta ("ONE", "Homo sapiens alu", alu, n*2);
    makeRandomFasta ("TWO", "IUB ambiguity codes", iub, IUB_LEN, n*3);
    makeRandomFasta ("THREE", "Homo sapiens frequency", homosapiens,
HOMOSAPIENS_LEN, n*5);
    simpipe_roi(0);

    if (print)
        fwrite(out_buf, 1, out_len, stdout);

    size_t want_len = 0;
    const int lens[3] = {n * 2, n * 3, n * 5};
    const char *headers[3] = {">ONE Homo sapiens alu", ">TWO IUB ambiguity codes",
                              ">THREE Homo sapiens frequency"};
    for (int s = 0; s < 3; s++)
        want_len += strlen(headers[s]) + 1 + (size_t)lens[s] + (size_t)(lens[s] + LINE_LENGTH - 1) / LINE_LENGTH;
    if (out_len != want_len)
        bench_fail(prog, "the output has the wrong length");
    pos = out_buf;
    if (!expect_header(headers[0]) || !expect_sequence(lens[0], alu_at, NULL, 0))
        bench_fail(prog, "the repeated sequence is wrong");
    if (!expect_header(headers[1]) || !expect_sequence(lens[1], random_at, iub, IUB_LEN))
        bench_fail(prog, "the IUB sequence is wrong");
    if (!expect_header(headers[2]) || !expect_sequence(lens[2], random_at, homosapiens, HOMOSAPIENS_LEN))
        bench_fail(prog, "the Homo sapiens sequence is wrong");

    /* FNV-1a over the text, then the result checksum. */
    uint64_t fnv = CK_INIT;
    for (size_t i = 0; i < out_len; i++)
        fnv = (fnv ^ (unsigned char)out_buf[i]) * 0x100000001b3ULL;
    if (n == 1000 && fnv != 0x6b659544b02d5c8aULL)
        bench_fail(prog, "the text differs from the published reference output");
    uint64_t h = ck_add(ck_add(CK_INIT, (int64_t)out_len), (int64_t)fnv);
    printf("%s %s n=%d bytes=%zu checksum=%016llx\n", prog, size_names[size], n, out_len, (unsigned long long)h);
    return 0;
}

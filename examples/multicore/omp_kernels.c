/* OpenMP kernels: worksharing loops, reductions, barriers, mutual exclusion
 * and tasks, each checking its own result.
 *
 * Usage: omp-kernels [kernel] [threads] [size]
 *   kernel   parfor, reduction, barrier, critical, tasks or all (default)
 *   threads  team size (default: OMP_NUM_THREADS, or the CPUs the process
 *            may use: under simpipe, the hardware contexts)
 *   size     problem size of the kernel (each has its own default)
 *
 * parfor     y = a*x + y with static, dynamic and guided schedules
 * reduction  sum, product, minimum and maximum reductions
 * barrier    a phased 1-D stencil with single, master and barriers
 * critical   counters under a critical section, an atomic and a lock
 * tasks      recursive Fibonacci with task/taskwait and a task per list node
 *
 * Each kernel prints one line ending in "ok" (or "WRONG"); the program
 * exits 1 if any result is wrong. Build with -fopenmp: GCC's libgomp or
 * LLVM's libomp (see build_openmp.sh). */
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int nt;     /* team size */
static long size;  /* 0: the kernel's default */

/* ---- parfor ------------------------------------------------------------ */
/* worksharing loops: static, dynamic and guided schedules. */
static int k_parfor(void) {
    long n = size ? size : 1L << 15;
    double *x = malloc(n * sizeof *x), *y = malloc(n * sizeof *y);
    int *owner = malloc(n * sizeof *owner);
    if (!x || !y || !owner) return 0;
    for (long i = 0; i < n; i++) {
        x[i] = (double)(i % 97);
        y[i] = (double)(i % 13);
    }
    int team = 0;
#pragma omp parallel for schedule(static)
    for (long i = 0; i < n; i++) {
        y[i] += 2.0 * x[i];
        owner[i] = omp_get_thread_num();
        if (i == 0) team = omp_get_num_threads();
    }
#pragma omp parallel for schedule(dynamic, 64)
    for (long i = 0; i < n; i++) y[i] += 3.0 * x[i];
#pragma omp parallel for schedule(guided)
    for (long i = 0; i < n; i++) y[i] -= x[i];
    long bad = 0, used = 0;
    int seen[256] = {0};
    for (long i = 0; i < n; i++) {
        double want = (double)(i % 13) + 4.0 * (double)(i % 97);
        if (y[i] != want) bad++;
        if (owner[i] >= 0 && owner[i] < 256 && !seen[owner[i]]++) used++;
    }
    int ok = bad == 0 && team == nt && used == (n >= nt ? nt : n);
    printf("parfor     threads %d elements %ld team %d workers %ld %s\n", nt, n, team, used, ok ? "ok" : "WRONG");
    free(x);
    free(y);
    free(owner);
    return ok;
}

/* ---- reduction --------------------------------------------------------- */
/* reductions: sum, product of signs, minimum and maximum. */
static int k_reduction(void) {
    long n = size ? size : 1L << 16;
    long sum = 0, lo = n, hi = -1;
    int sign = 1;
#pragma omp parallel for reduction(+ : sum) reduction(min : lo) reduction(max : hi) reduction(* : sign)
    for (long i = 0; i < n; i++) {
        long v = (i * 7919) % n;
        sum += v;
        if (v < lo) lo = v;
        if (v > hi) hi = v;
        if (i % 1024 == 0) sign = -sign;
    }
    /* 7919 is prime, so for n not divisible by it i -> 7919*i mod n is a
     * permutation when gcd(7919, n) = 1: the values are 0..n-1. */
    long want = n * (n - 1) / 2;
    int want_sign = ((n + 1023) / 1024) % 2 ? -1 : 1;
    int ok = sum == want && lo == 0 && hi == n - 1 && sign == want_sign;
    printf("reduction  threads %d elements %ld sum %ld min %ld max %ld sign %d %s\n", nt, n, sum, lo, hi, sign,
           ok ? "ok" : "WRONG");
    return ok;
}

/* ---- barrier ----------------------------------------------------------- */
/* barriers, single and master: a phased 1-D stencil. */
static unsigned long checksum(const long *a, long n) {
    unsigned long s = 0;
    for (long i = 0; i < n; i++) s = s * 31 + (unsigned long)a[i];
    return s;
}

static int k_barrier(void) {
    long n = size ? size : 1024;
    int steps = 16;
    long *a = malloc(n * sizeof *a), *b = malloc(n * sizeof *b), *s = malloc(n * sizeof *s), *t = malloc(n * sizeof *t);
    if (!a || !b || !s || !t || n < 3) return 0;
    for (long i = 0; i < n; i++) a[i] = s[i] = (i * 37) % 101;
    int phases = 0, masters = 0;
#pragma omp parallel
    {
        for (int k = 0; k < steps; k++) {
#pragma omp single
            {
                a[0] = k;
                a[n - 1] = -k;
                phases++;
            }
#pragma omp for
            for (long i = 1; i < n - 1; i++) b[i] = (a[i - 1] + a[i] + a[i + 1]) / 3;
#pragma omp for
            for (long i = 1; i < n - 1; i++) a[i] = b[i];
#pragma omp barrier
#pragma omp master
            masters++;
        }
    }
    for (int k = 0; k < steps; k++) {
        s[0] = k;
        s[n - 1] = -k;
        for (long i = 1; i < n - 1; i++) t[i] = (s[i - 1] + s[i] + s[i + 1]) / 3;
        for (long i = 1; i < n - 1; i++) s[i] = t[i];
    }
    unsigned long c = checksum(a, n);
    int ok = c == checksum(s, n) && phases == steps && masters == steps;
    printf("barrier    threads %d points %ld steps %d checksum %lu %s\n", nt, n, steps, c % 100000000, ok ? "ok" : "WRONG");
    free(a);
    free(b);
    free(s);
    free(t);
    return ok;
}

/* ---- critical ---------------------------------------------------------- */
/* mutual exclusion: critical sections, atomics and locks. */
static int k_critical(void) {
    long iters = size ? size : 2000;
    long crit = 0, atom = 0, locked = 0;
    omp_lock_t lock;
    omp_init_lock(&lock);
    int team = 1;
#pragma omp parallel
    {
#pragma omp master
        team = omp_get_num_threads();
        for (long i = 0; i < iters; i++) {
#pragma omp critical(counter)
            crit++;
#pragma omp atomic
            atom++;
            omp_set_lock(&lock);
            locked++;
            omp_unset_lock(&lock);
        }
    }
    omp_destroy_lock(&lock);
    long want = (long)team * iters;
    int ok = team == nt && crit == want && atom == want && locked == want;
    printf("critical   threads %d iterations %ld critical %ld atomic %ld lock %ld %s\n", nt, iters, crit, atom, locked,
           ok ? "ok" : "WRONG");
    return ok;
}

/* ---- tasks ------------------------------------------------------------- */
/* tasks: a recursive Fibonacci with task and taskwait, and a task */
static long fib_serial(int n) { return n < 2 ? n : fib_serial(n - 1) + fib_serial(n - 2); }

static long fib(int n) {
    if (n < 12) return fib_serial(n);
    long a, b;
#pragma omp task shared(a)
    a = fib(n - 1);
#pragma omp task shared(b)
    b = fib(n - 2);
#pragma omp taskwait
    return a + b;
}

struct node { long value, square; struct node *next; };

static int k_tasks(void) {
    int n = size ? (int)size : 18;
    long f = 0;
    enum { NODES = 200 };
    struct node *nodes = calloc(NODES, sizeof *nodes);
    if (!nodes) return 0;
    for (int i = 0; i < NODES; i++) {
        nodes[i].value = i;
        nodes[i].next = i + 1 < NODES ? &nodes[i + 1] : 0;
    }
    int executors[256] = {0};
#pragma omp parallel
#pragma omp single
    {
        f = fib(n);
        for (struct node *p = nodes; p; p = p->next) {
#pragma omp task firstprivate(p)
            {
                p->square = p->value * p->value;
                int me = omp_get_thread_num();
                if (me < 256) {
#pragma omp atomic
                    executors[me]++;
                }
            }
        }
#pragma omp taskwait
    }
    long sq = 0;
    for (int i = 0; i < NODES; i++) sq += nodes[i].square;
    long want_sq = (long)(NODES - 1) * NODES * (2 * NODES - 1) / 6;
    int ran = 0;
    for (int i = 0; i < 256; i++) ran += executors[i];
    int ok = f == fib_serial(n) && sq == want_sq && ran == NODES;
    printf("tasks      threads %d fib(%d) %ld squares %ld %s\n", nt, n, f, sq, ok ? "ok" : "WRONG");
    free(nodes);
    return ok;
}

int main(int argc, char **argv) {
    const char *which = argc > 1 ? argv[1] : "all";
    if (argc > 2) {
        nt = (int)strtol(argv[2], 0, 10);
        if (nt < 1) nt = 1;
        omp_set_num_threads(nt);
    } else {
        nt = omp_get_max_threads();
    }
    size = argc > 3 ? strtol(argv[3], 0, 10) : 0;
    struct { const char *name; int (*fn)(void); } k[] = {
        {"parfor", k_parfor}, {"reduction", k_reduction}, {"barrier", k_barrier},
        {"critical", k_critical}, {"tasks", k_tasks},
    };
    int ran = 0, ok = 1;
    for (int i = 0; i < 5; i++) {
        if (strcmp(which, "all") && strcmp(which, k[i].name)) continue;
        ok &= k[i].fn();
        ran++;
    }
    if (!ran) {
        fprintf(stderr, "unknown kernel %s (parfor, reduction, barrier, critical, tasks or all)\n", which);
        return 2;
    }
    return ok ? 0 : 1;
}

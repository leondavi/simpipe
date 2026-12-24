/* Shared helpers for the simpipe memory and loop-kernel benchmarks.
 *
 * Every program takes an input size as argv[1] (`small`, the default, or
 * `medium`), times its kernel between simpipe_roi(1) and simpipe_roi(0),
 * checks its own result, prints one result line ending in a 64-bit checksum
 * and exits with 0 when the check passed (1 when it failed, 2 on a usage
 * error).
 *
 * The checksums hash integers only (floating-point results are converted to
 * integers after an exactness check), so they are the same on every ISA. */
#ifndef SIMPIPE_BENCH_H
#define SIMPIPE_BENCH_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "simpipe_roi.h"

enum { SIZE_SMALL = 0, SIZE_MEDIUM = 1 };

static const char *const size_names[] = {"small", "medium"};

/* argv[1]: `small` (also when absent) or `medium`. */
static inline int bench_size(int argc, char **argv, const char *prog) {
    if (argc < 2 || strcmp(argv[1], "small") == 0)
        return SIZE_SMALL;
    if (strcmp(argv[1], "medium") == 0)
        return SIZE_MEDIUM;
    fprintf(stderr, "usage: %s [small|medium]\n", prog);
    exit(2);
}

static inline void bench_fail(const char *prog, const char *what) {
    printf("%s: FAIL: %s\n", prog, what);
    exit(1);
}

static inline void *bench_alloc(size_t bytes, const char *prog) {
    void *p = malloc(bytes);
    if (!p) {
        fprintf(stderr, "%s: out of memory (%zu bytes)\n", prog, bytes);
        exit(2);
    }
    return p;
}

/* Deterministic pseudo-random numbers: a 64-bit xor-shift generator. */
static uint64_t rng_state = 0x2545f4914f6cdd1dULL;

static inline void rng_seed(uint64_t s) { rng_state = s ? s : 1; }

static inline uint64_t rng_next(void) {
    uint64_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return rng_state = x;
}

/* Uniform in [0, n) for n < 2^32. */
static inline uint32_t rng_below(uint32_t n) { return (uint32_t)(((rng_next() >> 32) * (uint64_t)n) >> 32); }

/* A stateless mix of a 64-bit key, for matrices defined element by element. */
static inline uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

/* The result checksum: a 64-bit multiplicative hash over integers. */
static inline uint64_t ck_add(uint64_t h, int64_t v) {
    h ^= (uint64_t)v;
    h *= 0x100000001b3ULL;
    return h ^ (h >> 29);
}

#define CK_INIT 0xcbf29ce484222325ULL

#endif

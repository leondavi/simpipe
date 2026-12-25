/* Shared helpers of the parallel benchmark suite (par-*).
 *
 * Every program of the suite:
 *   - takes the thread count as its first argument and a problem size after
 *     it (see each program's usage line);
 *   - checks its own result and exits with 1 if it is wrong;
 *   - prints one line ending in `checksum <16 hex digits> ok`, where the
 *     checksum depends only on the problem size: the same for every thread
 *     count, on RISC-V and on x86-64;
 *   - marks its parallel region with par_roi(1) ... par_roi(0), so that a
 *     simulator can report the cycles of the region alone. */
#ifndef PAR_COMMON_H
#define PAR_COMMON_H
#include <stdint.h>
#include <string.h>

#include "mt_common.h"

/* Region-of-interest marker: the simpipe system call 0x5150 (argument 1 =
 * begin, 0 = end), on RISC-V and on x86-64. Outside simpipe the call fails
 * with ENOSYS and changes nothing. */
static inline void par_roi(long on) {
#if defined(__riscv)
    register long a0 __asm__("a0") = on;
    register long a7 __asm__("a7") = 0x5150;
    __asm__ volatile("ecall" : "+r"(a0) : "r"(a7) : "memory");
#elif defined(__x86_64__)
    long ret;
    __asm__ volatile("syscall" : "=a"(ret) : "a"(0x5150L), "D"(on) : "rcx", "r11", "memory");
    (void)ret;
#else
    (void)on;
#endif
}

/* Integer argument i, or `dflt` if it is absent; at least `min`. */
static inline long arg_long(int argc, char **argv, int i, long dflt, long min) {
    long v = argc > i ? strtol(argv[i], 0, 10) : dflt;
    return v < min ? min : v;
}

/* Argument i if present, else `dflt`. */
static inline const char *arg_str(int argc, char **argv, int i, const char *dflt) {
    return argc > i ? argv[i] : dflt;
}

/* The share [lo, hi) of `n` items that thread `id` of `nt` owns: contiguous
 * blocks whose sizes differ by at most one. */
static inline void block_range(long n, int id, int nt, long *lo, long *hi) {
    *lo = n * id / nt;
    *hi = n * (id + 1) / nt;
}

/* A well-mixed 64-bit hash of an integer (the SplitMix64 finalizer). */
static inline uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

/* FNV-1a over 64-bit words, folded byte by byte (host-independent). */
#define FNV_INIT 0xcbf29ce484222325ULL
static inline uint64_t fnv_add(uint64_t h, uint64_t v) {
    for (int i = 0; i < 8; i++) {
        h ^= (v >> (8 * i)) & 0xff;
        h *= 0x100000001b3ULL;
    }
    return h;
}

/* The result line: `<what> ... checksum <hex> ok|WRONG`, and the exit code. */
static inline int finish(const char *what, uint64_t checksum, int ok) {
    printf("%s checksum %016llx %s\n", what, (unsigned long long)checksum, ok ? "ok" : "WRONG");
    return ok ? 0 : 1;
}

/* Memory for n items of `size` bytes, or exit with code 2. The memory is
 * not cleared: the programs initialize everything they read (clearing a
 * large block byte by byte, as a C library's calloc may, would dominate
 * the run). */
static inline void *xmalloc(size_t n, size_t size) {
    void *p = malloc(n ? n * size : 1);
    if (!p) {
        fprintf(stderr, "out of memory\n");
        exit(2);
    }
    return p;
}

/* Spawn threads 0..nt-1 running fn((void *)id) and wait for all of them. */
static inline void run_threads(int nt, void *(*fn)(void *)) {
    pthread_t t[MAX_THREADS];
    for (long i = 0; i < nt; i++) spawn(&t[i], fn, (void *)(size_t)i);
    join_all(t, nt);
}

/* Room for one value per cache line (no false sharing between threads). */
struct padded {
    _Alignas(64) uint64_t v;
    char pad[64 - sizeof(uint64_t)];
};
#endif

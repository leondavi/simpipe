/* simpipe_gpu.h -- drive the simulated GPU from a CPU program.
 *
 * Run the program with a GPU attached:
 *     simpipe run prog --gpu-preset edu-small
 * (or the configuration key gpu.preset). Without a GPU the calls return
 * -ENOSYS (-38).
 *
 * The device has its own memory: buffers are allocated with
 * simpipe_gpu_alloc and addressed by 32-bit device addresses. Work is
 * queued on streams 0..7 and runs asynchronously; commands of one stream
 * run in order, different streams overlap.
 *
 *   simpipe_gpu_upload    copies host data to the device. The host buffer is
 *                         read when the call is made and may be reused at once.
 *   simpipe_gpu_download  copies device data to the host. The data is in host
 *                         memory once simpipe_gpu_sync (or a successful
 *                         simpipe_gpu_query) of that stream has returned.
 *   simpipe_gpu_launch    runs a kernel: a bundled kernel by name
 *                         ("vector_add", "reduce_shared.simt") or SIMT
 *                         assembly text, loaded with simpipe_gpu_kernel.
 *
 * Supported for RISC-V (rv64) and x86-64 Linux programs.
 */
#ifndef SIMPIPE_GPU_H
#define SIMPIPE_GPU_H

#include <stddef.h>
#include <stdint.h>

#define SIMPIPE_GPU_ALLOC    0x5160
#define SIMPIPE_GPU_KERNEL   0x5161
#define SIMPIPE_GPU_UPLOAD   0x5162
#define SIMPIPE_GPU_DOWNLOAD 0x5163
#define SIMPIPE_GPU_LAUNCH   0x5164
#define SIMPIPE_GPU_QUERY    0x5165
#define SIMPIPE_GPU_CYCLE    0x5166

/* A device address. */
typedef uint32_t simpipe_dptr;

static inline long simpipe_gpu_call(long n, long a0, long a1, long a2, long a3, long a4) {
#if defined(__riscv)
    register long r0 __asm__("a0") = a0;
    register long r1 __asm__("a1") = a1;
    register long r2 __asm__("a2") = a2;
    register long r3 __asm__("a3") = a3;
    register long r4 __asm__("a4") = a4;
    register long r7 __asm__("a7") = n;
    __asm__ volatile("ecall" : "+r"(r0) : "r"(r1), "r"(r2), "r"(r3), "r"(r4), "r"(r7) : "memory");
    return r0;
#elif defined(__x86_64__)
    long ret;
    register long r10 __asm__("r10") = a3;
    register long r8 __asm__("r8") = a4;
    __asm__ volatile("syscall"
                     : "=a"(ret)
                     : "a"(n), "D"(a0), "S"(a1), "d"(a2), "r"(r10), "r"(r8)
                     : "rcx", "r11", "memory");
    return ret;
#else
#error "simpipe_gpu.h supports RISC-V and x86-64"
#endif
}

/* Allocate `bytes` of zeroed device memory; returns the device address, or
 * 0 when the device is out of memory or absent. */
static inline simpipe_dptr simpipe_gpu_alloc(size_t bytes) {
    long r = simpipe_gpu_call(SIMPIPE_GPU_ALLOC, (long)bytes, 0, 0, 0, 0);
    return r < 0 ? 0 : (simpipe_dptr)r;
}

/* Load a kernel: `text` is a bundled kernel name or SIMT assembly; `name`
 * selects one of several kernels in it (NULL: the first). Returns a kernel
 * id (>= 0) or a negative error. */
static inline int simpipe_gpu_kernel(const char *text, const char *name) {
    return (int)simpipe_gpu_call(SIMPIPE_GPU_KERNEL, (long)text, (long)name, 0, 0, 0);
}

static inline int simpipe_gpu_upload(int stream, simpipe_dptr dst, const void *src, size_t bytes) {
    return (int)simpipe_gpu_call(SIMPIPE_GPU_UPLOAD, stream, dst, (long)src, (long)bytes, 0);
}

static inline int simpipe_gpu_download(int stream, void *dst, simpipe_dptr src, size_t bytes) {
    return (int)simpipe_gpu_call(SIMPIPE_GPU_DOWNLOAD, stream, (long)dst, src, (long)bytes, 0);
}

/* Launch kernel `k` on a grid of `grid` work-groups of `wg` threads (x, y,
 * z each) with `n` 32-bit parameters (device addresses, integers, or the
 * bits of floats). */
static inline int simpipe_gpu_launch(int stream, int k, const uint32_t grid[3], const uint32_t wg[3],
                                     const uint32_t *params, int n) {
    uint32_t dims[6] = {grid[0], grid[1], grid[2], wg[0], wg[1], wg[2]};
    return (int)simpipe_gpu_call(SIMPIPE_GPU_LAUNCH, stream, k, (long)dims, (long)params, n);
}

/* One-dimensional launch: `groups` work-groups of `wg` threads. */
static inline int simpipe_gpu_launch1d(int stream, int k, uint32_t groups, uint32_t wg, const uint32_t *params,
                                       int n) {
    uint32_t g[3] = {groups, 1, 1}, w[3] = {wg, 1, 1};
    return simpipe_gpu_launch(stream, k, g, w, params, n);
}

/* 1 when everything queued on `stream` (-1: on every stream) has finished
 * (its downloads are then in host memory), 0 while work is pending. If a
 * kernel on the stream failed while it ran (an out-of-bounds access, a
 * deadlock), the query that finds the stream finished returns -EIO (-5)
 * instead of 1, once; the stream then goes on with its next command. */
static inline int simpipe_gpu_query(int stream) {
    return (int)simpipe_gpu_call(SIMPIPE_GPU_QUERY, stream, 0, 0, 0, 0);
}

/* Wait for `stream` (-1: every stream). The CPU polls while it waits.
 * Returns 0, or a negative errno: -EIO if a kernel on the stream failed. */
static inline int simpipe_gpu_sync(int stream) {
    int r;
    while ((r = simpipe_gpu_query(stream)) == 0) {
    }
    return r < 0 ? r : 0;
}

/* The current cycle of the clock the CPU and the GPU share. */
static inline uint64_t simpipe_gpu_cycle(void) {
    return (uint64_t)simpipe_gpu_call(SIMPIPE_GPU_CYCLE, 0, 0, 0, 0, 0);
}

/* The bits of a float, for kernel parameters. */
static inline uint32_t simpipe_f32_bits(float f) {
    union {
        float f;
        uint32_t u;
    } v = {f};
    return v.u;
}

#endif

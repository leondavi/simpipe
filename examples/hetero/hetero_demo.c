/* hetero_demo.c -- a CPU program that drives the simulated GPU.
 *
 *   simpipe run hetero_demo --gpu-preset edu-small            # check
 *   simpipe run hetero_demo --gpu-preset edu-small -- contend
 *
 * check    runs the bundled vector_add and reduce_shared kernels on the GPU,
 *          and an embedded SIMT kernel, and checks every result on the CPU.
 * contend  times a memory-bound CPU loop alone and while the GPU streams
 *          through its own memory: both share one DRAM, so the loop is slower
 *          the second time.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "simpipe_gpu.h"

/* Sum of a strided walk over a buffer, `passes` times: every thread i adds
 * in[i], in[i + T], in[i + 2T], ... (T = all threads) and stores its sum. */
static const char *STREAM_SUM =
    ".kernel stream_sum\n"
    "    ld.param r0, [0]\n"          /* in */
    "    ld.param r1, [1]\n"          /* out */
    "    ld.param r2, [2]\n"          /* n */
    "    ld.param r3, [3]\n"          /* passes */
    "    mov r4, %ctaid.x\n"
    "    mov r5, %ntid.x\n"
    "    mov r6, %tid.x\n"
    "    mad.lo.u32 r7, r4, r5, r6\n" /* i */
    "    mov r8, %nctaid.x\n"
    "    mul.lo.u32 r9, r8, r5\n"     /* T */
    "    mov r10, 0\n"
    "    mov r11, 0\n"
    "PASS:\n"
    "    mov r12, r7\n"
    "ELEM:\n"
    "    setp.ge.u32 p0, r12, r2\n"
    "    @p0 bra NEXT\n"
    "    shl r13, r12, 2\n"
    "    add r13, r13, r0\n"
    "    ld.global.u32 r14, [r13]\n"
    "    add r10, r10, r14\n"
    "    add r12, r12, r9\n"
    "    bra ELEM\n"
    "NEXT:\n"
    "    add r11, r11, 1\n"
    "    setp.lt.u32 p1, r11, r3\n"
    "    @p1 bra PASS\n"
    "    shl r15, r7, 2\n"
    "    add r15, r15, r1\n"
    "    st.global.u32 [r15], r10\n"
    "    exit\n";

static int check(void) {
    int ok = 1;

    /* vector_add: c = a + b */
    enum { N = 2048 };
    static float a[N], b[N], c[N];
    for (int i = 0; i < N; i++) {
        a[i] = (float)i * 0.5f;
        b[i] = 3.0f - (float)i;
        c[i] = -1.0f;
    }
    simpipe_dptr da = simpipe_gpu_alloc(sizeof a), db = simpipe_gpu_alloc(sizeof b), dc = simpipe_gpu_alloc(sizeof c);
    int vadd = simpipe_gpu_kernel("vector_add", NULL);
    if (!da || !db || !dc || vadd < 0) {
        /* Not an error: the program only has nothing to do. */
        printf("no GPU attached (run with --gpu-preset)\n");
        return 0;
    }
    simpipe_gpu_upload(0, da, a, sizeof a);
    simpipe_gpu_upload(0, db, b, sizeof b);
    uint32_t p[4] = {da, db, dc, N};
    simpipe_gpu_launch1d(0, vadd, (N + 255) / 256, 256, p, 4);
    simpipe_gpu_download(0, c, dc, sizeof c);
    uint64_t t0 = simpipe_gpu_cycle();
    simpipe_gpu_sync(0);
    uint64_t t1 = simpipe_gpu_cycle();
    int bad = 0;
    for (int i = 0; i < N; i++)
        bad += c[i] != a[i] + b[i];
    printf("vector_add: %d elements, %s (waited %llu cycles)\n", N, bad ? "WRONG" : "ok",
           (unsigned long long)(t1 - t0));
    ok &= !bad;

    /* reduce_shared on stream 1: the sum of M values */
    enum { M = 8192 };
    static uint32_t v[M];
    uint32_t sum = 0, got = 0;
    for (int i = 0; i < M; i++) {
        v[i] = (uint32_t)(i * 2654435761u) >> 20;
        sum += v[i];
    }
    simpipe_dptr dv = simpipe_gpu_alloc(sizeof v), dsum = simpipe_gpu_alloc(4);
    int red = simpipe_gpu_kernel("reduce_shared.simt", NULL);
    simpipe_gpu_upload(1, dv, v, sizeof v);
    uint32_t q[3] = {dv, dsum, M};
    simpipe_gpu_launch1d(1, red, M / 256, 256, q, 3);
    simpipe_gpu_download(1, &got, dsum, 4);
    simpipe_gpu_sync(1);
    printf("reduce_shared: sum %u, expected %u, %s\n", got, sum, got == sum ? "ok" : "WRONG");
    ok &= got == sum;

    /* An embedded kernel: per-thread sums of a strided walk, twice. */
    enum { K = 4096, T = 512 };
    static uint32_t in[K], out[T];
    for (int i = 0; i < K; i++)
        in[i] = (uint32_t)i & 0xff;
    simpipe_dptr din = simpipe_gpu_alloc(sizeof in), dout = simpipe_gpu_alloc(sizeof out);
    int ss = simpipe_gpu_kernel(STREAM_SUM, "stream_sum");
    simpipe_gpu_upload(0, din, in, sizeof in);
    uint32_t r[4] = {din, dout, K, 2};
    simpipe_gpu_launch1d(0, ss, T / 128, 128, r, 4);
    simpipe_gpu_download(0, out, dout, sizeof out);
    simpipe_gpu_sync(-1);
    bad = 0;
    for (int t = 0; t < T; t++) {
        uint32_t s = 0;
        for (int j = t; j < K; j += T)
            s += in[j];
        bad += out[t] != 2 * s;
    }
    printf("stream_sum: %d threads, %s\n", T, bad ? "WRONG" : "ok");
    ok &= !bad;
    printf("%s\n", ok ? "all results correct" : "SOME RESULTS WRONG");
    return ok ? 0 : 1;
}

/* A memory-bound CPU loop: one load per 64-byte line of a 4 MiB array. */
enum { WORDS = 1 << 19 };
static uint64_t big[WORDS];

static uint64_t cpu_loop(uint64_t *sum) {
    uint64_t t0 = simpipe_gpu_cycle(), s = 0;
    for (int i = 0; i < WORDS; i += 8)
        s += big[i];
    *sum += s;
    return simpipe_gpu_cycle() - t0;
}

static int contend(void) {
    enum { N = 1 << 20, T = 1024 };
    for (int i = 0; i < WORDS; i++)
        big[i] = (uint64_t)i;
    uint32_t *in = malloc(N * 4);
    for (int i = 0; i < N; i++)
        in[i] = 1;
    simpipe_dptr din = simpipe_gpu_alloc(N * 4), dout = simpipe_gpu_alloc(T * 4);
    int ss = simpipe_gpu_kernel(STREAM_SUM, NULL);
    if (!din || ss < 0) {
        printf("no GPU attached (run with --gpu-preset)\n");
        return 0;
    }
    simpipe_gpu_upload(0, din, in, N * 4);
    simpipe_gpu_sync(0);
    uint64_t sum = 0;
    cpu_loop(&sum);
    uint64_t alone = cpu_loop(&sum);
    uint32_t p[4] = {din, dout, N, 8};
    simpipe_gpu_launch1d(0, ss, T / 256, 256, p, 4);
    uint64_t shared = cpu_loop(&sum);
    int running = simpipe_gpu_query(0) == 0;
    simpipe_gpu_sync(0);
    uint32_t out0 = 0;
    simpipe_gpu_download(0, &out0, dout, 4);
    simpipe_gpu_sync(0);
    printf("cpu loop alone: %llu cycles\n", (unsigned long long)alone);
    printf("cpu loop with gpu: %llu cycles\n", (unsigned long long)shared);
    printf("gpu still running after the loop: %s\n", running ? "yes" : "no");
    printf("gpu result %s, checksum %llu\n", out0 == 8u * (N / T) ? "ok" : "WRONG", (unsigned long long)sum);
    return out0 == 8u * (N / T) ? 0 : 1;
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "contend") == 0)
        return contend();
    return check();
}

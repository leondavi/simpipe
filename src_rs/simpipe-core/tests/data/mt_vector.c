/* Threads using the RISC-V vector extension with different element widths:
 * even threads add 32-bit arrays (e32, m4), odd threads 16-bit arrays (e16,
 * m2), each on its own slice, while the others run. Each thread also reports
 * VLMAX for e32/m1, which must follow the configured VLEN in every thread.
 * The vector state (vl, vtype, v0-v31) is per thread: a thread switched out
 * between vsetvl and the vector instructions must find its own state again.
 *
 * Build (zig 0.13+): zig cc -target riscv64-linux-musl -mcpu=baseline_rv64+v \
 *   -static -O2 -s -pthread -o mt_vector.riscv64 mt_vector.c
 */
#include <pthread.h>
#include <riscv_vector.h>
#include <stdio.h>

#define N 2048
#define T 4
static int a32[N], b32[N], c32[N];
static short a16[N], b16[N], c16[N];
static long vlmax[T], sums[T];

static void *work(void *p) {
    long id = (long)p;
    vlmax[id] = (long)__riscv_vsetvlmax_e32m1();
    long lo = N * id / T, hi = N * (id + 1) / T, s = 0;
    if (id % 2 == 0) {
        for (long i = lo; i < hi;) {
            size_t vl = __riscv_vsetvl_e32m4(hi - i);
            vint32m4_t x = __riscv_vle32_v_i32m4(&a32[i], vl);
            vint32m4_t y = __riscv_vle32_v_i32m4(&b32[i], vl);
            __riscv_vse32_v_i32m4(&c32[i], __riscv_vadd_vv_i32m4(x, y, vl), vl);
            i += vl;
        }
        for (long i = lo; i < hi; i++) s += c32[i];
    } else {
        for (long i = lo; i < hi;) {
            size_t vl = __riscv_vsetvl_e16m2(hi - i);
            vint16m2_t x = __riscv_vle16_v_i16m2(&a16[i], vl);
            vint16m2_t y = __riscv_vle16_v_i16m2(&b16[i], vl);
            __riscv_vse16_v_i16m2(&c16[i], __riscv_vsub_vv_i16m2(x, y, vl), vl);
            i += vl;
        }
        for (long i = lo; i < hi; i++) s += c16[i];
    }
    sums[id] = s;
    return 0;
}

int main(void) {
    for (int i = 0; i < N; i++) {
        a32[i] = i;
        b32[i] = 3 * i;
        a16[i] = (short)(i % 1000);
        b16[i] = (short)(i % 7);
    }
    pthread_t t[T];
    for (long i = 0; i < T; i++) pthread_create(&t[i], 0, work, (void *)i);
    for (int i = 0; i < T; i++) pthread_join(t[i], 0);
    long want[T] = {0};
    for (int k = 0; k < T; k++)
        for (long i = N * k / T; i < N * (k + 1) / T; i++)
            want[k] += k % 2 == 0 ? 4L * i : (short)(i % 1000) - (short)(i % 7);
    int ok = 1;
    for (int k = 0; k < T; k++) ok &= sums[k] == want[k] && vlmax[k] == vlmax[0];
    printf("vlmax %ld sums %ld %ld %ld %ld %s\n", vlmax[0], sums[0], sums[1], sums[2], sums[3], ok ? "ok" : "WRONG");
    return ok ? 0 : 1;
}

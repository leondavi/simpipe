/* matmul_cx.c -- a tiled int8 matrix multiply on a MAC array (custom slot 0).
 *
 * C (32x32 int32) = A (32x64 int8) x B (64x32 int8) in 4x4x16 tiles on
 * builtin:mac_array (or a Python component with the same interface), checked
 * against a scalar loop.
 *
 *   zig cc -target riscv64-linux-musl -O2 -static -o matmul_cx examples/accel/matmul_cx.c
 *   simpipe run matmul_cx -c examples/accel/mac_soc.toml
 */
#include <stdint.h>
#include <stdio.h>

#include "simpipe_cx.h"

#define M 32
#define N 32
#define K 64

static int8_t a[M][K], b[K][N];
static int32_t c[M][N], ref[M][N];

int main(void) {
    for (int i = 0; i < M; i++)
        for (int k = 0; k < K; k++) a[i][k] = (int8_t)(i * 7 - k * 3);
    for (int k = 0; k < K; k++)
        for (int j = 0; j < N; j++) b[k][j] = (int8_t)(k * 5 + j * 11);

    SIMPIPE_CX_SETARG(0, 0, K);             /* row stride of A (bytes) */
    SIMPIPE_CX_SETARG(0, 1, N);             /* row stride of B */
    SIMPIPE_CX_SETARG(0, 3, N * 4);         /* row stride of C */
    for (int i = 0; i < M; i += 4)
        for (int j = 0; j < N; j += 4) {
            SIMPIPE_CX_SETARG(0, 2, &c[i][j]); /* the C tile */
            (void)SIMPIPE_CX(0, 1, &c[i][j], N * 4); /* zero */
            for (int k = 0; k < K; k += 16) (void)SIMPIPE_CX(0, 0, &a[i][k], &b[k][j]);
        }

    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            int32_t s = 0;
            for (int k = 0; k < K; k++) s += a[i][k] * b[k][j];
            ref[i][j] = s;
        }
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++)
            if (c[i][j] != ref[i][j]) {
                printf("mismatch at C[%d][%d]: %d != %d\n", i, j, c[i][j], ref[i][j]);
                return 1;
            }
    printf("ok\n");
    return 0;
}

/* Dense double-precision matrix multiply: SSE2 scalar FP and strided loads. */
#include "sp_sys.h"

#define M 32
static double A[M][M], B[M][M], C[M][M];

int main(void) {
    for (int i = 0; i < M; i++)
        for (int j = 0; j < M; j++) {
            A[i][j] = (double)((i + j) % 7) * 0.5;
            B[i][j] = (double)((i * j) % 5) + 1.0;
            C[i][j] = 0.0;
        }
    for (int i = 0; i < M; i++)
        for (int k = 0; k < M; k++) {
            double aik = A[i][k];
            for (int j = 0; j < M; j++) C[i][j] += aik * B[k][j];
        }
    double tr = 0.0;
    for (int i = 0; i < M; i++) tr += C[i][i];
    sp_puts("matmul trace=");
    sp_putf(tr);
    sp_puts("\n");
    return 0;
}

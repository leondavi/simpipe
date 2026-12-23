// matmul_tiled.cl -- C = A * B for square n x n matrices, 16x16 tiles in __local.
// Launch a 2-D grid: --grid n/16,n/16 --block 16,16. Compare its global memory
// traffic with matmul_naive.
#define TILE 16
__kernel void matmul_tiled(__global const float *A, __global const float *B,
                           __global float *C, int n) {
    __local float As[TILE][TILE];
    __local float Bs[TILE][TILE];
    int tx = get_local_id(0), ty = get_local_id(1);
    int col = get_group_id(0) * TILE + tx;
    int row = get_group_id(1) * TILE + ty;
    float acc = 0.0f;
    for (int t = 0; t < n / TILE; t++) {
        As[ty][tx] = A[row * n + t * TILE + tx];
        Bs[ty][tx] = B[(t * TILE + ty) * n + col];
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int k = 0; k < TILE; k++)
            acc += As[ty][k] * Bs[k][tx];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    C[row * n + col] = acc;
}

// Naive version: every work-item reads a full row of A and column of B.
__kernel void matmul_naive(__global const float *A, __global const float *B,
                           __global float *C, int n) {
    int col = get_global_id(0), row = get_global_id(1);
    float acc = 0.0f;
    for (int k = 0; k < n; k++)
        acc += A[row * n + k] * B[k * n + col];
    C[row * n + col] = acc;
}

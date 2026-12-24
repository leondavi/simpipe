// spmv_csr.cl -- sparse matrix-vector product y = A x, A in CSR form.
//
// Row r of A has the non-zeros val[e] in columns col_idx[e] for
// e = row_ptr[r] .. row_ptr[r + 1] - 1.
//
// spmv_scalar: one work-item per row; it walks its row in order,
//   sum = fma(val[e], x[col_idx[e]], sum). Simple, but neighbouring
//   work-items read far-apart parts of val and col_idx (poor coalescing),
//   and rows of different length make SGs diverge.
//   Launch: 1-D, any WG size, grid = ceil(n_rows / WG).
//
// spmv_vector: LANES = 8 consecutive work-items share one row. Lane l sums
//   the elements l, l + 8, l + 16, ... of the row (with fma, in that order),
//   then the 8 partial sums are combined in __local memory by a tree:
//   p[l] += p[l + 4], p[l] += p[l + 2], p[l] += p[l + 1]. Reads of val and
//   col_idx are contiguous across the lanes.
//   Launch: 1-D, WG = VEC_WG = 128 (required), grid = ceil(n_rows * 8 / 128).
//
// Parameters (both): row_ptr (n_rows + 1 ints), col_idx, val (one per
// non-zero), x (input vector), y (n_rows floats, output), n_rows.
#define LANES 8
#define VEC_WG 128

__kernel void spmv_scalar(__global const int *row_ptr, __global const int *col_idx,
                          __global const float *val, __global const float *x,
                          __global float *y, int n_rows) {
    int r = get_global_id(0);
    if (r >= n_rows)
        return;
    float sum = 0.0f;
    int end = row_ptr[r + 1];
    for (int e = row_ptr[r]; e < end; e++)
        sum = fma(val[e], x[col_idx[e]], sum);
    y[r] = sum;
}

__kernel void spmv_vector(__global const int *row_ptr, __global const int *col_idx,
                          __global const float *val, __global const float *x,
                          __global float *y, int n_rows) {
    __local float part[VEC_WG];
    int lid = get_local_id(0);
    int lane = lid & (LANES - 1);
    int r = get_global_id(0) / LANES;
    float sum = 0.0f;
    if (r < n_rows) {
        int end = row_ptr[r + 1];
        for (int e = row_ptr[r] + lane; e < end; e += LANES)
            sum = fma(val[e], x[col_idx[e]], sum);
    }
    part[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = LANES / 2; s > 0; s >>= 1) {
        if (lane < s)
            part[lid] += part[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane == 0 && r < n_rows)
        y[r] = part[lid];
}

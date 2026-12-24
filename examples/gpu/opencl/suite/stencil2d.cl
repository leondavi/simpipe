// stencil2d.cl -- one Jacobi step of 2-D heat diffusion (5-point stencil).
//
//   out[y][x] = in[y][x] + alpha * (in[y-1][x] + in[y+1][x] + in[y][x-1]
//                                   + in[y][x+1] - 4 * in[y][x])
//
// computed as fma(alpha, lap, in[y][x]) with lap = (((up + down) + left) +
// right) - 4 * centre. Cells on the border of the grid are held fixed (copied
// unchanged). The host calls the kernel repeatedly, swapping `in` and `out`
// (ping-pong buffers).
//
// Each WG first copies its TX x TY tile plus a one-cell halo into __local
// memory, so every input value is read from global memory about once.
//
// Parameters: in, out (w * h floats, row-major), w, h, alpha.
// Launch: 2-D, WG = TX x TY = 16 x 8 (required),
//         grid = ceil(w / 16) x ceil(h / 8).
#define TX 16
#define TY 8
#define HX (TX + 2)
#define HY (TY + 2)

__kernel void stencil2d(__global const float *in, __global float *out, int w, int h, float alpha) {
    __local float tile[HX * HY];
    int lx = get_local_id(0), ly = get_local_id(1);
    int x0 = get_group_id(0) * TX - 1;      // grid coordinates of tile[0]
    int y0 = get_group_id(1) * TY - 1;
    for (int k = ly * TX + lx; k < HX * HY; k += TX * TY) {
        int ty = k / HX;
        int tx = k - ty * HX;
        int gx = clamp(x0 + tx, 0, w - 1);
        int gy = clamp(y0 + ty, 0, h - 1);
        tile[k] = in[gy * w + gx];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int x = x0 + 1 + lx, y = y0 + 1 + ly;
    if (x >= w || y >= h)
        return;
    int c = (ly + 1) * HX + lx + 1;
    float v = tile[c];
    if (x == 0 || y == 0 || x == w - 1 || y == h - 1) {
        out[y * w + x] = v;
        return;
    }
    float sum = ((tile[c - HX] + tile[c + HX]) + tile[c - 1]) + tile[c + 1];
    float lap = sum - 4.0f * v;    // 4 * v is exact, fused or not
    out[y * w + x] = fma(alpha, lap, v);
}

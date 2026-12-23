// divergence.cl -- even and odd work-items take different paths.
// The warp executes both paths one after the other: SIMD efficiency drops to
// ~50% inside the if/else and recovers at the reconvergence point.
__kernel void divergence(__global int *out, int iters) {
    int i = get_global_id(0);
    int acc = 0;
    if (i & 1) {
        for (int k = 0; k < iters; k++)
            acc += k * 3;
    } else {
        for (int k = 0; k < iters; k++)
            acc -= k;
    }
    out[i] = acc;
}

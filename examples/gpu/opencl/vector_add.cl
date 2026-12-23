// vector_add.cl -- c[i] = a[i] + b[i]
// The OpenCL "hello world". Each work-item handles one element.
// Run:  simpipe gpu examples/gpu/opencl/vector_add.cl --grid 4 --block 256 \
//         --buffer f32:1024:iota --buffer f32:1024:ones --buffer f32:1024:zero --scalar 1024
__kernel void vector_add(__global const float *a, __global const float *b,
                         __global float *c, int n) {
    int i = get_global_id(0);
    if (i < n)
        c[i] = a[i] + b[i];
}

// saxpy.cl -- y[i] = a * x[i] + y[i]  (memory bound: 2 loads + 1 store per element)
// Same parameter order as examples/gpu/saxpy.simt: n, a, x, y.
__kernel void saxpy(int n, float a, __global const float *x, __global float *y) {
    int i = get_global_id(0);
    if (i < n)
        y[i] = a * x[i] + y[i];
}

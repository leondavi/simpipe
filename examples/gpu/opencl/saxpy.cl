// saxpy.cl -- y[i] = a * x[i] + y[i]  (memory bound: 2 loads + 1 store per element)
// The scalars come first here: `simpipe gpu` and the app bind --buffer and
// --scalar values to the parameters by kind, so pass x and y as buffers and
// n and a as scalars, as for examples/gpu/saxpy.simt.
__kernel void saxpy(int n, float a, __global const float *x, __global float *y) {
    int i = get_global_id(0);
    if (i < n)
        y[i] = a * x[i] + y[i];
}

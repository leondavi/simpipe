// histogram.cl -- 64-bin histogram of byte data with global atomics.
// Contention on popular bins serializes the atomics at the L2.
__kernel void histogram(__global const uchar *data, __global uint *bins, int n) {
    int i = get_global_id(0);
    if (i < n)
        atomic_inc(&bins[data[i] & 63]);
}

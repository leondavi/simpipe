// histogram.cl -- 256-bin histogram with privatized bins in __local memory.
//
// Each WG keeps its own copy of the histogram in __local memory and counts
// into it with local atomics, walking the input with a grid-stride loop. At
// the end the WG adds its non-zero bins to the global histogram with one
// global atomic per bin, so contention on global memory drops from one atomic
// per element to at most 256 per WG. The bin of a value is its low 8 bits.
//
// Parameters: data (n uints), bins (256 uints, zeroed by the host, output), n.
// Launch: 1-D, any WG size and any grid (the loop covers all n elements);
//         a few WGs per CU work well.
#define NBINS 256

__kernel void histogram_local(__global const uint *data, __global uint *bins, int n) {
    __local uint lh[NBINS];
    int lid = get_local_id(0);
    int wg = get_local_size(0);
    for (int b = lid; b < NBINS; b += wg)
        lh[b] = 0;
    barrier(CLK_LOCAL_MEM_FENCE);

    int stride = get_global_size(0);
    for (int i = get_global_id(0); i < n; i += stride)
        atomic_inc(&lh[data[i] & (NBINS - 1)]);
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int b = lid; b < NBINS; b += wg) {
        uint c = lh[b];
        if (c != 0)
            atomic_add(&bins[b], c);
    }
}

/*
 * reduction.cl -- SHOC Reduction: sum of a float array, each work-group
 * adding a grid-strided share in registers and then a tree in local memory.
 *
 * From SHOC (The Scalable HeterOgeneous Computing benchmark suite),
 * src/opencl/level1/reduction/reduction.cl.
 * Copyright (c) 2011, UT-Battelle, LLC. All rights reserved.
 * Redistributed under the BSD-3-Clause terms in LICENSE (this directory).
 *
 * Changes for simpipe:
 *   - Single precision only: FPTYPE is float (SHOC's SINGLE_PRECISION
 *     build); the double-precision variants are removed.
 *   - The `__local FPTYPE*` kernel argument is a local array declared in the
 *     kernel, sized by BLOCK_SIZE (256, the WG size the SHOC host uses).
 *   - The reduceNoLocal kernel (for devices without local memory) is removed.
 *   The reduction is unchanged.
 *
 * Parameters: g_idata (f32 buffer, n), g_odata (f32 buffer, one partial sum
 *   per WG), n (uint; a multiple of 2 * 256).
 * Launch: 1-D, WG 256 (required), any number of WGs (SHOC uses 64); the
 *   host adds the per-WG partial sums.
 */

#define FPTYPE float
#define BLOCK_SIZE 256

__kernel void
reduce(__global const FPTYPE *g_idata, __global FPTYPE *g_odata,
       const unsigned int n)
{
    __local FPTYPE sdata[BLOCK_SIZE];
    const unsigned int tid = get_local_id(0);
    unsigned int i = (get_group_id(0)*(get_local_size(0)*2)) + tid;
    const unsigned int gridSize = get_local_size(0)*2*get_num_groups(0);
    const unsigned int blockSize = get_local_size(0);

    sdata[tid] = 0;

    // Reduce multiple elements per thread, strided by grid size
    while (i < n)
    {
        sdata[tid] += g_idata[i] + g_idata[i+blockSize];
        i += gridSize;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // do reduction in shared mem
    for (unsigned int s = blockSize / 2; s > 0; s >>= 1)
    {
        if (tid < s)
        {
            sdata[tid] += sdata[tid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Write result back to global memory
    if (tid == 0)
    {
        g_odata[get_group_id(0)] = sdata[0];
    }
}

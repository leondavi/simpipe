// reduce_local.cl -- per-block sum with __local memory and barriers.
// Each block of 256 work-items writes one partial sum to out[group].
// Shows: __local arrays (simpipe shared memory), barrier(), divergence that
// grows as the tree reduction proceeds.
#define BLOCK 256
__kernel void reduce_local(__global const float *in, __global float *out, int n) {
    __local float tmp[BLOCK];
    int lid = get_local_id(0);
    int gid = get_global_id(0);
    tmp[lid] = gid < n ? in[gid] : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = BLOCK / 2; s > 0; s >>= 1) {
        if (lid < s)
            tmp[lid] += tmp[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0)
        out[get_group_id(0)] = tmp[0];
}

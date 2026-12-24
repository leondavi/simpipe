// scan.cl -- exclusive prefix sum of 32-bit unsigned integers (wrapping).
//
// scan_block: each WG scans a block of ELEMS = 2 * SCAN_WG elements in
// __local memory with the work-efficient two-phase algorithm: an up-sweep
// builds partial sums in a balanced tree, the root (the block total) is saved
// to sums[group] and replaced by 0, and a down-sweep pushes the prefixes back
// down the tree. Each work-item handles two elements. Elements past n count
// as 0.
//
// scan_add: adds offsets[group] to every element of block `group`.
//
// A full scan of n <= ELEMS * ELEMS elements takes three launches:
//   1. scan_block(in, out, sums, n)           grid = nb = ceil(n / ELEMS)
//   2. scan_block(sums, offsets, total, nb)   grid = 1   (scans the block totals)
//   3. scan_add(out, offsets, n)              grid = nb
// Integer addition is exact, so the result matches a sequential scan.
//
// Launch: 1-D, WG = SCAN_WG = 128 work-items (required) for both kernels.
#define SCAN_WG 128
#define ELEMS (2 * SCAN_WG)

__kernel void scan_block(__global const uint *in, __global uint *out, __global uint *sums, int n) {
    __local uint t[ELEMS];
    int lid = get_local_id(0);
    int base = get_group_id(0) * ELEMS;
    int a = lid, b = lid + SCAN_WG;
    t[a] = base + a < n ? in[base + a] : 0;
    t[b] = base + b < n ? in[base + b] : 0;

    // Up-sweep (reduce).
    int offset = 1;
    for (int d = SCAN_WG; d > 0; d >>= 1) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < d) {
            int ai = offset * (2 * lid + 1) - 1;
            int bi = offset * (2 * lid + 2) - 1;
            t[bi] += t[ai];
        }
        offset <<= 1;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        sums[get_group_id(0)] = t[ELEMS - 1];
        t[ELEMS - 1] = 0;
    }

    // Down-sweep.
    for (int d = 1; d < ELEMS; d <<= 1) {
        offset >>= 1;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < d) {
            int ai = offset * (2 * lid + 1) - 1;
            int bi = offset * (2 * lid + 2) - 1;
            uint left = t[ai];
            t[ai] = t[bi];
            t[bi] += left;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (base + a < n)
        out[base + a] = t[a];
    if (base + b < n)
        out[base + b] = t[b];
}

__kernel void scan_add(__global uint *out, __global const uint *offsets, int n) {
    int g = get_group_id(0);
    int i = g * ELEMS + get_local_id(0);
    uint off = offsets[g];
    if (i < n)
        out[i] += off;
    if (i + SCAN_WG < n)
        out[i + SCAN_WG] += off;
}

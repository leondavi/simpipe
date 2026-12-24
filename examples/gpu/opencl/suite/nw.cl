// nw.cl -- Needleman-Wunsch global alignment scores, blocked wavefront.
//
// H is the (n + 1) x (n + 1) score matrix (row-major, width n + 1) of two
// sequences a and b of length n (symbols are small integers):
//   H[i][0] = -gap * i,  H[0][j] = -gap * j                  (set by the host)
//   H[i][j] = max(H[i-1][j-1] + (a[i-1] == b[j-1] ? match : mismatch),
//                 H[i-1][j] - gap,  H[i][j-1] - gap)
//
// The inner n x n cells are cut into T x T tiles. Tile (tr, tc) needs the
// tiles above and to the left, so all tiles with tr + tc = tile_diag can run
// at once: one launch per tile anti-diagonal, one WG per tile. Inside a tile
// the WG runs its own wavefront in __local memory: in step k, work-item r
// computes cell (r, k - r) of the tile, with a barrier between steps.
// Integer arithmetic, so the result is exact.
//
// Parameters: seq_a, seq_b (n ints), H ((n + 1)^2 ints, updated), n (a
// multiple of T), tile_diag, match, mismatch, gap.
// Launch: 1-D, WG = T = 16 (required); for tile_diag = 0 .. 2 * n / T - 2,
//   grid = the number of tiles on that anti-diagonal,
//   min(tile_diag, n/T - 1) - max(0, tile_diag - (n/T - 1)) + 1.
#define T 16
#define TW (T + 1)

__kernel void nw_tiles(__global const int *seq_a, __global const int *seq_b,
                       __global int *H, int n, int tile_diag,
                       int match, int mismatch, int gap) {
    __local int tile[TW * TW];
    __local int sa[T];
    __local int sb[T];
    int lid = get_local_id(0);
    int ntiles = n / T;
    int tr = max(0, tile_diag - (ntiles - 1)) + get_group_id(0);
    int tc = tile_diag - tr;
    int r0 = tr * T, c0 = tc * T;     // H coordinates of tile[0][0], the halo corner
    int w = n + 1;

    tile[lid + 1] = H[r0 * w + c0 + 1 + lid];            // halo row above
    tile[(lid + 1) * TW] = H[(r0 + 1 + lid) * w + c0];   // halo column on the left
    if (lid == 0)
        tile[0] = H[r0 * w + c0];
    sa[lid] = seq_a[r0 + lid];
    sb[lid] = seq_b[c0 + lid];
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int k = 0; k < 2 * T - 1; k++) {
        int j = k - lid;
        if (j >= 0 && j < T) {
            int idx = (lid + 1) * TW + j + 1;
            int best = tile[idx - TW - 1] + (sa[lid] == sb[j] ? match : mismatch);
            best = max(best, tile[idx - TW] - gap);
            best = max(best, tile[idx - 1] - gap);
            tile[idx] = best;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Column lid of the tile, so that neighbouring work-items write
    // neighbouring addresses.
    for (int r = 0; r < T; r++)
        H[(r0 + 1 + r) * w + c0 + 1 + lid] = tile[(r + 1) * TW + lid + 1];
}

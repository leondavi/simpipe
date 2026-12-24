// nbody.cl -- all-pairs gravitational acceleration with softening.
//
// For every body i:
//   a_i = sum over j of m_j * d_ij / (|d_ij|^2 + eps2)^(3/2),  d_ij = p_j - p_i
// The j = i term is zero (d = 0), so no special case is needed. Per pair:
//   r2   = fma(dx, dx, fma(dy, dy, fma(dz, dz, eps2)))
//   inv  = rsqrt(r2);  s = m_j * ((inv * inv) * inv)
//   a   += d * s      (one fma per component)
// with j running from 0 to n - 1 in order.
//
// Bodies are stored as separate x, y, z, mass arrays. The j loop is tiled:
// each WG copies TILE bodies into __local memory, every work-item uses all of
// them, and the WG moves on to the next tile.
//
// Parameters: px, py, pz, mass (n floats each), ax, ay, az (n floats, output),
// n (a multiple of TILE), eps2 (softening squared, > 0).
// Launch: 1-D, WG = TILE = 64 (required), grid = n / 64.
#define TILE 64

__kernel void nbody_accel(__global const float *px, __global const float *py,
                          __global const float *pz, __global const float *mass,
                          __global float *ax, __global float *ay, __global float *az,
                          int n, float eps2) {
    __local float sx[TILE];
    __local float sy[TILE];
    __local float sz[TILE];
    __local float sm[TILE];
    int i = get_global_id(0);
    int lid = get_local_id(0);
    float xi = px[i], yi = py[i], zi = pz[i];
    float axi = 0.0f, ayi = 0.0f, azi = 0.0f;
    for (int t = 0; t < n; t += TILE) {
        sx[lid] = px[t + lid];
        sy[lid] = py[t + lid];
        sz[lid] = pz[t + lid];
        sm[lid] = mass[t + lid];
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int j = 0; j < TILE; j++) {
            float dx = sx[j] - xi;
            float dy = sy[j] - yi;
            float dz = sz[j] - zi;
            float r2 = fma(dx, dx, fma(dy, dy, fma(dz, dz, eps2)));
            float inv = rsqrt(r2);
            float inv3 = (inv * inv) * inv;
            float s = sm[j] * inv3;
            axi = fma(dx, s, axi);
            ayi = fma(dy, s, ayi);
            azi = fma(dz, s, azi);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    ax[i] = axi;
    ay[i] = ayi;
    az[i] = azi;
}

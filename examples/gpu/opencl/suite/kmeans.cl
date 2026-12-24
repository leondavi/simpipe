// kmeans.cl -- k-means assignment step: each point goes to its nearest centroid.
//
// Points are stored feature-major (points[j * n + i] is feature j of point i)
// so that neighbouring work-items read neighbouring addresses. Centroids are
// stored centroid-major (centroids[c * d + j]); each WG first copies all of
// them into __local memory. The squared distance is accumulated feature by
// feature with fma(diff, diff, dist); the first centroid with the smallest
// distance wins (strict <), so ties go to the lower index.
//
// Parameters: points (d * n floats), centroids (k * d floats), assign (n ints,
// output), n, k, d with k * d <= MAX_KD.
// Launch: 1-D, one work-item per point, any WG size: grid = ceil(n / WG).
#define MAX_KD 1024

__kernel void kmeans_assign(__global const float *points, __global const float *centroids,
                            __global int *assign, int n, int k, int d) {
    __local float cent[MAX_KD];
    int lid = get_local_id(0);
    int wg = get_local_size(0);
    for (int t = lid; t < k * d; t += wg)
        cent[t] = centroids[t];
    barrier(CLK_LOCAL_MEM_FENCE);

    int i = get_global_id(0);
    if (i >= n)
        return;
    int best = 0;
    float best_dist = 0.0f;
    for (int c = 0; c < k; c++) {
        float dist = 0.0f;
        for (int j = 0; j < d; j++) {
            float diff = points[j * n + i] - cent[c * d + j];
            dist = fma(diff, diff, dist);
        }
        if (c == 0 || dist < best_dist) {
            best_dist = dist;
            best = c;
        }
    }
    assign[i] = best;
}

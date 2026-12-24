// bfs.cl -- breadth-first search, one level per launch (level-synchronous).
//
// The graph is in CSR form: the out-neighbours of vertex v are
// col_idx[row_ptr[v] .. row_ptr[v + 1] - 1]. level[v] is the BFS depth of v,
// or -1 while v is unvisited; the host sets level[source] = 0.
//
// One launch expands the vertices at depth `depth`: each of them gives its
// unvisited neighbours depth + 1 and sets *changed. Two vertices may mark the
// same neighbour in the same launch; both store the same value, so the result
// does not depend on their order. The host clears *changed, launches with
// depth = 0, 1, 2, ... and stops after a launch that changed nothing.
//
// Parameters: row_ptr (n + 1 ints), col_idx (one int per edge), level (n ints,
// updated), changed (1 int), n, depth.
// Launch: 1-D, one work-item per vertex, any WG size: grid = ceil(n / WG).
__kernel void bfs_level(__global const int *row_ptr, __global const int *col_idx,
                        __global int *level, __global int *changed, int n, int depth) {
    int v = get_global_id(0);
    if (v >= n || level[v] != depth)
        return;
    int end = row_ptr[v + 1];
    for (int e = row_ptr[v]; e < end; e++) {
        int u = col_idx[e];
        if (level[u] == -1) {
            level[u] = depth + 1;
            *changed = 1;
        }
    }
}

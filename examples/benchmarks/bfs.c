/* mem-bfs: breadth-first search over a random sparse graph.
 *
 * The graph is undirected with n vertices and n * degree / 2 edges between
 * uniformly random vertex pairs, stored as a compressed adjacency list
 * (offsets plus neighbour array). A queue-based BFS from a source assigns
 * every reachable vertex its distance in edges. The access pattern is the
 * typical one of graph analytics: the frontier and adjacency lists stream,
 * the level array is read and written at data-dependent addresses, and the
 * branch on "already visited" is hard to predict. The timed region runs one
 * BFS from each of several sources.
 *
 *   mem-bfs [small|medium]
 *     small   4096 vertices, average degree 8, 2 sources
 *     medium  65536 vertices, average degree 8, 4 sources
 *
 * Self-check, for each source, from the edge list rather than the adjacency
 * arrays: the source has level 0; both ends of every edge are reached or
 * neither is, and their levels differ by at most one; every other reached
 * vertex has a neighbour one level closer. Together these mean the levels
 * are exact shortest-path distances. The number of reached vertices must
 * also equal the size of the source's connected component, computed
 * separately with a union-find over the edge list.
 */
#include "bench.h"

#define MAX_SOURCES 4

static __attribute__((noinline)) int bfs(int n, const int *restrict off, const int *restrict adj, int src,
                                         int *restrict level, int *restrict queue) {
    for (int v = 0; v < n; v++)
        level[v] = -1;
    int head = 0, tail = 0;
    level[src] = 0;
    queue[tail++] = src;
    while (head < tail) {
        int u = queue[head++];
        int next = level[u] + 1;
        for (int k = off[u]; k < off[u + 1]; k++) {
            int w = adj[k];
            if (level[w] < 0) {
                level[w] = next;
                queue[tail++] = w;
            }
        }
    }
    return tail;
}

static int find(int *parent, int v) {
    while (parent[v] != v) {
        parent[v] = parent[parent[v]];
        v = parent[v];
    }
    return v;
}

int main(int argc, char **argv) {
    const char *prog = "mem-bfs";
    int size = bench_size(argc, argv, prog);
    int n = size == SIZE_SMALL ? 4096 : 65536;
    int degree = 8;
    long m = (long)n * degree / 2;
    int sources = size == SIZE_SMALL ? 2 : 4;

    int *eu = bench_alloc(sizeof(int) * m, prog);
    int *ev = bench_alloc(sizeof(int) * m, prog);
    int *off = bench_alloc(sizeof(int) * (n + 1), prog);
    int *adj = bench_alloc(sizeof(int) * 2 * m, prog);
    int *fill = bench_alloc(sizeof(int) * n, prog);
    int *queue = bench_alloc(sizeof(int) * n, prog);
    int *level[MAX_SOURCES];
    for (int s = 0; s < sources; s++)
        level[s] = bench_alloc(sizeof(int) * n, prog);

    /* Random edges without self-loops (parallel edges are allowed). */
    rng_seed(0x5eed0003ULL);
    for (long e = 0; e < m; e++) {
        int u = (int)rng_below((uint32_t)n), v;
        do
            v = (int)rng_below((uint32_t)n);
        while (v == u);
        eu[e] = u;
        ev[e] = v;
    }
    /* Adjacency arrays: count degrees, prefix-sum, then place both directions. */
    for (int v = 0; v <= n; v++)
        off[v] = 0;
    for (long e = 0; e < m; e++) {
        off[eu[e] + 1]++;
        off[ev[e] + 1]++;
    }
    for (int v = 0; v < n; v++)
        off[v + 1] += off[v];
    for (int v = 0; v < n; v++)
        fill[v] = off[v];
    for (long e = 0; e < m; e++) {
        adj[fill[eu[e]]++] = ev[e];
        adj[fill[ev[e]]++] = eu[e];
    }

    int src[MAX_SOURCES], reached[MAX_SOURCES];
    for (int s = 0; s < sources; s++)
        src[s] = (int)((long)n * s / sources);

    simpipe_roi(1);
    for (int s = 0; s < sources; s++)
        reached[s] = bfs(n, off, adj, src[s], level[s], queue);
    simpipe_roi(0);

    /* Component sizes by union-find over the edge list. */
    int *parent = fill; /* reused */
    for (int v = 0; v < n; v++)
        parent[v] = v;
    for (long e = 0; e < m; e++) {
        int a = find(parent, eu[e]), b = find(parent, ev[e]);
        if (a != b)
            parent[a] = b;
    }
    /* comp[r]: the size of the component whose union-find root is r. */
    int *comp = queue; /* reused */
    for (int v = 0; v < n; v++)
        comp[v] = 0;
    for (int v = 0; v < n; v++)
        comp[find(parent, v)]++;
    char *has_parent = bench_alloc((size_t)n, prog);

    uint64_t h = CK_INIT;
    for (int s = 0; s < sources; s++) {
        const int *lv = level[s];
        if (lv[src[s]] != 0)
            bench_fail(prog, "the source is not at level 0");
        memset(has_parent, 0, (size_t)n);
        for (long e = 0; e < m; e++) {
            int a = lv[eu[e]], b = lv[ev[e]];
            if ((a < 0) != (b < 0))
                bench_fail(prog, "an edge joins a reached and an unreached vertex");
            if (a < 0)
                continue;
            if (a - b > 1 || b - a > 1)
                bench_fail(prog, "an edge spans more than one level");
            if (a == b - 1)
                has_parent[ev[e]] = 1;
            if (b == a - 1)
                has_parent[eu[e]] = 1;
        }
        int count = 0;
        int64_t level_sum = 0, max_level = 0;
        for (int v = 0; v < n; v++) {
            if (lv[v] < 0)
                continue;
            count++;
            level_sum += lv[v];
            if (lv[v] > max_level)
                max_level = lv[v];
            if (v != src[s] && !has_parent[v])
                bench_fail(prog, "a reached vertex has no neighbour one level closer");
        }
        if (count != reached[s] || count != comp[find(parent, src[s])])
            bench_fail(prog, "the reached count differs from the component size");
        h = ck_add(h, count);
        h = ck_add(h, level_sum);
        h = ck_add(h, max_level);
    }
    printf("%s %s vertices=%d edges=%ld sources=%d reached=%d checksum=%016llx\n", prog, size_names[size], n, m,
           sources, reached[0], (unsigned long long)h);
    return 0;
}

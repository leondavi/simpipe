/* MachSuite md/knn: Lennard-Jones forces in a molecular-dynamics step,
 * from a fixed-size neighbour list.
 * https://github.com/breagen/MachSuite (BSD-3-Clause, see LICENSE)
 *
 * Implemenataion based on:
 * A. Danalis, G. Marin, C. McCurdy, J. S. Meredith, P. C. Roth, K. Spafford, V. Tipparaju, and J. S. Vetter.
 * The scalable heterogeneous computing (shoc) benchmark suite.
 * In Proceedings of the 3rd Workshop on General-Purpose Computation on Graphics Processing Units, 2010.
 *
 * Changes for simpipe (see README.md): the kernel md_kernel() is
 * upstream's, with the atom count turned from a constant into a variable
 * (`small`, the default, is 2744 atoms; `medium` is 64000; 16 neighbours
 * each, as upstream). The harness that read input.data is replaced: the
 * atoms sit on a jittered cubic lattice (spacing 1.5, jitter up to 0.25 in
 * steps of 1/2048) and are numbered in random order, so the neighbour
 * gathers are scattered through memory; each atom's neighbours are 16 of
 * its nearest lattice sites, wrapping around the edges, in a symmetric
 * pattern. The kernel is the region of interest, and the program checks
 * its own result and prints one line that ends in a checksum.
 *
 * Self-check: the neighbour lists are symmetric (j lists i whenever i
 * lists j), so by Newton's third law the forces must sum to zero, up to
 * rounding (1e-9 of the sum of their magnitudes); every force must be
 * finite and every atom must feel one. The program uses only +, -, * and
 * /, and is built with -ffp-contract=off, so the checksum is the same on
 * every ISA.
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bench.h"

#define TYPE double

/* simpipe: the atom count is a variable. */
static int32_t n_atoms;
#define nAtoms n_atoms
#define maxNeighbors  16
// LJ coefficients
#define lj1           1.5
#define lj2           2.0

void md_kernel(TYPE force_x[nAtoms],
               TYPE force_y[nAtoms],
               TYPE force_z[nAtoms],
               TYPE position_x[nAtoms],
               TYPE position_y[nAtoms],
               TYPE position_z[nAtoms],
               int32_t NL[nAtoms*maxNeighbors])
{
    TYPE delx, dely, delz, r2inv;
    TYPE r6inv, potential, force, j_x, j_y, j_z;
    TYPE i_x, i_y, i_z, fx, fy, fz;

    int32_t i, j, jidx;

loop_i : for (i = 0; i < nAtoms; i++){
             i_x = position_x[i];
             i_y = position_y[i];
             i_z = position_z[i];
             fx = 0;
             fy = 0;
             fz = 0;
loop_j : for( j = 0; j < maxNeighbors; j++){
             // Get neighbor
             jidx = NL[i*maxNeighbors + j];
             // Look up x,y,z positions
             j_x = position_x[jidx];
             j_y = position_y[jidx];
             j_z = position_z[jidx];
             // Calc distance
             delx = i_x - j_x;
             dely = i_y - j_y;
             delz = i_z - j_z;
             r2inv = 1.0/( delx*delx + dely*dely + delz*delz );
             // Assume no cutoff and aways account for all nodes in area
             r6inv = r2inv * r2inv * r2inv;
             potential = r6inv*(lj1*r6inv - lj2);
             // Sum changes in force
             force = r2inv*potential;
             fx += delx * force;
             fy += dely * force;
             fz += delz * force;
         }
         //Update forces after all neighbors accounted for.
         force_x[i] = fx;
         force_y[i] = fy;
         force_z[i] = fz;
         //printf("dF=%lf,%lf,%lf\n", fx, fy, fz);
         }
}

/* simpipe: input generation and the self-check. */

/* The 16 neighbour offsets: the 6 faces and 10 of the 12 edges, in pairs
 * of opposites, so that the lists are symmetric. */
static const int offsets[maxNeighbors][3] = {
    {1, 0, 0},  {-1, 0, 0}, {0, 1, 0},  {0, -1, 0}, {0, 0, 1},   {0, 0, -1}, {1, 1, 0},  {-1, -1, 0},
    {1, -1, 0}, {-1, 1, 0}, {1, 0, 1},  {-1, 0, -1}, {1, 0, -1}, {-1, 0, 1}, {0, 1, 1}, {0, -1, -1},
};

static uint64_t bits(double d) {
    uint64_t u;
    memcpy(&u, &d, sizeof u);
    return u;
}

static double jitter(void) { return ((double)rng_below(1024) - 512.0) / 2048.0; }

int main(int argc, char **argv) {
    static const char *const prog = "mach-knn";
    static const int edge_for[] = {14, 40};
    int size = bench_size(argc, argv, prog);
    int edge = edge_for[size];
    n_atoms = edge * edge * edge;

    size_t n = (size_t)n_atoms;
    double *px = bench_alloc(n * sizeof(double), prog), *py = bench_alloc(n * sizeof(double), prog),
           *pz = bench_alloc(n * sizeof(double), prog);
    double *fx = bench_alloc(n * sizeof(double), prog), *fy = bench_alloc(n * sizeof(double), prog),
           *fz = bench_alloc(n * sizeof(double), prog);
    int32_t *NL = bench_alloc(n * maxNeighbors * sizeof(int32_t), prog);
    int32_t *atom_of = bench_alloc(n * sizeof(int32_t), prog);

    /* Lattice site s holds atom atom_of[s], a random permutation. */
    rng_seed(0x6b6e6e);
    for (int32_t s = 0; s < n_atoms; s++)
        atom_of[s] = s;
    for (int32_t s = n_atoms - 1; s > 0; s--) {
        int32_t k = (int32_t)rng_below((uint32_t)s + 1), t = atom_of[s];
        atom_of[s] = atom_of[k];
        atom_of[k] = t;
    }
    for (int x = 0; x < edge; x++)
        for (int y = 0; y < edge; y++)
            for (int z = 0; z < edge; z++) {
                int32_t a = atom_of[(x * edge + y) * edge + z];
                px[a] = 1.5 * x + jitter();
                py[a] = 1.5 * y + jitter();
                pz[a] = 1.5 * z + jitter();
                for (int j = 0; j < maxNeighbors; j++) {
                    int nx = (x + offsets[j][0] + edge) % edge, ny = (y + offsets[j][1] + edge) % edge,
                        nz = (z + offsets[j][2] + edge) % edge;
                    NL[a * maxNeighbors + j] = atom_of[(nx * edge + ny) * edge + nz];
                }
            }

    simpipe_roi(1);
    md_kernel(fx, fy, fz, px, py, pz, NL);
    simpipe_roi(0);

    double sx = 0, sy = 0, sz = 0, mag = 0;
    uint64_t h = CK_INIT;
    for (int32_t i = 0; i < n_atoms; i++) {
        if (!isfinite(fx[i]) || !isfinite(fy[i]) || !isfinite(fz[i]))
            bench_fail(prog, "a force is not finite");
        double m = fabs(fx[i]) + fabs(fy[i]) + fabs(fz[i]);
        if (m == 0)
            bench_fail(prog, "an atom feels no force");
        sx += fx[i];
        sy += fy[i];
        sz += fz[i];
        mag += m;
        h = ck_add(ck_add(ck_add(h, (int64_t)bits(fx[i])), (int64_t)bits(fy[i])), (int64_t)bits(fz[i]));
    }
    if (fabs(sx) + fabs(sy) + fabs(sz) > 1e-9 * mag)
        bench_fail(prog, "the forces do not sum to zero");

    printf("%s %s atoms=%d neighbours=%d checksum=%016llx\n", prog, size_names[size], n_atoms, maxNeighbors,
           (unsigned long long)h);
    return 0;
}

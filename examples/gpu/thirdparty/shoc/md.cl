/*
 * md.cl -- SHOC MD: Lennard-Jones forces of a molecular-dynamics step from a
 * neighbour list. Each work-item gathers its atom's neighbours (uncoalesced
 * reads) and adds the force of those inside the cutoff (divergent branch).
 *
 * From SHOC (The Scalable HeterOgeneous Computing benchmark suite),
 * src/opencl/level1/md/md.cl.
 * Copyright (c) 2011, UT-Battelle, LLC. All rights reserved.
 * Redistributed under the BSD-3-Clause terms in LICENSE (this directory).
 *
 * Changes for simpipe:
 *   - Single precision only: positions and forces are float4 and FPTYPE is
 *     float (SHOC's SINGLE_PRECISION build); the double-precision variants
 *     are removed.
 *   - The parameters are reordered, buffers first.
 *   The computation is unchanged.
 *
 * Parameters: force (f32 buffer, 4 per atom: x, y, z, 0), position (f32
 *   buffer, 4 per atom: x, y, z, unused), neighList (int buffer,
 *   neighCount x inum, neighbour j of atom i at j * inum + i), neighCount
 *   (int), cutsq, lj1, lj2 (float), inum (int: the number of atoms).
 * Launch: 1-D, one work-item per atom (SHOC uses WG 128); the number of
 *   atoms must be a multiple of the WG size.
 */

#define POSVECTYPE float4
#define FORCEVECTYPE float4
#define FPTYPE float

__kernel void compute_lj_force(__global FORCEVECTYPE *force,
                               __global POSVECTYPE *position,
                               __global int* neighList,
                               const int neighCount,
                               const FPTYPE cutsq,
                               const FPTYPE lj1,
                               const FPTYPE lj2,
                               const int inum)
{
    uint idx = get_global_id(0);

    POSVECTYPE ipos = position[idx];
    FORCEVECTYPE f = {0.0f, 0.0f, 0.0f, 0.0f};

    int j = 0;
    while (j < neighCount)
    {
        int jidx = neighList[j*inum + idx];

        // Uncoalesced read
        POSVECTYPE jpos = position[jidx];

        // Calculate distance
        FPTYPE delx = ipos.x - jpos.x;
        FPTYPE dely = ipos.y - jpos.y;
        FPTYPE delz = ipos.z - jpos.z;
        FPTYPE r2inv = delx*delx + dely*dely + delz*delz;

        // If distance is less than cutoff, calculate force
        if (r2inv < cutsq)
        {
            r2inv = 1.0f/r2inv;
            FPTYPE r6inv = r2inv * r2inv * r2inv;
            FPTYPE forceC = r2inv*r6inv*(lj1*r6inv - lj2);

            f.x += delx * forceC;
            f.y += dely * forceC;
            f.z += delz * forceC;
        }
        j++;
    }
    // store the results
    force[idx] = f;
}

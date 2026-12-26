/* The Computer Language Benchmarks Game
 * https://salsa.debian.org/benchmarksgame-team/benchmarksgame/
 *
 * contributed by Christoph Bauer
 *
 * Changes for simpipe (see README.md): the step count comes from an input
 * size (`small`, the default, is the 1000 steps of the published reference
 * output; `medium` is 20000), the integration loop is the region of
 * interest, and the program checks its own result and prints one line that
 * ends in a checksum of the final state. The physics is unchanged.
 *
 * Self-check: the total momentum, zero after offset_momentum(), must stay
 * zero to rounding, the energy must drift by less than 1e-4 of its
 * magnitude, and for 1000 steps the energies must print as the published
 * -0.169075164 and -0.169087605. The program uses only +, -, *, / and sqrt,
 * all correctly rounded in IEEE 754, and is built with -ffp-contract=off,
 * so the checksum is the same on every ISA.
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bench.h"

#define pi 3.141592653589793
#define solar_mass (4 * pi * pi)
#define days_per_year 365.24

struct planet {
  double x, y, z;
  double vx, vy, vz;
  double mass;
};

void advance(int nbodies, struct planet * bodies, double dt)
{
  int i, j;

  for (i = 0; i < nbodies; i++) {
    struct planet * b = &(bodies[i]);
    for (j = i + 1; j < nbodies; j++) {
      struct planet * b2 = &(bodies[j]);
      double dx = b->x - b2->x;
      double dy = b->y - b2->y;
      double dz = b->z - b2->z;
      double distance = sqrt(dx * dx + dy * dy + dz * dz);
      double mag = dt / (distance * distance * distance);
      b->vx -= dx * b2->mass * mag;
      b->vy -= dy * b2->mass * mag;
      b->vz -= dz * b2->mass * mag;
      b2->vx += dx * b->mass * mag;
      b2->vy += dy * b->mass * mag;
      b2->vz += dz * b->mass * mag;
    }
  }
  for (i = 0; i < nbodies; i++) {
    struct planet * b = &(bodies[i]);
    b->x += dt * b->vx;
    b->y += dt * b->vy;
    b->z += dt * b->vz;
  }
}

double energy(int nbodies, struct planet * bodies)
{
  double e;
  int i, j;

  e = 0.0;
  for (i = 0; i < nbodies; i++) {
    struct planet * b = &(bodies[i]);
    e += 0.5 * b->mass * (b->vx * b->vx + b->vy * b->vy + b->vz * b->vz);
    for (j = i + 1; j < nbodies; j++) {
      struct planet * b2 = &(bodies[j]);
      double dx = b->x - b2->x;
      double dy = b->y - b2->y;
      double dz = b->z - b2->z;
      double distance = sqrt(dx * dx + dy * dy + dz * dz);
      e -= (b->mass * b2->mass) / distance;
    }
  }
  return e;
}

void offset_momentum(int nbodies, struct planet * bodies)
{
  double px = 0.0, py = 0.0, pz = 0.0;
  int i;
  for (i = 0; i < nbodies; i++) {
    px += bodies[i].vx * bodies[i].mass;
    py += bodies[i].vy * bodies[i].mass;
    pz += bodies[i].vz * bodies[i].mass;
  }
  bodies[0].vx = - px / solar_mass;
  bodies[0].vy = - py / solar_mass;
  bodies[0].vz = - pz / solar_mass;
}

#define NBODIES 5
struct planet bodies[NBODIES] = {
  {                               /* sun */
    0, 0, 0, 0, 0, 0, solar_mass
  },
  {                               /* jupiter */
    4.84143144246472090e+00,
    -1.16032004402742839e+00,
    -1.03622044471123109e-01,
    1.66007664274403694e-03 * days_per_year,
    7.69901118419740425e-03 * days_per_year,
    -6.90460016972063023e-05 * days_per_year,
    9.54791938424326609e-04 * solar_mass
  },
  {                               /* saturn */
    8.34336671824457987e+00,
    4.12479856412430479e+00,
    -4.03523417114321381e-01,
    -2.76742510726862411e-03 * days_per_year,
    4.99852801234917238e-03 * days_per_year,
    2.30417297573763929e-05 * days_per_year,
    2.85885980666130812e-04 * solar_mass
  },
  {                               /* uranus */
    1.28943695621391310e+01,
    -1.51111514016986312e+01,
    -2.23307578892655734e-01,
    2.96460137564761618e-03 * days_per_year,
    2.37847173959480950e-03 * days_per_year,
    -2.96589568540237556e-05 * days_per_year,
    4.36624404335156298e-05 * solar_mass
  },
  {                               /* neptune */
    1.53796971148509165e+01,
    -2.59193146099879641e+01,
    1.79258772950371181e-01,
    2.68067772490389322e-03 * days_per_year,
    1.62824170038242295e-03 * days_per_year,
    -9.51592254519715870e-05 * days_per_year,
    5.15138902046611451e-05 * solar_mass
  }
};

/* simpipe: the checks and the result line. */

static uint64_t bits(double d) {
  uint64_t u;
  memcpy(&u, &d, sizeof u);
  return u;
}

static double momentum(int axis) {
  double p = 0.0;
  for (int i = 0; i < NBODIES; i++)
    p += (axis == 0 ? bodies[i].vx : axis == 1 ? bodies[i].vy : bodies[i].vz) * bodies[i].mass;
  return p;
}

int main(int argc, char ** argv)
{
  static const char *const prog = "bg-nbody";
  static const int steps_for[] = {1000, 20000};
  int size = bench_size(argc, argv, prog);
  int n = steps_for[size];
  int i;
  char e0s[32], e1s[32];

  offset_momentum(NBODIES, bodies);
  double e0 = energy(NBODIES, bodies);
  simpipe_roi(1);
  for (i = 1; i <= n; i++)
    advance(NBODIES, bodies, 0.01);
  simpipe_roi(0);
  double e1 = energy(NBODIES, bodies);

  snprintf(e0s, sizeof e0s, "%.9f", e0);
  snprintf(e1s, sizeof e1s, "%.9f", e1);
  for (int axis = 0; axis < 3; axis++)
    if (fabs(momentum(axis)) > 1e-12)
      bench_fail(prog, "total momentum is not conserved");
  if (fabs(e1 - e0) > 1e-4 * fabs(e0))
    bench_fail(prog, "energy drifted");
  if (n == 1000 && (strcmp(e0s, "-0.169075164") != 0 || strcmp(e1s, "-0.169087605") != 0))
    bench_fail(prog, "energies differ from the published reference output");

  uint64_t h = CK_INIT;
  h = ck_add(h, (int64_t)bits(e0));
  h = ck_add(h, (int64_t)bits(e1));
  for (i = 0; i < NBODIES; i++) {
    const struct planet *b = &bodies[i];
    const double v[6] = {b->x, b->y, b->z, b->vx, b->vy, b->vz};
    for (int k = 0; k < 6; k++)
      h = ck_add(h, (int64_t)bits(v[k]));
  }
  printf("%s %s steps=%d energy=%s,%s checksum=%016llx\n", prog, size_names[size], n, e0s, e1s,
         (unsigned long long)h);
  return 0;
}

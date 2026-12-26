/* The Computer Language Benchmarks Game
 * https://salsa.debian.org/benchmarksgame-team/benchmarksgame/
 *
 * Contributed by Sebastien Loisel
 *
 * Changes for simpipe (see README.md): N comes from an input size
 * (`small`, the default, is N = 64; `medium` is N = 200; the published
 * reference output is for N = 100, accepted as a number), the vectors are
 * static arrays instead of variable-length arrays on the stack, the power
 * iteration is the region of interest, and the program checks its own
 * result and prints one line that ends in a checksum. The arithmetic is
 * unchanged.
 *
 * Self-check: the result is the square root of a Rayleigh quotient of
 * A^T A, so it is a lower bound of the spectral norm of A and must lie
 * between the norm of the leading 1 x 1 block (1, the largest entry) and
 * the Frobenius norm of A, computed directly; for N = 100 it must print as
 * the published 1.274219991. The program uses only +, *, / and sqrt, and
 * is built with -ffp-contract=off, so the checksum is the same on every ISA.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "bench.h"

#define MAX_N 1000

double eval_A(int i, int j) { return 1.0/((i+j)*(i+j+1)/2+i+1); }

void eval_A_times_u(int N, const double u[], double Au[])
{
  int i,j;
  for(i=0;i<N;i++)
    {
      Au[i]=0;
      for(j=0;j<N;j++) Au[i]+=eval_A(i,j)*u[j];
    }
}

void eval_At_times_u(int N, const double u[], double Au[])
{
  int i,j;
  for(i=0;i<N;i++)
    {
      Au[i]=0;
      for(j=0;j<N;j++) Au[i]+=eval_A(j,i)*u[j];
    }
}

static double tmp[MAX_N];

void eval_AtA_times_u(int N, const double u[], double AtAu[])
{ eval_A_times_u(N,u,tmp); eval_At_times_u(N,tmp,AtAu); }

static double u[MAX_N], v[MAX_N];

int main(int argc, char *argv[])
{
  static const char *const prog = "bg-spectralnorm";
  static const int n_for[] = {64, 200};
  const char *label = "custom";
  int i, N;
  double vBv, vv;

  if (argc >= 2 && argv[1][0] >= '1' && argv[1][0] <= '9') {
    N = atoi(argv[1]);
    if (N < 1 || N > MAX_N) {
      fprintf(stderr, "usage: %s [small|medium|N<=%d]\n", prog, MAX_N);
      return 2;
    }
  } else {
    int size = bench_size(argc, argv, prog);
    N = n_for[size];
    label = size_names[size];
  }

  for(i=0;i<N;i++) u[i]=1;
  simpipe_roi(1);
  for(i=0;i<10;i++)
    {
      eval_AtA_times_u(N,u,v);
      eval_AtA_times_u(N,v,u);
    }
  simpipe_roi(0);
  vBv=vv=0;
  for(i=0;i<N;i++) { vBv+=u[i]*v[i]; vv+=v[i]*v[i]; }
  double norm = sqrt(vBv/vv);

  double frob = 0;
  for (i = 0; i < N; i++)
    for (int j = 0; j < N; j++)
      frob += eval_A(i, j) * eval_A(i, j);
  frob = sqrt(frob);
  char ns[32];
  snprintf(ns, sizeof ns, "%0.9f", norm);
  if (!(norm >= 1.0 && norm <= frob))
    bench_fail(prog, "the norm estimate is outside its bounds");
  if (N == 100 && strcmp(ns, "1.274219991") != 0)
    bench_fail(prog, "the result differs from the published reference output");

  uint64_t h = CK_INIT, b;
  memcpy(&b, &norm, sizeof b);
  h = ck_add(h, (int64_t)b);
  for (i = 0; i < N; i++) {
    memcpy(&b, &u[i], sizeof b);
    h = ck_add(h, (int64_t)b);
  }
  printf("%s %s n=%d norm=%s checksum=%016llx\n", prog, label, N, ns, (unsigned long long)h);
  return 0;
}

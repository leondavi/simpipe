/* MachSuite viterbi/viterbi: the most likely state sequence of a hidden
 * Markov model.
 * https://github.com/breagen/MachSuite (BSD-3-Clause, see LICENSE)
 *
 * Based on:
 * Lawrence Rabiner. "A Tutorial on Hidden Markov Models and Selected
 * Applications in Speech Recognition." Proc. IEEE, v77, #2. 1989.
 *
 * Changes for simpipe (see README.md): the kernel viterbi() is upstream's,
 * with the model sizes turned from constants into variables (`small`, the
 * default, is 64 states, 64 tokens and 32 observations; `medium` is 128
 * states, 64 tokens and 96 observations) and the likelihood table moved
 * from the stack to a static array. The harness that read input.data is
 * replaced: the model and the observations are generated in memory, the
 * kernel is the region of interest, and the program checks its own result
 * and prints one line that ends in a checksum.
 *
 * Self-check: all probabilities are stored as -log values that are
 * multiples of 1/64, so every sum in the kernel is exact. The dynamic
 * program is run again in 64-bit integers (the values times 64) and must
 * reach the same minimum, and the cost of the returned path (initial,
 * transition and emission terms along it) must equal that minimum.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bench.h"

#define TYPE double
typedef uint8_t tok_t;
typedef TYPE prob_t;
typedef uint8_t state_t;
typedef int32_t step_t;

/* simpipe: the sizes are variables (at most 255 states). */
static int n_states, n_obs, n_tokens;
#define N_STATES n_states
#define N_OBS n_obs
#define N_TOKENS n_tokens
#define MAX_STATES 128
#define MAX_OBS 96

static prob_t llike[MAX_OBS][MAX_STATES];

int viterbi( tok_t obs[N_OBS], prob_t init[N_STATES], prob_t transition[N_STATES*N_STATES], prob_t emission[N_STATES*N_TOKENS], state_t path[N_OBS] )
{
  step_t t;
  state_t prev, curr;
  prob_t min_p, p;
  state_t min_s, s;
  // All probabilities are in -log space. (i.e.: P(x) => -log(P(x)) )

  // Initialize with first observation and initial probabilities
  L_init: for( s=0; s<N_STATES; s++ ) {
    llike[0][s] = init[s] + emission[s*N_TOKENS+obs[0]];
  }

  // Iteratively compute the probabilities over time
  L_timestep: for( t=1; t<N_OBS; t++ ) {
    L_curr_state: for( curr=0; curr<N_STATES; curr++ ) {
      // Compute likelihood HMM is in current state and where it came from.
      prev = 0;
      min_p = llike[t-1][prev] +
              transition[prev*N_STATES+curr] +
              emission[curr*N_TOKENS+obs[t]];
      L_prev_state: for( prev=1; prev<N_STATES; prev++ ) {
        p = llike[t-1][prev] +
            transition[prev*N_STATES+curr] +
            emission[curr*N_TOKENS+obs[t]];
        if( p<min_p ) {
          min_p = p;
        }
      }
      llike[t][curr] = min_p;
    }
  }

  // Identify end state
  min_s = 0;
  min_p = llike[N_OBS-1][min_s];
  L_end: for( s=1; s<N_STATES; s++ ) {
    p = llike[N_OBS-1][s];
    if( p<min_p ) {
      min_p = p;
      min_s = s;
    }
  }
  path[N_OBS-1] = min_s;

  // Backtrack to recover full path
  L_backtrack: for( t=N_OBS-2; t>=0; t-- ) {
    min_s = 0;
    min_p = llike[t][min_s] + transition[min_s*N_STATES+path[t+1]];
    L_state: for( s=1; s<N_STATES; s++ ) {
      p = llike[t][s] + transition[s*N_STATES+path[t+1]];
      if( p<min_p ) {
        min_p = p;
        min_s = s;
      }
    }
    path[t] = min_s;
  }

  return 0;
}

/* simpipe: model generation and the self-check. */

static prob_t init[MAX_STATES], transition[MAX_STATES * MAX_STATES], emission[MAX_STATES * 64];
static int64_t iinit[MAX_STATES], itransition[MAX_STATES * MAX_STATES], iemission[MAX_STATES * 64];
static int64_t ilike[2][MAX_STATES];
static tok_t obs[MAX_OBS];
static state_t path[MAX_OBS];

/* A -log probability times 64, in [0, 1024): 1023 minus the larger of two
 * draws, so small costs (likely events) are more common than large ones. */
static int64_t cost(void) {
    uint32_t a = rng_below(1024), b = rng_below(1024);
    return 1023 - (int64_t)(a < b ? b : a);
}

int main(int argc, char **argv) {
    static const char *const prog = "mach-viterbi";
    static const int states_for[] = {64, 128}, obs_for[] = {32, 96};
    int size = bench_size(argc, argv, prog);
    n_states = states_for[size];
    n_obs = obs_for[size];
    n_tokens = 64;

    rng_seed(0x76697465);
    for (int s = 0; s < n_states; s++) {
        iinit[s] = cost();
        init[s] = iinit[s] / 64.0;
        for (int k = 0; k < n_states; k++) {
            itransition[s * n_states + k] = cost();
            transition[s * n_states + k] = itransition[s * n_states + k] / 64.0;
        }
        for (int k = 0; k < n_tokens; k++) {
            iemission[s * n_tokens + k] = cost();
            emission[s * n_tokens + k] = iemission[s * n_tokens + k] / 64.0;
        }
    }
    for (int t = 0; t < n_obs; t++)
        obs[t] = (tok_t)rng_below((uint32_t)n_tokens);

    simpipe_roi(1);
    viterbi(obs, init, transition, emission, path);
    simpipe_roi(0);

    /* The forward pass in integers. */
    for (int s = 0; s < n_states; s++)
        ilike[0][s] = iinit[s] + iemission[s * n_tokens + obs[0]];
    for (int t = 1; t < n_obs; t++) {
        int64_t *prev = ilike[(t - 1) & 1], *cur = ilike[t & 1];
        for (int c = 0; c < n_states; c++) {
            int64_t best = INT64_MAX;
            for (int p = 0; p < n_states; p++) {
                int64_t v = prev[p] + itransition[p * n_states + c];
                if (v < best)
                    best = v;
            }
            cur[c] = best + iemission[c * n_tokens + obs[t]];
        }
    }
    int64_t best = INT64_MAX;
    for (int s = 0; s < n_states; s++)
        if (ilike[(n_obs - 1) & 1][s] < best)
            best = ilike[(n_obs - 1) & 1][s];
    if (llike[n_obs - 1][path[n_obs - 1]] * 64.0 != (double)best)
        bench_fail(prog, "the most likely path's likelihood differs from the integer recomputation");

    int64_t path_cost = iinit[path[0]] + iemission[path[0] * n_tokens + obs[0]];
    uint64_t h = ck_add(CK_INIT, best);
    for (int t = 1; t < n_obs; t++)
        path_cost += itransition[path[t - 1] * n_states + path[t]] + iemission[path[t] * n_tokens + obs[t]];
    for (int t = 0; t < n_obs; t++)
        h = ck_add(h, path[t]);
    if (path_cost != best)
        bench_fail(prog, "the returned path does not have the minimum cost");

    printf("%s %s states=%d observations=%d cost=%lld/64 checksum=%016llx\n", prog, size_names[size], n_states, n_obs,
           (long long)best, (unsigned long long)h);
    return 0;
}

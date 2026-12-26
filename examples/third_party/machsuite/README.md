# MachSuite: five kernels

Five kernels from [MachSuite](https://github.com/breagen/MachSuite), a
benchmark suite for accelerator design and customized architectures (Reagen
et al., IISWC 2014), adapted to run as short, self-checking simulations.
They are built into `../../bin/{riscv,x86}/mach-*` by
[`../build.sh`](../build.sh).

- Source: <https://github.com/breagen/MachSuite>, commit
  `6236e593012cb86b0d2f08d9fb9ba0411ff989b4` (2016-10-04).
- License: BSD-3-Clause, [`LICENSE`](LICENSE) (upstream's license file,
  unchanged): "Copyright (c) 2014-2015, the President and Fellows of Harvard
  College. All rights reserved." `md/knn` also carries "Copyright (c) 2011,
  UT-Battelle, LLC" under the same terms; both texts are in `LICENSE`.

| Program | Upstream kernel | What it does |
|---|---|---|
| `mach-nw` | `nw/nw/nw.c` | Needleman-Wunsch global alignment of two DNA sequences: a dynamic-programming table, then a traceback |
| `mach-kmp` | `kmp/kmp/kmp.c` | Knuth-Morris-Pratt string search: a failure table, then one pass over the text |
| `mach-viterbi` | `viterbi/viterbi/viterbi.c` | Viterbi decoding: the most likely state sequence of a hidden Markov model, in -log probabilities |
| `mach-radix` | `sort/radix/sort.c` | Radix sort, two bits per pass, with block histograms and a three-step prefix scan |
| `mach-knn` | `md/knn/md.c` | Lennard-Jones forces of a molecular-dynamics step, from a 16-entry neighbour list per atom |

## Changes for simpipe

The kernel functions are upstream's; each file's header comment lists its own
changes:

- Sizes that upstream fixes with macros (`ALEN`, `STRING_SIZE`, `N_OBS`,
  `SIZE`, `nAtoms`, ...) are variables, set from an input size, `small` (the
  default, under 4 million instructions) or `medium`. The macros still
  exist and now name those variables, so the kernels read as upstream.
- The harness that read `input.data` and compared with `check.data` is
  replaced: the inputs are generated in memory from a fixed seed, and each
  program checks its own result with an independent recomputation or an
  invariant, prints one line that ends in a 64-bit checksum and exits with 0
  when the check passed, 1 when it failed and 2 on a usage error, like the
  memory benchmarks in [`../../benchmarks`](../../benchmarks) (it uses their
  `bench.h`).
- The kernel is the region of interest, between `simpipe_roi(1)` and
  `simpipe_roi(0)` ([`../simpipe_roi.h`](../simpipe_roi.h)).
- `mach-kmp`: the fallback steps use the textbook failure links
  (`kmpNext[k-1]`, `kmpNext[q-1]`); upstream reads `kmpNext[q]`, which is
  only correct for patterns without borders, such as its own `"bull"`.
- `mach-radix`: the bucket array has one spare element, because `hist()`
  increments the element one past the end for the last block (upstream
  writes past its array there; the value is never read).
- `mach-viterbi`: the likelihood table is a static array instead of a local
  one.
- The HLS loop labels are kept (built with `-Wno-unused-label`).

`mach-viterbi` uses -log probabilities that are multiples of 1/64, so its
sums are exact; `mach-knn` uses only `+`, `-`, `*` and `/`. Both are built
with `-ffp-contract=off`, so every checksum is the same on RISC-V, on x86-64
and in a native build.

# The Computer Language Benchmarks Game: six C programs

Six C programs from [The Computer Language Benchmarks Game](https://benchmarksgame-team.pages.debian.net/benchmarksgame/),
adapted to run as short, self-checking simulations. They are built into
`../../bin/{riscv,x86}/bg-*` by [`../build.sh`](../build.sh).

- Source: <https://salsa.debian.org/benchmarksgame-team/benchmarksgame>,
  commit `40296663ed350d5fe4a6ab5e367bab61cb77c219` (2025-03-07), file
  `public/download/benchmarksgame-sourcecode.zip`.
- License: revised BSD (3-clause), [`LICENSE`](LICENSE), from `LICENSE.md` at
  the same commit: "Copyright © 2004-2008 Brent Fulgham, 2005-2024 Isaac
  Gouy. All rights reserved." Each source file keeps its contributor credits.

| Program | Upstream file | Contributors | What it does |
|---|---|---|---|
| `bg-nbody` | `nbody/nbody.gcc` | Christoph Bauer | Integrates the orbits of the Sun and the four giant planets (doubles, `sqrt`) |
| `bg-spectralnorm` | `spectralnorm/spectralnorm.gcc-8.gcc` | Sebastien Loisel | Power iteration for the spectral norm of an infinite matrix (doubles, divides) |
| `bg-fannkuch` | `fannkuchredux/fannkuchredux.gcc` | Joseph Piché, from Java by Oleg Mazurov and Isaac Gouy | Flips every permutation of n items "like pancakes" (integer, branchy) |
| `bg-binarytrees` | `binarytrees/binarytrees.gcc` | Kevin Carson | Builds, checks and frees many perfect binary trees (malloc and free, recursion) |
| `bg-fasta` | `fasta/fasta.gcc` | Paul Hsieh | Generates DNA sequences: a repeated string and two weighted random alphabets |
| `bg-mandelbrot` | `mandelbrot/mandelbrot.gcc` | Paolo Bonzini, Jason Garrett-Glaser, Eckehard Berns, Ryan Henszey, Samy Al Bahra | Mandelbrot-set bitmap, rows handed to pthreads workers by an atomic counter |

## Changes for simpipe

The kernels keep their upstream code. The changes are all around them, and
each file's header comment lists its own changes:

- The problem size comes from an input size, `small` (the default, under 4
  million instructions) or `medium`, instead of a number on the command line.
  Where the published reference output fits a size, that size uses it
  (`bg-nbody`, `bg-fannkuch` and `bg-fasta` small, `bg-binarytrees` and
  `bg-mandelbrot` medium).
- The kernel is the region of interest, between `simpipe_roi(1)` and
  `simpipe_roi(0)` ([`../simpipe_roi.h`](../simpipe_roi.h)).
- Each program checks its own result, prints one line that ends in a 64-bit
  checksum and exits with 0 when the check passed, 1 when it failed and 2 on
  a usage error, like the memory benchmarks in
  [`../../benchmarks`](../../benchmarks) (it uses their `bench.h`). The checks
  are independent recomputations or invariants, plus the published reference
  output where one applies.
- Output that upstream writes to standard output (the FASTA text, the PBM
  image) stays in memory and is hashed; `bg-fasta small print` also writes
  the text.
- `bg-mandelbrot` compares its two-lane vectors with the generic vector
  extension instead of the x86 builtins `cmplepd` and `movmskpd`, so it
  builds for RISC-V. It takes the worker count as its second argument
  (default: the processors online, one per core in a `--multithreaded` run)
  and runs in the main thread when there is one worker.
- `bg-binarytrees` computes `pow(2, k)` as a shift and drops `<malloc.h>`;
  `bg-spectralnorm` keeps its vectors in static arrays instead of on the
  stack.

The programs use only `+`, `-`, `*`, `/` and `sqrt` on doubles, which IEEE 754
rounds exactly, and are built with `-ffp-contract=off`, so the checksums are
the same on RISC-V, on x86-64 and in a native build.

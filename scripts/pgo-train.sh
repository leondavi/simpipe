#!/usr/bin/env bash
# The fixed training set of the profile-guided (PGO) release builds: runs an
# instrumented `simpipe` over the engine's main paths, so that its profile
# describes typical use. scripts/pgo.sh runs it; the release packaging uses
# the same list, so the builds are reproducible.
#
#   scripts/pgo-train.sh path/to/instrumented/simpipe
#
# Every run is bounded (--max-insts, --max-cycles or a small input) and the
# whole set takes about a minute with an instrumented build. The runs cover:
# the out-of-order and in-order CPU models on both ISAs, statistical
# sampling and warm-up, multicore runs with coherence and an interconnect,
# GPU kernels (SIMT, a launch plan, the execution models) and functional
# execution (single and multithreaded).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${1:?usage: scripts/pgo-train.sh path/to/instrumented/simpipe}"
RV="$ROOT/examples/bin/riscv"
X86="$ROOT/examples/bin/x86"
GPU="$ROOT/examples/gpu"
[ -x "$BIN" ] || { echo "pgo-train: no executable at $BIN" >&2; exit 1; }

V="--buffer f32:262144:iota --buffer f32:262144:ones --buffer f32:262144:zero --scalar 262144 --show 0"
M="--grid 8,8 --block 16,16 --buffer f32:16384:rand --buffer f32:16384:rand --buffer f32:16384:zero --scalar 128 --show 0"
RUNS=(
  # CPU models, both ISAs.
  "run -q -p ooo-medium --max-insts 30000000 $RV/coremark"
  "run -q -p inorder-scalar --max-insts 20000000 $RV/coremark"
  "run -q -p ooo-large --max-insts 15000000 $RV/coremark"
  "run -q -p inorder-dual --max-insts 5000000 $RV/embench-wikisort"
  "run -q -p simpipe-mt --max-insts 5000000 $RV/embench-crc32"
  "run -q -p ooo-small --max-insts 5000000 $RV/mem-chase"
  "run -q -p ooo-medium --max-insts 10000000 $X86/coremark"
  "run -q -p ooo-medium --max-insts 3000000 $RV/mach-viterbi"
  # Warm-up and statistical sampling.
  "run -q -p ooo-medium --warmup 2000000 --max-insts 3000000 $RV/embench-picojpeg"
  "run -q -p ooo-medium --sample 2000:40000 $RV/embench-crc32"
  # Multicore: threads, coherence, an interconnect.
  "run -q -s cores=4 --multithreaded --max-insts 30000000 $RV/mt-psum -- 4 262144"
  "run -q -s cores=8 --multithreaded --max-insts 20000000 $RV/par-stream -- 8 65536 1"
  "run -q -c server-16c-mesh --multithreaded --max-insts 10000000 $RV/par-matmul -- 16 32"
  # GPU kernels.
  "gpu $GPU/vector_add.simt -p research-medium -t 1 --grid 1024 --block 256 $V"
  "gpu $GPU/matmul_tiled.simt -p research-large -t 1 -s max_cycles=20000000 $M"
  "gpu $GPU/matmul_naive.simt -p edu-small -s max_cycles=20000000 $M"
  "gpu $GPU/matmul_tiled.simt -p research-medium -s exec_model=its -s max_cycles=20000000 $M"
  "gpu --plan $GPU/plans/tp-hotspot.toml -t 1"
  # Functional execution.
  "exec --max-insts 20000000 $RV/mem-chase -- 16384 10"
  "exec --max-insts 20000000 $RV/bg-binarytrees -- small"
  "exec --multithreaded --max-insts 10000000 $RV/par-histogram -- 4"
)

failed=0
for r in "${RUNS[@]}"; do
  # shellcheck disable=SC2086 # the arguments are split on purpose
  if "$BIN" $r >/dev/null 2>&1; then
    echo "pgo-train: ok   $r"
  else
    echo "pgo-train: FAIL $r" >&2
    failed=$((failed + 1))
  fi
done
if [ "$failed" -ne 0 ]; then
  echo "pgo-train: $failed of ${#RUNS[@]} training runs failed" >&2
  exit 1
fi

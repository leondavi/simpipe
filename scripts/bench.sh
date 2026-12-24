#!/usr/bin/env bash
# Simulation speed benchmark: prints host time and simulation rate for a
# fixed set of workloads, so speed can be tracked across versions.
#
#   scripts/bench.sh [path/to/simpipe] [repeats]
#
# CPU rows report simulated kilo-instructions per host second (KIPS; MIPS for
# the functional `exec` row), GPU rows thousands of Sub-Group (SG) instructions per
# second. Each row is the best of `repeats` runs (default 3).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${1:-$ROOT/target/release/simpipe}"
REPEATS="${2:-3}"
RV="$ROOT/examples/bin/riscv"
X86="$ROOT/examples/bin/x86"
GPU="$ROOT/examples/gpu"
[ -x "$BIN" ] || { echo "simpipe binary not found: $BIN (cargo build --release)" >&2; exit 1; }

now() { perl -MTime::HiRes=time -e 'printf "%.6f\n", time'; }

# name | metric (cpu|exec|gpu) | arguments
WORKLOADS=(
  "coremark rv64 ooo-medium|cpu|run $RV/coremark -p ooo-medium -q"
  "coremark rv64 ooo-large|cpu|run $RV/coremark -p ooo-large -q"
  "coremark rv64 inorder-dual|cpu|run $RV/coremark -p inorder-dual -q"
  "coremark rv64 simpipe-mt|cpu|run $RV/coremark -p simpipe-mt -q"
  "coremark x86-64 ooo-medium|cpu|run $X86/coremark -p ooo-medium -q"
  "wikisort rv64 ooo-medium|cpu|run $RV/embench-wikisort -p ooo-medium -q"
  "mlp.s ooo-medium|cpu|run $ROOT/examples/riscv/mlp.s -p ooo-medium -q"
  "pointer_chase.s ooo-medium|cpu|run $ROOT/examples/riscv/pointer_chase.s -p ooo-medium -q"
  "coremark rv64 4 cores ooo-medium|cpu|run $RV/coremark -p ooo-medium -q -s cores=4"
  "coremark rv64 warmup 2M|cpu|run $RV/coremark -p ooo-medium -q --warmup 2000000"
  "coremark rv64 functional|exec|exec $RV/coremark"
  "matmul_tiled research-large|gpu|gpu $GPU/matmul_tiled.simt -p research-large --grid 16,16 --block 16,16 --buffer f32:65536:rand --buffer f32:65536:rand --buffer f32:65536:zero --scalar 256"
  "matmul_naive research-medium|gpu|gpu $GPU/matmul_naive.simt -p research-medium --grid 16,16 --block 16,16 --buffer f32:65536:rand --buffer f32:65536:rand --buffer f32:65536:zero --scalar 256"
  "vector_add 1M edu-small|gpu|gpu $GPU/vector_add.simt -p edu-small --grid 4096 --block 256 --buffer f32:1048576:iota --buffer f32:1048576:ones --buffer f32:1048576:zero --scalar 1048576"
)

printf "%-36s %10s %12s\n" "workload" "seconds" "rate"
for w in "${WORKLOADS[@]}"; do
  IFS='|' read -r name metric args <<<"$w"
  best=""
  out=""
  for _ in $(seq "$REPEATS"); do
    t0=$(now)
    # shellcheck disable=SC2086
    o=$("$BIN" $args 2>&1 || true)
    t1=$(now)
    dt=$(perl -e "printf '%.3f', $t1 - $t0")
    if [ -z "$best" ] || perl -e "exit !($dt < $best)"; then best=$dt; out=$o; fi
  done
  case $metric in
    cpu) insts=$(grep -o 'insts=[0-9]*' <<<"$out" | head -1 | cut -d= -f2); rate=$(perl -e "printf '%.0f KIPS', ${insts:-0} / $best / 1000") ;;
    exec) rate=$(grep -o '([0-9.]* MIPS)' <<<"$out" | tr -d '()') ;;
    gpu) wi=$(grep -oE '(SG|warp)-insts [0-9]*' <<<"$out" | head -1 | awk '{print $2}'); rate=$(perl -e "printf '%.0f kSGI/s', ${wi:-0} / $best / 1000") ;;
  esac
  printf "%-36s %10s %12s\n" "$name" "$best" "$rate"
done

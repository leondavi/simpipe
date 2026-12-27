#!/usr/bin/env bash
# Profile-guided optimization (PGO) of the simpipe release builds.
#
#   scripts/pgo.sh profile [--target TRIPLE]   instrumented build + training
#                                              -> target/pgo/simpipe.profdata
#   scripts/pgo.sh build   [--target TRIPLE]   profile, then the optimized
#                                              release build of the CLI and app
#   scripts/pgo.sh flags                       the RUSTFLAGS that apply the profile
#
# The profile comes from an instrumented `simpipe` (-Cprofile-generate) run
# over the fixed training set in scripts/pgo-train.sh, merged with the
# llvm-profdata of rustup's llvm-tools component (it matches rustc's LLVM;
# `rustup component add llvm-tools` installs it). The optimized build is an
# ordinary `cargo build --release` with `-Cprofile-use`: the results of every
# simulation are identical, only the host code is laid out and inlined from
# the profile. The instrumented build goes to target/pgo/gen, so it does not
# replace the normal release build.
#
# Without --target the profile is made for the host. A profile is reused by
# builds for another target of the same code (the macOS packaging trains on
# Apple silicon); functions whose code differs there are left unoptimized,
# never miscompiled.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/target}"
PGO="$TARGET_DIR/pgo"
PROFDATA="$PGO/simpipe.profdata"

cmd="${1:-}"
shift || true
target=""
while [ $# -gt 0 ]; do
  case "$1" in
    --target) target="$2"; shift 2 ;;
    *) echo "pgo.sh: unknown argument $1" >&2; exit 2 ;;
  esac
done

# A path rustc accepts on every host (C:/... on Windows).
native_path() {
  if command -v cygpath >/dev/null 2>&1; then cygpath -m "$1"; else printf '%s\n' "$1"; fi
}

llvm_profdata() {
  local host sysroot exe
  host="$(rustc -vV | sed -n 's/^host: //p')"
  sysroot="$(rustc --print sysroot)"
  for exe in llvm-profdata llvm-profdata.exe; do
    if [ -x "$sysroot/lib/rustlib/$host/bin/$exe" ]; then
      echo "$sysroot/lib/rustlib/$host/bin/$exe"
      return
    fi
  done
  echo "pgo.sh: llvm-profdata not found; install it with: rustup component add llvm-tools" >&2
  return 1
}

profile() {
  local profdata_tool raw exe triple_args=()
  profdata_tool="$(llvm_profdata)"
  raw="$PGO/raw"
  rm -rf "$raw" "$PROFDATA"
  mkdir -p "$raw"
  [ -n "$target" ] && triple_args=(--target "$target")
  echo "pgo.sh: instrumented build"
  CARGO_TARGET_DIR="$PGO/gen" RUSTFLAGS="-Cprofile-generate=$(native_path "$raw")" \
    cargo build --release --locked -p simpipe-cli ${triple_args[@]+"${triple_args[@]}"}
  exe="$PGO/gen/${target:+$target/}release/simpipe"
  [ -x "$exe" ] || exe="$exe.exe"
  echo "pgo.sh: training"
  LLVM_PROFILE_FILE="$(native_path "$raw")/simpipe-%p-%m.profraw" "$ROOT/scripts/pgo-train.sh" "$exe"
  "$profdata_tool" merge -o "$PROFDATA" "$raw"/*.profraw
  echo "pgo.sh: profile written to $PROFDATA ($(wc -c < "$PROFDATA" | tr -d " ") bytes)"
}

flags() {
  [ -f "$PROFDATA" ] || { echo "pgo.sh: no profile at $PROFDATA (run scripts/pgo.sh profile)" >&2; exit 1; }
  echo "-Cprofile-use=$(native_path "$PROFDATA")"
}

case "$cmd" in
  profile) profile ;;
  flags) flags ;;
  build)
    profile
    triple_args=()
    [ -n "$target" ] && triple_args=(--target "$target")
    RUSTFLAGS="$(flags)" cargo build --release --locked -p simpipe-cli -p simpipe-ui ${triple_args[@]+"${triple_args[@]}"}
    echo "pgo.sh: optimized build in $TARGET_DIR/${target:+$target/}release"
    ;;
  *)
    sed -n '2,9p' "$0" >&2
    exit 2
    ;;
esac

#!/usr/bin/env sh
# Build the RISC-V C examples as static Linux ELF executables (RV64GC).
# Usage: ./build.sh            (uses `zig cc`, or $CC if set)
#   pip install ziglang   gives a self-contained cross compiler: CC="python -m ziglang cc"
set -eu
cd "$(dirname "$0")"
CC="${CC:-zig cc}"
mkdir -p build
for p in hello bench_mix kernels; do
    $CC -target riscv64-linux-musl -static -O2 -o "build/$p" "$p.c" -lm
done
$CC -target riscv64-linux-musl -static -O2 -DSIMPIPE_ROI -o build/kernels_roi kernels.c -lm
echo "built: $(ls build | tr '\n' ' ')"

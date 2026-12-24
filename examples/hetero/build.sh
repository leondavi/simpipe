#!/usr/bin/env sh
# Build the heterogeneous examples as static RISC-V Linux executables
# (RV64GC), like examples/riscv/build.sh, into examples/bin/riscv.
# Usage: ./build.sh            (uses `zig cc`, or $CC if set)
#   pip install ziglang   gives a self-contained cross compiler: CC="python -m ziglang cc"
set -eu
cd "$(dirname "$0")"
CC="${CC:-zig cc}"
$CC -target riscv64-linux-musl -static -O2 -s -o ../bin/riscv/hetero_demo hetero_demo.c
echo "built: ../bin/riscv/hetero_demo"

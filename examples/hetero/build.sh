#!/usr/bin/env sh
# Build the heterogeneous examples as static RISC-V Linux executables
# (RV64GC), like examples/riscv/build.sh, into examples/bin/riscv.
# Usage: ./build.sh            (uses `zig cc`, or $CC if set; zig 0.17.1, see ../requirements-build.txt)
#   pip install -r ../requirements-build.txt   gives the pinned cross compiler: CC="python -m ziglang cc"
set -eu
cd "$(dirname "$0")"
# shellcheck source=../toolchain.sh
. ../toolchain.sh
$CC -target riscv64-linux-musl -static -O2 -s -o ../bin/riscv/hetero_demo hetero_demo.c
echo "built: ../bin/riscv/hetero_demo"

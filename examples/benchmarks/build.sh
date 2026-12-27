#!/usr/bin/env sh
# Build the memory and loop-kernel benchmarks as static Linux executables for
# RISC-V (RV64GC) and x86-64. Results go to ../bin/{riscv,x86}/.
#
#   ./build.sh                     uses `zig cc`; zig 0.17.1, see ../requirements-build.txt
#   CC="python -m ziglang cc" ./build.sh
#
# -ffp-contract=off keeps the compiler from fusing multiplies and adds, so
# both ISAs execute the same floating-point operations; -fno-builtin keeps
# the kernel loops as written instead of turning them into library calls.
set -eu
cd "$(dirname "$0")"
# shellcheck source=../toolchain.sh
. ../toolchain.sh
OUT=../bin

# binary-name:source
PROGRAMS="mem-stream:stream mem-chase:chase mem-spmv:spmv mem-bfs:bfs \
loop-matmul:matmul loop-stencil2d:stencil2d loop-lu:lu loop-trisolv:trisolv"

build() { # isa target
    isa=$1; target=$2
    mkdir -p "$OUT/$isa"
    flags="-target $target -static -O2 -s -fno-pie -no-pie -std=c11 -Wall -Wextra -Werror \
-ffp-contract=off -fno-builtin -I../third_party"
    for p in $PROGRAMS; do
        name=${p%%:*}; src=${p#*:}
        $CC $flags "$src.c" -o "$OUT/$isa/$name"
    done
}

build riscv riscv64-linux-musl
build x86 x86_64-linux-musl
echo "built into $OUT/riscv and $OUT/x86"

#!/usr/bin/env sh
# Build the multithreaded (pthreads) examples as static Linux executables for
# RISC-V (RV64GC) and x86-64, against musl. Results go to ../bin/{riscv,x86}/mt-*
# (the small examples) and ../bin/{riscv,x86}/par-* (the parallel benchmark
# suite). The OpenMP example and the glibc builds come from build_openmp.sh
# (Docker).
#
#   ./build.sh                     uses `zig cc`; zig 0.17.1, see ../requirements-build.txt
#   CC="python -m ziglang cc" ./build.sh
#
# Run one on four cores as a single multithreaded process:
#   simpipe run mt-psum -s cores=4 -s sim.multithreaded=true
set -eu
cd "$(dirname "$0")"
# shellcheck source=../toolchain.sh
. ../toolchain.sh
OUT=../bin
for isa in riscv x86; do
    case $isa in
        riscv) target=riscv64-linux-musl ;;
        x86) target=x86_64-linux-musl ;;
    esac
    mkdir -p "$OUT/$isa"
    for p in psum counter stencil prodcons falseshare pingpong pthreads; do
        $CC -target $target -static -O2 -s -fno-pie -no-pie -pthread -o "$OUT/$isa/mt-$p" "mt_$p.c"
    done
    for p in matmul histogram stencil locks rwlock workqueue stream firsttouch; do
        $CC -target $target -static -O2 -s -fno-pie -no-pie -pthread -o "$OUT/$isa/par-$p" "par_$p.c"
    done
done
echo "built: $(ls $OUT/riscv | grep -E '^(mt|par)-' | tr '\n' ' ')"

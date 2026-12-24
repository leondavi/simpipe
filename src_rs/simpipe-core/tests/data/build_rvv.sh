#!/usr/bin/env sh
# Build the RISC-V vector test programs (static, freestanding RV64 ELF).
# Needs clang 18 or newer with lld; for example in Docker:
#   docker run --rm -v "$PWD":/w -w /w ubuntu:24.04 sh -c \
#     'apt-get update && apt-get install -y clang lld && ./build_rvv.sh'
# Each program is built with the vector extension (auto-vectorized) and
# without it; both builds must print the same output.
set -eu
cd "$(dirname "$0")"
CC="${CC:-clang}"
FLAGS="--target=riscv64-linux-gnu -O3 -ffreestanding -nostdlib -static -mno-relax -fuse-ld=lld -Wl,-e,_start -Wl,--build-id=none"
$CC $FLAGS -march=rv64gcv -o rvv_kernels.riscv64 rvv_kernels.c
$CC $FLAGS -march=rv64gc -fno-vectorize -fno-slp-vectorize -o rvv_kernels_scalar.riscv64 rvv_kernels.c
$CC $FLAGS -march=rv64gcv_zfh_zvfh -o rvv_half.riscv64 rvv_half.c
$CC $FLAGS -march=rv64gc_zfh -fno-vectorize -fno-slp-vectorize -o rvv_half_scalar.riscv64 rvv_half.c
$CC $FLAGS -march=rv64gc_zba_zbb_zbs_zbc_zfh_zicbom_zicboz_zicond -o bitmanip.riscv64 bitmanip.c

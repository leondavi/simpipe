#!/usr/bin/env sh
# Build the RISC-V test programs of tests/elf_programs.rs and
# tests/sampling_accuracy.rs from the examples' C sources (examples/riscv),
# as static, stripped RV64GC Linux ELF files linked with musl (MIT). The output is byte for byte reproducible with the
# same zig version (0.17.1 built the committed files):
#   pip install ziglang && CC="python3 -m ziglang cc" ./build_elf.sh
set -eu
cd "$(dirname "$0")"
CC="${CC:-zig cc}"
for p in hello bench_mix kernels; do
    $CC -target riscv64-linux-musl -static -O2 -s -o "$p.riscv64" "../../../../examples/riscv/$p.c" -lm
done

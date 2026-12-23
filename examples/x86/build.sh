#!/usr/bin/env sh
# Build the x86-64 example programs as static Linux ELF executables.
# Usage: ./build.sh            (uses `zig cc`, or $CC if set)
set -eu
cd "$(dirname "$0")"
CC="${CC:-zig cc}"
mkdir -p build
FREESTANDING="-target x86_64-linux-musl -O2 -static -nostdlib -ffreestanding -fno-stack-protector -fno-pie -no-pie"
for p in fib sort matmul crc; do
    $CC $FREESTANDING -o "build/$p" "$p.c"
done
$CC -target x86_64-linux-musl -O2 -static -o build/hello hello.c
echo "built: $(ls build | tr '\n' ' ')"

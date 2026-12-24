#!/usr/bin/env sh
# Build the bundled open-source benchmarks as static Linux executables for
# RISC-V (RV64GC) and x86-64. Results go to ../bin/{riscv,x86}/.
#
#   ./build.sh                     uses `zig cc` (pip install ziglang)
#   CC="python -m ziglang cc" ./build.sh
#
# Programs: CoreMark (EEMBC), Dhrystone 2.1 (riscv-tests port) and 17 Embench-IoT
# benchmarks. Each prints or returns its self-check result (exit code 0 = pass).
set -eu
cd "$(dirname "$0")"
CC="${CC:-zig cc}"
OUT=../bin
COREMARK_ITERATIONS="${COREMARK_ITERATIONS:-10}"
EMBENCH="aha-mont64 crc32 edn huffbench matmult-int md5sum nettle-aes nettle-sha256 nsichneu picojpeg qrduino sglib-combined slre statemate tarfind ud wikisort"

build() { # isa target
    isa=$1; target=$2
    mkdir -p "$OUT/$isa"
    common="-target $target -static -O2 -s -fno-pie -no-pie"
    # CoreMark (POSIX port). FLAGS_STR is printed in the report. The timer
    # ticks in microseconds (TIMER_RES_DIVIDER=1000) and the report prints
    # fractional seconds (HAS_FLOAT=1), so the short default run reports the
    # simulated time and score of the configuration it ran on.
    $CC $common -Icoremark -Icoremark/posix -DPERFORMANCE_RUN=1 -DITERATIONS=$COREMARK_ITERATIONS \
        -DHAS_FLOAT=1 -DTIMER_RES_DIVIDER=1000 -DSEED_METHOD=SEED_VOLATILE -DFLAGS_STR="\"-O2 static\"" -DUSE_CLOCK=0 \
        coremark/core_list_join.c coremark/core_main.c coremark/core_matrix.c coremark/core_state.c \
        coremark/core_util.c coremark/posix/core_portme.c -o "$OUT/$isa/coremark"
    # Dhrystone 2.1, timed with the simulated clock (SIMPIPE_CLOCK: clock_gettime
    # in nanoseconds; prints fractional microseconds per run and DMIPS).
    $CC $common -Idhrystone -DSIMPIPE_CLOCK -Wno-implicit-int -Wno-implicit-function-declaration -Wno-return-type \
        dhrystone/dhrystone.c dhrystone/dhrystone_main.c -o "$OUT/$isa/dhrystone"
    # Embench-IoT
    for b in $EMBENCH; do
        $CC $common -Iembench/support -Iembench/simpipe -DCPU_MHZ=1 -DWARMUP_HEAT=1 -DGLOBAL_SCALE_FACTOR=1 \
            embench/src/$b/*.c embench/support/main.c embench/support/beebsc.c embench/simpipe/boardsupport.c \
            -lm -o "$OUT/$isa/embench-$b"
    done
}

build riscv riscv64-linux-musl
build x86 x86_64-linux-musl
echo "built into $OUT/riscv and $OUT/x86"

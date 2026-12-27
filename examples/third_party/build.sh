#!/usr/bin/env sh
# Build the bundled open-source benchmarks as static Linux executables for
# RISC-V (RV64GC) and x86-64. Results go to ../bin/{riscv,x86}/.
#
#   ./build.sh                     uses `zig cc`; zig 0.17.1, see ../requirements-build.txt
#   CC="python -m ziglang cc" ./build.sh
#   ./build.sh benchmarksgame machsuite      only the suites named
#
# Suites: coremark (EEMBC CoreMark), dhrystone (Dhrystone 2.1, riscv-tests
# port), embench (17 Embench-IoT benchmarks), benchmarksgame (6 programs from
# the Computer Language Benchmarks Game, bg-*) and machsuite (5 MachSuite
# kernels, mach-*). Each prints or returns its self-check result (exit code
# 0 = pass).
# $CC and the flag lists are split into words on purpose.
# shellcheck disable=SC2086
set -eu
cd "$(dirname "$0")"
# shellcheck source=../toolchain.sh
. ../toolchain.sh
OUT=../bin
COREMARK_ITERATIONS="${COREMARK_ITERATIONS:-10}"
SUITES="${*:-coremark dhrystone embench benchmarksgame machsuite}"
EMBENCH="aha-mont64 crc32 edn huffbench matmult-int md5sum nettle-aes nettle-sha256 nsichneu picojpeg qrduino sglib-combined slre statemate tarfind ud wikisort"
# binary-name:source
BENCHMARKSGAME="bg-nbody:nbody bg-spectralnorm:spectralnorm bg-fannkuch:fannkuchredux bg-binarytrees:binarytrees \
bg-fasta:fasta bg-mandelbrot:mandelbrot"
MACHSUITE="mach-nw:nw mach-kmp:kmp mach-viterbi:viterbi mach-radix:radix mach-knn:knn"

for s in $SUITES; do
    case $s in
        coremark | dhrystone | embench | benchmarksgame | machsuite) ;;
        *) echo "unknown suite: $s" >&2; exit 2 ;;
    esac
done

wants() { # suite
    case " $SUITES " in *" $1 "*) return 0 ;; *) return 1 ;; esac
}

build() { # isa target
    isa=$1; target=$2
    mkdir -p "$OUT/$isa"
    common="-target $target -static -O2 -s -fno-pie -no-pie"
    # CoreMark (POSIX port). FLAGS_STR is printed in the report. The timer
    # ticks in microseconds (TIMER_RES_DIVIDER=1000) and the report prints
    # fractional seconds (HAS_FLOAT=1), so the short default run reports the
    # simulated time and score of the configuration it ran on.
    if wants coremark; then
        $CC $common -Icoremark -Icoremark/posix -DPERFORMANCE_RUN=1 -DITERATIONS=$COREMARK_ITERATIONS \
            -DHAS_FLOAT=1 -DTIMER_RES_DIVIDER=1000 -DSEED_METHOD=SEED_VOLATILE -DFLAGS_STR="\"-O2 static\"" -DUSE_CLOCK=0 \
            coremark/core_list_join.c coremark/core_main.c coremark/core_matrix.c coremark/core_state.c \
            coremark/core_util.c coremark/posix/core_portme.c -o "$OUT/$isa/coremark"
    fi
    # Dhrystone 2.1, timed with the simulated clock (SIMPIPE_CLOCK: clock_gettime
    # in nanoseconds; prints fractional microseconds per run and DMIPS).
    if wants dhrystone; then
        $CC $common -Idhrystone -DSIMPIPE_CLOCK -Wno-implicit-int -Wno-implicit-function-declaration -Wno-return-type \
            dhrystone/dhrystone.c dhrystone/dhrystone_main.c -o "$OUT/$isa/dhrystone"
    fi
    # Embench-IoT
    if wants embench; then
        for b in $EMBENCH; do
            $CC $common -Iembench/support -Iembench/simpipe -DCPU_MHZ=1 -DWARMUP_HEAT=1 -DGLOBAL_SCALE_FACTOR=1 \
                embench/src/$b/*.c embench/support/main.c embench/support/beebsc.c embench/simpipe/boardsupport.c \
                -lm -o "$OUT/$isa/embench-$b"
        done
    fi
    # The Benchmarks Game and MachSuite programs share the size parsing, the
    # generator and the checksum of the memory benchmarks (../benchmarks/bench.h).
    # -ffp-contract=off keeps multiplies and adds unfused, so both ISAs (and a
    # native build) execute the same floating-point operations and print the
    # same checksums.
    suite="$common -std=gnu11 -Wall -Wextra -Werror -ffp-contract=off -I. -I../benchmarks"
    if wants benchmarksgame; then
        for p in $BENCHMARKSGAME; do
            $CC $suite -pthread "benchmarksgame/${p#*:}.c" -o "$OUT/$isa/${p%%:*}"
        done
    fi
    # The HLS loop labels of the MachSuite kernels are kept as upstream.
    if wants machsuite; then
        for p in $MACHSUITE; do
            $CC $suite -Wno-unused-label "machsuite/${p#*:}.c" -o "$OUT/$isa/${p%%:*}"
        done
    fi
}

build riscv riscv64-linux-musl
build x86 x86_64-linux-musl
echo "built into $OUT/riscv and $OUT/x86"

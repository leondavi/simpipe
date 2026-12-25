#!/usr/bin/env sh
# Build the OpenMP example and the glibc build of mt-pthreads as static
# Linux executables for RISC-V (RV64GC) and x86-64, in a Debian container
# with the GCC cross compilers. Results go to build/{riscv,x86}/ next to this
# script. They are not bundled with simpipe: they contain glibc (LGPL), the
# GCC runtime and libgomp (GPL with the runtime exception) or libomp
# (Apache-2.0), while every bundled program links only MIT-licensed
# runtimes (musl). See README.md.
#
#   omp-kernels        GCC's OpenMP runtime (libgomp), both ISAs
#   omp-kernels-llvm   LLVM's OpenMP runtime (libomp, built here from the
#                      LLVM sources as a static library), both ISAs
#   mt-pthreads-glibc  mt_pthreads.c against glibc (build.sh makes the musl
#                      build, mt-pthreads)
#
#   ./build_openmp.sh              (needs Docker; downloads the LLVM OpenMP
#                                   runtime sources on the first run)
#
# Run them as one multithreaded process:
#   simpipe run build/riscv/omp-kernels -s cores=4 --multithreaded
#   simpipe run build/riscv/omp-kernels-llvm -s cores=4 --multithreaded -- tasks
# The tests run them when SIMPIPE_OMP_BINS points at build/:
#   SIMPIPE_OMP_BINS=$PWD/build cargo test --release --test threads
set -eu
cd "$(dirname "$0")"
IMAGE=simpipe-openmp-build
docker build -q -t $IMAGE - >/dev/null <<'DOCKERFILE'
FROM debian:12
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc-riscv64-linux-gnu libc6-dev-riscv64-cross gcc-x86-64-linux-gnu libc6-dev-amd64-cross \
    g++-riscv64-linux-gnu g++-x86-64-linux-gnu clang cmake make python3 curl xz-utils ca-certificates \
    binutils-riscv64-linux-gnu binutils-x86-64-linux-gnu \
    && rm -rf /var/lib/apt/lists/*
DOCKERFILE
mkdir -p build/riscv build/x86 .openmp-build
# The link warnings about dlopen in static programs are expected (libgomp
# can load offloading plugins; these programs never do).
docker run --rm -u "$(id -u):$(id -g)" -v "$PWD/..":/ex -w /ex/multicore $IMAGE sh -eu -c '
V=19.1.7
B=/ex/multicore/.openmp-build
cd $B
[ -f openmp-$V.src.tar.xz ] || curl -sSLO https://github.com/llvm/llvm-project/releases/download/llvmorg-$V/openmp-$V.src.tar.xz
[ -f cmake-$V.src.tar.xz ] || curl -sSLO https://github.com/llvm/llvm-project/releases/download/llvmorg-$V/cmake-$V.src.tar.xz
[ -d openmp ] || { tar xf openmp-$V.src.tar.xz && mv openmp-$V.src openmp; }
[ -d cmake ] || { tar xf cmake-$V.src.tar.xz && mv cmake-$V.src cmake; }
for t in riscv64-linux-gnu x86_64-linux-gnu; do
  [ -f libomp-$t/libomp.a ] && continue
  rm -rf build-$t && mkdir build-$t && cd build-$t
  cmake ../openmp -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
    -DCMAKE_C_COMPILER_TARGET=$t -DCMAKE_CXX_COMPILER_TARGET=$t -DCMAKE_ASM_COMPILER_TARGET=$t \
    -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=${t%%-*} \
    -DCMAKE_C_FLAGS=--gcc-toolchain=/usr -DCMAKE_CXX_FLAGS=--gcc-toolchain=/usr \
    -DLIBOMP_ENABLE_SHARED=OFF -DOPENMP_ENABLE_LIBOMPTARGET=OFF -DLIBOMP_OMPT_SUPPORT=OFF \
    -DOPENMP_ENABLE_OMPT_TOOLS=OFF -DLIBOMP_USE_HWLOC=OFF -DOPENMP_STANDALONE_BUILD=ON -DLIBOMP_ARCH=${t%%-*} >/dev/null
  make -j4 omp >/dev/null
  mkdir -p ../libomp-$t && cp runtime/src/libomp.a runtime/src/omp.h ../libomp-$t/
  cd ..
done
cd /ex/multicore
riscv64-linux-gnu-gcc -static -O2 -s -fopenmp -o build/riscv/omp-kernels omp_kernels.c
x86_64-linux-gnu-gcc -static -O2 -s -fopenmp -o build/x86/omp-kernels omp_kernels.c
for t in riscv64-linux-gnu x86_64-linux-gnu; do
  isa=riscv; [ $t = x86_64-linux-gnu ] && isa=x86
  clang --target=$t --gcc-toolchain=/usr -static -O2 -s -fopenmp=libomp -I$B/libomp-$t -L$B/libomp-$t \
    -o build/$isa/omp-kernels-llvm omp_kernels.c -lomp -lpthread -ldl
done
riscv64-linux-gnu-gcc -static -O2 -s -pthread -o build/riscv/mt-pthreads-glibc mt_pthreads.c
x86_64-linux-gnu-gcc -static -O2 -s -pthread -o build/x86/mt-pthreads-glibc mt_pthreads.c
'
echo "built: omp-kernels omp-kernels-llvm mt-pthreads-glibc"

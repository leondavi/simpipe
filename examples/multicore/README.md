# Multithreaded examples

This folder holds the sources of the multithreaded programs for RISC-V
(RV64GC) and x86-64. With `--multithreaded`, any of them runs as one process
whose threads share memory (see the
[multithreaded programs guide](https://leondavi.github.io/simpipe/guide/multicore.html)):

```shell
simpipe run mt-psum -s cores=4 --multithreaded
simpipe run par-matmul -s cores=8 --multithreaded -- 8 64
```

## Bundled (prebuilt in `../bin`)

`build.sh` builds these against musl with zig 0.17.1, the version pinned in
[`../requirements-build.txt`](../requirements-build.txt) and checked by the
script (`python3 -m pip install -r ../requirements-build.txt`, then
`CC="python3 -m ziglang cc" ./build.sh`):

- `mt-psum`, `mt-counter`, `mt-stencil`, `mt-prodcons`, `mt-falseshare`,
  `mt-pingpong`: small pthreads demos;
- `mt-pthreads`: one check per POSIX threads primitive;
- `par-*`: the parallel benchmark suite (`run_suite.py` runs it on 1 to 16
  cores).

## Built locally (not bundled)

`build_openmp.sh` needs Docker. It builds these programs in a Debian
container with the GCC cross compilers and puts them in `build/riscv/` and
`build/x86/` here:

- `omp-kernels`: `omp_kernels.c` with GCC's OpenMP runtime (libgomp);
- `omp-kernels-llvm`: the same with LLVM's OpenMP runtime (libomp, built
  from the LLVM 19.1.7 sources on the first run);
- `mt-pthreads-glibc`: `mt_pthreads.c` against glibc.

```shell
./build_openmp.sh
simpipe run build/riscv/omp-kernels -s cores=4 --multithreaded
simpipe run build/x86/omp-kernels-llvm -s cores=8 --multithreaded -- tasks
```

Why aren't these shipped with simpipe? A static executable contains its
runtime and C library, and these runtimes are not MIT-licensed: glibc is
LGPL-2.1, the GCC runtime and libgomp are GPL-3.0 with the GCC Runtime
Library Exception, and libomp is Apache-2.0 with LLVM exceptions. Every
bundled executable links only MIT-licensed runtimes (musl and Zig's compiler
runtime; see [`../third_party`](../third_party/README.md)). simpipe itself
runs OpenMP programs with either runtime.

The tests that use these programs run when `SIMPIPE_OMP_BINS` names the
output directory. Otherwise they skip with a message:

```shell
SIMPIPE_OMP_BINS=$PWD/build cargo test --release -p simpipe-core --test threads
```

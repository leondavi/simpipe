/* The Computer Language Benchmarks Game
 * https://salsa.debian.org/benchmarksgame-team/benchmarksgame/

  contributed by Paolo Bonzini
  further optimized by Jason Garrett-Glaser
  pthreads added by Eckehard Berns
  further optimized by Ryan Henszey
  modified by Samy Al Bahra (use GCC atomic builtins)

  Changes for simpipe (see README.md):
  - portable: the escape test compares the two-lane vectors with the
    generic vector extension instead of the x86 builtins cmplepd and
    movmskpd, so the program builds for RISC-V as well as x86-64;
  - the image size comes from an input size (`small`, the default, is
    64 x 64; `medium` is 200 x 200, the published reference output) and
    the worker count from the second argument (default: the processors
    online, so one per simulated core with --multithreaded); with one
    worker the main thread does the work and no thread is created;
  - the bitmap stays in memory: the program checks it and prints one line
    that ends in a checksum instead of writing the PBM file;
  - the parallel phase (thread creation to the last join) is the region
    of interest.
  The rows, the worker loop and the arithmetic are unchanged.

  Self-check: every pixel is recomputed with a scalar loop and must match
  the bitmap bit for bit; for 200 x 200 the PBM image (header and bitmap)
  must hash to the hash of the published reference output. The program uses
  only +, - and *, and is built with -ffp-contract=off, so the checksum is
  the same on every ISA and for any number of workers.
*/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <unistd.h>

#include "bench.h"

typedef double v2df __attribute__ ((vector_size(16))); /* vector of two doubles */
typedef long long v2di __attribute__ ((vector_size(16))); /* the lanes of a v2df comparison */

#define MAX_WORKERS 64

int w, h;
v2df zero = { 0.0, 0.0 };
v2df four = { 4.0, 4.0 };
v2df nzero;
double inverse_w;
double inverse_h;

char *whole_data;
int y_pick;

static void * worker(void *_args) {
    char *data;
    double x, y;
    int bit_num;
    char byte_acc = 0;

    (void)_args;
    for (;;) {
	y = __sync_fetch_and_add(&y_pick, 1);
        if (y >= h)
            return NULL;
        data = &whole_data[(w >> 3) * (int)y];

        for(bit_num=0,x=0;x<w;x+=2)
        {
            v2df Crv = { (x+1.0)*inverse_w-1.5, (x)*inverse_w-1.5 };
            v2df Civ = { y*inverse_h-1.0, y*inverse_h-1.0 };
            v2df Zrv = { 0.0, 0.0 };
            v2df Ziv = { 0.0, 0.0 };
            v2df Trv = { 0.0, 0.0 };
            v2df Tiv = { 0.0, 0.0 };

            int i = 0;
	    int mask;
            do {
                Ziv = (Zrv*Ziv) + (Zrv*Ziv) + Civ;
                Zrv = Trv - Tiv + Crv;
                Trv = Zrv * Zrv;
                Tiv = Ziv * Ziv;

                /* from mandelbrot C++ GNU g++ #5 program  */
		/* simpipe: portable form of cmplepd + movmskpd. */
		v2di delta = (Trv + Tiv) <= four;
		mask = (int)(delta[0] & 1) | (int)((delta[1] & 1) << 1);

            } while (++i < 50 && (mask));

            byte_acc <<= 2;
	    byte_acc |= mask;
            bit_num+=2;

            if(!(bit_num&7)) {
                data[(bit_num>>3) - 1] = byte_acc;
                byte_acc = 0;
            }
        }

        if(bit_num&7) {
            byte_acc <<= (8-w%8);
            bit_num += 8;
            data[bit_num>>3] = byte_acc;
            byte_acc = 0;
        }
    }
}

/* simpipe: one pixel recomputed with scalars, for the self-check. */
static int pixel(int px, int py) {
    double cr = px * inverse_w - 1.5, ci = py * inverse_h - 1.0;
    double zr = 0, zi = 0, tr = 0, ti = 0;
    for (int i = 0; i < 50; i++) {
        zi = (zr * zi) + (zr * zi) + ci;
        zr = tr - ti + cr;
        tr = zr * zr;
        ti = zi * zi;
        if (!(tr + ti <= 4.0))
            return 0;
    }
    return 1;
}

int main (int argc, char **argv)
{
    static const char *const prog = "bg-mandelbrot";
    static const int size_for[] = {64, 200};
    pthread_t ids[MAX_WORKERS];
    int i, nworkers;
    int size = bench_size(argc > 2 ? 2 : argc, argv, prog);

    if (argc > 2) {
        nworkers = atoi(argv[2]);
        if (nworkers < 1 || nworkers > MAX_WORKERS) {
            fprintf(stderr, "usage: %s [small|medium] [WORKERS<=%d]\n", prog, MAX_WORKERS);
            return 2;
        }
    } else {
        long online = sysconf(_SC_NPROCESSORS_ONLN);
        nworkers = online < 1 ? 1 : online > MAX_WORKERS ? MAX_WORKERS : (int)online;
    }

    nzero = -zero;

    w = h = size_for[size];

    inverse_w = 2.0 / w;
    inverse_h = 2.0 / h;

    y_pick = 0;
    whole_data = bench_alloc((size_t)w * (w >> 3), prog);

    simpipe_roi(1);
    if (nworkers == 1) {
        worker(NULL);
    } else {
        for (i = 0; i < nworkers; i++)
            if (pthread_create(&ids[i], NULL, worker, NULL) != 0) {
                fprintf(stderr, "%s: pthread_create failed (simpipe: run with --multithreaded)\n", prog);
                return 2;
            }
        for (i = 0; i < nworkers; i++)
            pthread_join(ids[i], NULL);
    }
    simpipe_roi(0);

    long inside = 0;
    for (int py = 0; py < h; py++)
        for (int px = 0; px < w; px++) {
            int bit = (whole_data[py * (w >> 3) + (px >> 3)] >> (7 - (px & 7))) & 1;
            if (bit != pixel(px, py))
                bench_fail(prog, "a pixel differs from its scalar recomputation");
            inside += bit;
        }

    /* FNV-1a over the PBM image, then the result checksum. */
    char header[32];
    int hl = snprintf(header, sizeof header, "P4\n%d %d\n", w, h);
    uint64_t fnv = CK_INIT;
    for (i = 0; i < hl; i++)
        fnv = (fnv ^ (unsigned char)header[i]) * 0x100000001b3ULL;
    for (i = 0; i < h * (w >> 3); i++)
        fnv = (fnv ^ (unsigned char)whole_data[i]) * 0x100000001b3ULL;
    if (w == 200 && fnv != 0x3ae1067771285c5fULL)
        bench_fail(prog, "the image differs from the published reference output");

    uint64_t ck = ck_add(ck_add(CK_INIT, w), (int64_t)fnv);
    printf("%s %s size=%d workers=%d inside=%ld checksum=%016llx\n", prog, size_names[size], w, nworkers, inside,
           (unsigned long long)ck);

    free(whole_data);

    return 0;
}

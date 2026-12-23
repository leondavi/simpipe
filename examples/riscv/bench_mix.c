// A small mixed workload: integer sort, FP math, pointer chasing and a hash.
// Prints a checksum so functional correctness can be verified.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define N 2000

static unsigned lcg(unsigned *s) { *s = *s * 1103515245u + 12345u; return *s >> 8; }

static int cmp(const void *a, const void *b) {
    int x = *(const int *)a, y = *(const int *)b;
    return (x > y) - (x < y);
}

int main(void) {
    static int arr[N];
    static double vec[N];
    static int next[N];
    unsigned seed = 42;
    for (int i = 0; i < N; i++) arr[i] = (int)(lcg(&seed) % 100000);
    qsort(arr, N, sizeof(int), cmp);
    long isum = 0;
    for (int i = 0; i < N; i++) isum += (long)arr[i] * (i + 1);

    double dsum = 0.0;
    for (int i = 0; i < N; i++) vec[i] = sqrt((double)i + 0.5) * 1.25;
    for (int i = 0; i < N; i++) dsum += vec[i] * vec[N - 1 - i] / (1.0 + i);

    for (int i = 0; i < N; i++) next[i] = (int)(lcg(&seed) % N);
    int p = 0; long chase = 0;
    for (int i = 0; i < 20000; i++) { p = next[p]; chase += p; }

    unsigned h = 2166136261u;
    for (int i = 0; i < N; i++) { h ^= (unsigned)arr[i]; h *= 16777619u; }

    printf("isum=%ld dsum=%.6f chase=%ld hash=%08x\n", isum, dsum, chase, h);
    return (int)(h & 0x7f);
}

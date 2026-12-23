/* Quicksort of pseudo-random data: data-dependent branches and loads. */
#include "sp_sys.h"

#define N 4000
static int a[N];

static void qs(int *v, int lo, int hi) {
    while (lo < hi) {
        int p = v[(lo + hi) / 2], i = lo, j = hi;
        while (i <= j) {
            while (v[i] < p) i++;
            while (v[j] > p) j--;
            if (i <= j) { int t = v[i]; v[i] = v[j]; v[j] = t; i++; j--; }
        }
        if (j - lo < hi - i) { qs(v, lo, j); lo = i; }
        else { qs(v, i, hi); hi = j; }
    }
}

int main(void) {
    unsigned s = 12345;
    for (int i = 0; i < N; i++) { s = s * 1103515245u + 12345u; a[i] = (int)((s >> 8) % 100000); }
    qs(a, 0, N - 1);
    int ok = 1;
    unsigned long sum = 0;
    for (int i = 0; i < N; i++) {
        if (i && a[i - 1] > a[i]) ok = 0;
        sum = (sum * 31 + (unsigned)a[i]) % 1000000007ul;
    }
    sp_puts(ok ? "sorted ok checksum=" : "NOT SORTED checksum=");
    sp_putu(sum, 10);
    sp_puts("\n");
    return ok ? 0 : 1;
}

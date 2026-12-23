/* Recursive Fibonacci: call/return heavy (exercises the RAS and stack engine). */
#include "sp_sys.h"

static long fib(long n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }

int main(void) {
    sp_puts("fib(25)=");
    sp_putu((unsigned long)fib(25), 10);
    sp_puts("\n");
    return 0;
}

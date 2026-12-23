/* x86-64 libc floating point on the x87 FPU: musl's printf and strtod use
 * long double arithmetic, and fenv sets both the x87 and the SSE state.
 * Build: zig cc -Os -s -target x86_64-linux-musl -static -o x87_libc.x86_64 x87_libc.c -lm */
#include <fenv.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static void flags(const char *what) {
    int f = fetestexcept(FE_ALL_EXCEPT);
    printf("%s:%s%s%s%s%s\n", what, f & FE_INVALID ? " inv" : "", f & FE_DIVBYZERO ? " dz" : "",
           f & FE_OVERFLOW ? " ovf" : "", f & FE_UNDERFLOW ? " unf" : "", f & FE_INEXACT ? " inx" : "");
    feclearexcept(FE_ALL_EXCEPT);
}

int main(void) {
    static const double d[] = {0.1, 1.0 / 3, 3.141592653589793, 1e-300, 4.9406564584124654e-324, 1.7976931348623157e308,
                               123456789.125, 1e23, 2.5, -0.0};
    for (unsigned i = 0; i < sizeof d / sizeof *d; i++)
        printf("%f %e %g %.17g %a %.25f\n", d[i], d[i], d[i], d[i], d[i], d[i]);
    static const char *s[] = {"0.1", "2.2250738585072011e-308", "2.4703282292062328e-324", "1e23", "9007199254740993"};
    for (unsigned i = 0; i < sizeof s / sizeof *s; i++) printf("strtod %s %a\n", s[i], strtod(s[i], 0));
    volatile long double one = 1, three = 3, big = 1e4931L, tiny = 1e-4931L, m1 = -1, zero = 0;
    long double t = one / three;
    printf("ld %La %.25Lg\n", t, t);
    printf("sqrtl %La\n", sqrtl(2.0L));
    printf("strtold %La %La\n", strtold("0.1", 0), strtold("1e300", 0));
    printf("fmodl %La rintl %La lrintl %ld\n", fmodl(1e300L, 7.0L), rintl(2.5L), lrintl(-3.5L));
    printf("cvt %a %lld %La\n", (double)t, (long long)-1e18L, (long double)18446744073709551615ULL);
    volatile double r, third = d[1], nine = 9;
    volatile long double lr;
    feclearexcept(FE_ALL_EXCEPT);
    r = 1.0 / third;
    flags("d inexact");
    lr = one / zero;
    flags("ld divzero");
    lr = big * big;
    flags("ld overflow");
    lr = tiny * tiny;
    flags("ld underflow");
    lr = sqrtl(m1);
    flags("ld invalid");
    lr = one + one;
    flags("ld exact");
    static const int modes[] = {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO};
    for (int i = 0; i < 4; i++) {
        fesetround(modes[i]);
        volatile double a = 1.0 / third / nine;
        printf("mode %d: %La %La %a\n", i, one / three, -one / three, a);
    }
    fesetround(FE_TONEAREST);
    (void)r;
    (void)lr;
    return 0;
}

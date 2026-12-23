/* Regular hosted C program: statically linked against musl libc. */
#include <stdio.h>

int main(void) {
    printf("Hello from x86-64 on simpipe! %d %#x\n", 42, 42);
    return 0;
}

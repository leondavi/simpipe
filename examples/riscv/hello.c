// Classic hello world using musl's printf (exercises libc startup, varargs, writev).
#include <stdio.h>
int main(int argc, char **argv) {
    printf("Hello from simpipe! argc=%d argv[0]=%s\n", argc, argv[0]);
    return 0;
}

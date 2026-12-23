/* Linux process environment: signal actions and mask, sleeping, descriptors,
 * the auxiliary vector, and abort() terminating with SIGABRT (exit 134).
 * Build: zig cc -Os -s -target <x86_64|riscv64>-linux-musl -static -o linux_env.<isa> linux_env.c */
#define _GNU_SOURCE
#include <fcntl.h>
#include <sched.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/auxv.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

static void handler(int sig) { (void)sig; }

int main(void) {
    struct sigaction sa, old;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = handler;
    sigaction(SIGUSR1, &sa, 0);
    sigaction(SIGUSR1, 0, &old);
    printf("handler kept: %d\n", old.sa_handler == handler);
    printf("sigaction(SIGKILL): %d\n", sigaction(SIGKILL, &sa, 0));
    sigset_t set, cur;
    sigemptyset(&set);
    sigaddset(&set, SIGUSR2);
    sigprocmask(SIG_BLOCK, &set, 0);
    sigprocmask(SIG_SETMASK, 0, &cur);
    printf("blocked: %d %d\n", sigismember(&cur, SIGUSR2), sigismember(&cur, SIGINT));
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    sleep(3);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    printf("slept: %ld\n", (long)(t1.tv_sec - t0.tv_sec));
    cpu_set_t cpus;
    sched_getaffinity(0, sizeof cpus, &cpus);
    printf("cpus: %d\n", CPU_COUNT(&cpus));
    char *p = mmap(0, 1 << 16, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    p[100] = 7;
    madvise(p, 1 << 16, MADV_DONTNEED);
    printf("dontneed: %d\n", p[100]);
    int fd = dup(1);
    printf("dup: %d fcntl: %d close: %d %d\n", fd, fcntl(1, F_DUPFD, 10), close(fd), close(fd));
    printf("auxv: %d %ld %s\n", getauxval(AT_HWCAP) != 0, sysconf(_SC_CLK_TCK), (char *)getauxval(AT_EXECFN));
    fflush(stdout);
    abort();
}

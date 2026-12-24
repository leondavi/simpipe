/* Read-only guest files (simpipe --file/--mount): stdio, stat, directory
 * listing, relative paths, pread, file mmap and the /dev nodes.
 * Build: zig cc -Os -s -target <x86_64|riscv64>-linux-musl -static -o vfs.<isa> vfs.c */
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
int main(void) {
    FILE *f = fopen("/data/in.txt", "r");
    char line[64];
    if (!f) { printf("fopen failed errno=%d\n", errno); return 1; }
    while (fgets(line, sizeof line, f)) printf("line: %s", line);
    fseek(f, 0, SEEK_END); printf("size via ftell: %ld\n", ftell(f));
    rewind(f); int c = fgetc(f); printf("first char: %c\n", c); fclose(f);
    struct stat st; printf("stat: %d size=%lld reg=%d\n", stat("/data/in.txt", &st), (long long)st.st_size, S_ISREG(st.st_mode));
    printf("stat dir: %d dir=%d\n", stat("/data", &st), S_ISDIR(st.st_mode));
    printf("stat missing: %d errno=%d\n", stat("/data/nope", &st), errno);
    printf("open write: %d errno=%d\n", open("/data/in.txt", O_WRONLY), errno);
    printf("creat: %d errno=%d\n", open("/data/new.txt", O_WRONLY | O_CREAT, 0644), errno);
    printf("access R: %d W: %d errno=%d\n", access("/data/in.txt", R_OK), access("/data/in.txt", W_OK), errno);
    DIR *d = opendir("/data"); struct dirent *e;
    while ((e = readdir(d))) printf("entry: %s type=%d\n", e->d_name, e->d_type);
    closedir(d);
    printf("chdir: %d\n", chdir("/data/sub"));
    int fd = open("../in.txt", O_RDONLY); char buf[8] = {0};
    printf("relative open: %d pread: %zd '%s'\n", fd >= 0, pread(fd, buf, 5, 6), buf);
    char *m = mmap(0, 4096, PROT_READ, MAP_PRIVATE, fd, 0); printf("mmap: %.5s\n", m);
    FILE *b = fopen("deep.bin", "rb"); unsigned char bb[4]; printf("binary: %zu %02x%02x%02x%02x\n", fread(bb, 1, 4, b), bb[0], bb[1], bb[2], bb[3]);
    int n = open("/dev/null", O_WRONLY); printf("devnull write: %zd\n", write(n, "abc", 3));
    int z = open("/dev/zero", O_RDONLY); memset(buf, 7, 8); printf("devzero read: %zd %d\n", read(z, buf, 8), buf[3]);
    int u = open("/dev/urandom", O_RDONLY); unsigned r1 = 0; read(u, &r1, 4); printf("urandom: %08x\n", r1);
    char cwd[64]; printf("cwd: %s\n", getcwd(cwd, sizeof cwd));
    return 0;
}

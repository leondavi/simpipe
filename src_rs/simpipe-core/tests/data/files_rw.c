/* Writable guest files: create, write, read back, append, seek past the
 * end, truncate, rename, unlink while open, directories, and changing an
 * input file (its copy changes, not the input).
 * Build: zig cc -Os -s -target <x86_64|riscv64>-linux-musl -static -o files_rw.<isa> files_rw.c */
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
    FILE *f = fopen("/out/report.txt", "w");
    printf("fopen missing dir: %d errno=%d\n", f != 0, errno);
    printf("mkdir: %d %d errno=%d\n", mkdir("/out", 0755), mkdir("/out", 0755), errno);
    f = fopen("/out/report.txt", "w");
    for (int i = 1; i <= 3; i++) fprintf(f, "line %d\n", i);
    fclose(f);
    f = fopen("/out/report.txt", "a+");
    fputs("appended\n", f);
    rewind(f);
    char line[64];
    while (fgets(line, sizeof line, f)) printf("read: %s", line);
    fclose(f);
    struct stat st;
    stat("/out/report.txt", &st);
    printf("size: %lld mode: %o\n", (long long)st.st_size, st.st_mode & 07777);

    int fd = open("/out/holes.bin", O_RDWR | O_CREAT | O_EXCL, 0600);
    printf("excl again: %d errno=%d\n", open("/out/holes.bin", O_RDWR | O_CREAT | O_EXCL, 0600), errno);
    lseek(fd, 4, SEEK_SET);
    write(fd, "XY", 2);
    unsigned char b[8] = {0};
    printf("pread: %zd %d%d%d%d%c%c\n", pread(fd, b, 8, 0), b[0], b[1], b[2], b[3], b[4], b[5]);
    ftruncate(fd, 5);
    char *m = mmap(0, 4096, PROT_READ, MAP_PRIVATE, fd, 0);
    printf("ftruncate: %lld mmap: %c\n", (long long)lseek(fd, 0, SEEK_END), m[4]);
    int dup_fd = dup(fd);
    lseek(fd, 1, SEEK_SET);
    printf("dup shares offset: %lld\n", (long long)lseek(dup_fd, 0, SEEK_CUR));
    printf("fsync: %d flags: %o\n", fsync(fd), fcntl(fd, F_GETFL) & O_ACCMODE);
    close(dup_fd);

    printf("rename: %d\n", rename("/out/holes.bin", "/out/renamed.bin"));
    printf("unlink open: %d\n", unlink("/out/renamed.bin"));
    printf("write after unlink: %zd size: %lld\n", pwrite(fd, "Z", 1, 9), (long long)lseek(fd, 0, SEEK_END));
    close(fd);

    int tmp = open("/out/tmp.txt", O_WRONLY | O_CREAT | O_TRUNC, 0644);
    write(tmp, "scratch", 7);
    close(tmp);
    printf("unlink: %d stat: %d errno=%d\n", unlink("/out/tmp.txt"), stat("/out/tmp.txt", &st), errno);

    printf("mkdir sub: %d rmdir nonempty: %d errno=%d\n", mkdir("/out/sub", 0755), rmdir("/out"), errno);
    f = fopen("/out/sub/deep.txt", "w");
    fputs("deep\n", f);
    fclose(f);
    printf("mkdir gone: %d rmdir: %d\n", mkdir("/out/gone", 0755), rmdir("/out/gone"));

    fd = open("/in/data.txt", O_RDWR);
    printf("open input rw: %d\n", fd >= 0);
    write(fd, "CHANGED", 7);
    close(fd);
    f = fopen("/in/data.txt", "r");
    printf("input now: %s", fgets(line, sizeof line, f));
    fclose(f);
    printf("access W: %d\n", access("/in/data.txt", W_OK));

    DIR *d = opendir("/out");
    struct dirent *e;
    while ((e = readdir(d))) printf("entry: %s type=%d\n", e->d_name, e->d_type);
    closedir(d);
    return 0;
}

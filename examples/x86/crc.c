/* Table-driven CRC-32 over a generated 64 KiB buffer: byte loads, shifts, xors. */
#include "sp_sys.h"

static unsigned table[256];
static unsigned char buf[65536];

int main(void) {
    for (unsigned i = 0; i < 256; i++) {
        unsigned c = i;
        for (int k = 0; k < 8; k++) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
        table[i] = c;
    }
    unsigned x = 1;
    for (unsigned i = 0; i < sizeof buf; i++) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; buf[i] = (unsigned char)x; }
    unsigned crc = 0xFFFFFFFFu;
    for (unsigned i = 0; i < sizeof buf; i++) crc = table[(crc ^ buf[i]) & 0xff] ^ (crc >> 8);
    crc ^= 0xFFFFFFFFu;
    sp_puts("crc32=");
    sp_putu(crc, 16);
    sp_puts("\n");
    return 0;
}

/* simpipe shim replacing riscv-tests' util.h for Linux user-mode builds.
 * setStats() marks the simpipe region of interest (sim.roi_only = true). */
#ifndef SIMPIPE_DHRY_UTIL_H
#define SIMPIPE_DHRY_UTIL_H
#include <stdio.h>
#include "../simpipe_roi.h"

#define setStats(on) simpipe_roi(on)
#if defined(__riscv)
#define read_csr(reg) ({ unsigned long __v; __asm__ volatile ("csrr %0, " #reg : "=r"(__v)); __v; })
#endif
#endif

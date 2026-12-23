/* simpipe board support for Embench: triggers mark the region of interest
 * and the result is reported on stdout. */
#include <stdio.h>
#include <support.h>
#include "../../simpipe_roi.h"

void initialise_board(void) {}
void __attribute__((noinline)) start_trigger(void) { simpipe_roi(1); }
void __attribute__((noinline)) stop_trigger(void) { simpipe_roi(0); }

/* Report the verification result when main returns. */
static void __attribute__((destructor)) report(void) {}

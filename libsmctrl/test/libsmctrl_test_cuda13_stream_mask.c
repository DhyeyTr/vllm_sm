// Validates libsmctrl_set_stream_mask_ext() on CUDA 13.0 (driver 580.x).
// CU_13_0_MASK_OFF = 0x51c, confirmed on driver 580.126.20 via unit-test scan (MASK_OFF=56).
#include <cuda.h>
#include <stdio.h>
#include "libsmctrl_test_mask_shared.h"

int main() {
    cuInit(0);
    int ver;
    cuDriverGetVersion(&ver);
    printf("CUDA driver version: %d.%d (raw: %d)\n",
           ver / 1000, (ver % 1000) / 10, ver);
    if (ver / 1000 != 13)
        fprintf(stderr, "WARNING: expected CUDA 13.x, got %d.%d — "
                "this test targets driver 580.x\n",
                ver / 1000, (ver % 1000) / 10);
    int rc = test_constrained_size_and_location(PARTITION_STREAM);
    printf("%s stream masking on CUDA %d.%d\n",
           rc == 0 ? "PASS:" : "FAIL:", ver / 1000, (ver % 1000) / 10);
    return rc;
}

/* common/fp_mode.c: hợp đồng ở fp_mode.h. Ngoài x86_64 hàm không làm gì. */
#include "common/fp_mode.h"

#if defined(__x86_64__)
#include <xmmintrin.h>
#endif

int mll_fp_daz_enabled(void) {
#if defined(__x86_64__)
    return (_mm_getcsr() & 0x0040u) != 0u;
#else
    return 0;
#endif
}

void mll_fp_set_ftz_daz(void) {
#if defined(__x86_64__)
    /* FTZ là bit 15, DAZ là bit 6 của MXCSR. */
    _mm_setcsr(_mm_getcsr() | 0x8000u | 0x0040u);
#endif
}

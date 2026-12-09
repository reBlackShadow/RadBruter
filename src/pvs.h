#ifndef LM_PVS_H
#define LM_PVS_H
#include <stddef.h>
#include <stdint.h>
#include <string.h>

// VIS stores one bit per world visibility leaf, excluding solid leaf zero and
// leaves belonging to brush submodels. Keep the caller's wider row zero-filled.
static inline int lm_decode_pvs(const unsigned char *data, size_t data_size, const unsigned char *source,
                                unsigned world_leaves, unsigned char *output, size_t row_bytes,
                                size_t capacity) {
    const size_t useful = ((size_t)world_leaves + 7) / 8;
    size_t at, written = 0;
    if (useful > row_bytes || row_bytes > capacity || (uintptr_t)source < (uintptr_t)data)
        return 0;
    at = (uintptr_t)source - (uintptr_t)data;
    memset(output, 0, row_bytes);
    while (written < useful) {
        unsigned value, run;
        if (at >= data_size)
            return 0;
        value = data[at++];
        if (value) {
            output[written++] = (unsigned char)value;
            continue;
        }
        if (at >= data_size || !(run = data[at++]))
            return 0;
        if (run > useful - written)
            run = (unsigned)(useful - written);
        written += run;
    }
    return 1;
}
#endif

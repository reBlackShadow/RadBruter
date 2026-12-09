#include <array>
#include <cstring>
#include <stdexcept>

static void lm_vhlt_accept_composition(const float *value, float *destination,
                                       const unsigned char *styles, bool audit, int face) {
    unsigned count = 0;
    while (count < ALLSTYLES && styles[count] != 255) ++count;
    if (audit && memcmp(value, destination, size_t(count) * sizeof(vec3_t)))
        Error("VHLT CUDA translucent/debug composition differs on face %d", face);
    memcpy(destination, value, size_t(count) * sizeof(vec3_t));
}

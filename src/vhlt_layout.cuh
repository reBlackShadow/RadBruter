// VL34 combines separate component maxima of the direct samples and
// triangulation patches before applying its final style-coring rule.
extern "C" __global__ void maximum_vhlt_layout(const LMVhltLayoutFace *faces,
    const LMVhltLayoutPatch *patches, const unsigned *indices, const float *light,
    LMVhltLayoutConfig c, float *maxima) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= c.faces * 64) return;
    const auto &face = faces[id / 64];
    unsigned style = id % 64;
    float direct[3]{}, indirect[3]{};
    if (!face.special) {
        for (unsigned slot = 0; slot < 4 && face.styles[slot] != 255; ++slot)
            if (face.styles[slot] == style)
                for (unsigned sample = 0; sample < face.samples; ++sample)
                    for (unsigned channel = 0; channel < 3; ++channel) {
                        float value = light[(size_t(face.first + sample) * 4 + slot) * 3 + channel];
                        direct[channel] = direct[channel] > value ? direct[channel] : value;
                    }
        for (unsigned p = 0; p < face.patch_count; ++p) {
            const auto &patch = patches[indices[face.patch_first + p]];
            for (unsigned slot = 0; slot < 4 && patch.styles[slot] != 255; ++slot)
                if (patch.styles[slot] == style)
                    for (unsigned channel = 0; channel < 3; ++channel) {
                        float value = patch.light[slot][channel];
                        indirect[channel] = indirect[channel] > value ? indirect[channel] : value;
                    }
        }
    }
    float combined[3];
    for (unsigned channel = 0; channel < 3; ++channel)
        combined[channel] = __fadd_rn(direct[channel], indirect[channel]);
    maxima[id] = native_finish_maximum(combined);
}
__device__ void vhlt_layout_discard(LMVhltLayoutTotals &totals, float value,
                                    const float *position, double epsilon) {
    if ((double)value > __dadd_rn((double)totals.discarded, epsilon)) {
        totals.discarded = value;
        for (unsigned channel = 0; channel < 3; ++channel) totals.discard_position[channel] = position[channel];
    }
}
extern "C" __global__ void select_vhlt_layout(const LMVhltLayoutFace *faces, float *maxima,
    LMVhltLayoutConfig c, LMVhltLayoutResult *results, LMVhltLayoutTotals *output, unsigned *errors,
    unsigned first, unsigned count) {
    if (blockIdx.x || threadIdx.x || *errors) return;
    LMVhltLayoutTotals totals{};
    if (first) totals = *output;
    else {
        totals.discarded = c.discarded;
        for (unsigned channel = 0; channel < 3; ++channel) totals.discard_position[channel] = c.discard_position[channel];
    }
    for (unsigned f = first; f < first + count; ++f) {
        const auto &face = faces[f]; auto &result = results[f];
        result.offset = face.offset;
        for (unsigned slot = 0; slot < 4; ++slot) { result.styles[slot] = face.styles[slot]; result.slots[slot] = int(slot); }
        if (face.special) continue;
        float *values = maxima + size_t(f) * 64;
        for (unsigned style = 0; style < 64; ++style)
            if ((double)values[style] <= __dmul_rn((double)c.coring[style], .01)) {
                vhlt_layout_discard(totals, values[style], face.center, c.epsilon);
                values[style] = 0;
            }
        for (unsigned slot = 0; slot < 4; ++slot) {
            unsigned best = slot ? 255 : 0;
            if (slot) {
                float maximum = 0;
                for (unsigned style = 1; style < 64; ++style)
                    if ((double)values[style] > __dadd_rn((double)maximum, c.epsilon)) {
                        maximum = values[style]; best = style;
                    }
            }
            result.styles[slot] = (unsigned char)best; result.slots[slot] = -1;
            if (best != 255) {
                values[best] = 0;
                for (unsigned old = 0; old < 4 && face.styles[old] != 255; ++old)
                    if (face.styles[old] == best) { result.slots[slot] = int(old); break; }
            }
        }
        for (unsigned style = 1; style < 64; ++style)
            vhlt_layout_discard(totals, values[style], face.center, c.epsilon);
        unsigned styles = 0;
        while (styles < 4 && result.styles[styles] != 255) ++styles;
        if (!styles) continue;
        unsigned long long size = (unsigned long long)face.samples * 3 * styles + totals.bytes;
        if (size > c.limit) { *errors = f + 1; return; }
        result.offset = int(totals.bytes); totals.bytes = unsigned(size);
    }
    *output = totals;
}

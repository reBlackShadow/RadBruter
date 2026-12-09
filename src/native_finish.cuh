// VHLT VL34 face additions, coring and ordered style selection. The maxima
// retain native ternary tie behavior and double-precision epsilon comparisons.
__device__ float native_finish_maximum(const float *value) {
    float right = value[1] > value[2] ? value[1] : value[2];
    return value[0] > right ? value[0] : right;
}
__device__ void native_finish_discard(LMNativeFinishResult &out, float light,
                                      const float *position, double epsilon) {
    if ((double)light > __dadd_rn((double)out.discarded, epsilon)) {
        out.discarded = light;
        for (unsigned c = 0; c < 3; ++c) out.discard_position[c] = position[c];
    }
}
extern "C" __global__ void inherit_vhlt_finish_discard(const LMNativeFinishResult *previous, LMNativeFinishResult *current) {
    if (blockIdx.x || threadIdx.x) return;
    current->discarded = previous->discarded;
    for (unsigned c = 0; c < 3; ++c) current->discard_position[c] = previous->discard_position[c];
}
__device__ void prepare_native_finish_face(const unsigned char *styles,
                                                  LMNativeFinishConfig c, LMNativeFinishResult *output) {
    LMNativeFinishResult out{};
    for (unsigned s = 0; s < 64; ++s) out.styles[s] = styles[s];
    for (unsigned s = 0; s < 4; ++s) out.slots[s] = -1;
    out.zero_slot = out.emit_slot = -1;
    for (unsigned s = 0; s < c.styles; ++s) if (!out.styles[s]) { out.zero_slot = int(s); break; }
    if (c.has_emission) {
        unsigned s = 0;
        while (s < 64 && out.styles[s] != 255 && out.styles[s] != c.emitstyle) ++s;
        if (s == 64) out.overflow = 1;
        else { out.styles[s] = (unsigned char)c.emitstyle; out.emit_slot = int(s); }
    }
    out.discarded = c.discarded;
    for (unsigned channel = 0; channel < 3; ++channel) out.discard_position[channel] = c.discard_position[channel];
    int amount = 7;
    // The original loop intends to reset values below two to seven. Bound
    // the loop before zero so that a fully divisible grid cannot divide by zero.
    while (amount >= 2 && c.samples % amount == 0) --amount;
    out.circus_amount = amount < 2 ? 7u : unsigned(amount);
    *output = out;
}
__device__ void add_native_finish_sample(float *light, LMNativeFinishConfig c,
                                                    const LMNativeFinishResult *metadata, unsigned sample) {
    const auto &out = *metadata;
    size_t first = size_t(sample) * c.capacity * 3;
    if (out.zero_slot >= 0) {
        float *value = light + first + unsigned(out.zero_slot) * 3;
        if (c.ambient[0] || c.ambient[1] || c.ambient[2])
            for (unsigned channel = 0; channel < 3; ++channel) value[channel] = __fadd_rn(value[channel], c.ambient[channel]);
        if (c.circus && !value[0] && !value[1] && !value[2])
            for (unsigned channel = 0; channel < 3; ++channel)
                value[channel] = __fadd_rn(value[channel], c.circus_colors[sample % out.circus_amount][channel]);
    }
    if (out.emit_slot >= 0) {
        float *value = light + first + unsigned(out.emit_slot) * 3;
        for (unsigned channel = 0; channel < 3; ++channel) value[channel] = __fadd_rn(value[channel], c.emission[channel]);
    }
}
__device__ void maximum_native_finish_slot(const float *light, LMNativeFinishConfig c,
    const LMNativeFinishResult *metadata, float *maxima, unsigned slot) {
    float maximum = 0;
    if (metadata->styles[slot] != 255)
        for (unsigned sample = 0; sample < c.samples; ++sample) {
            float value = native_finish_maximum(light + (size_t(sample) * c.capacity + slot) * 3);
            maximum = maximum > value ? maximum : value;
        }
    maxima[slot] = maximum;
}
__device__ void choose_native_finish_patch_impl(LMNativeFinishPatch *patches,
                                                       LMNativeFinishConfig c, unsigned id) {
    auto &patch = patches[id];
    for (unsigned pass = 0; pass < 2; ++pass) {
        const float (*values)[3] = pass ? patch.direct : patch.total;
        float maxima[64]{};
        for (unsigned s = 0; s < 64 && patch.styles[s] != 255; ++s) maxima[s] = native_finish_maximum(values[s]);
        for (unsigned dest = 0; dest < 4; ++dest) {
            int best = dest ? -1 : 0;
            if (dest) {
                float maximum = 0;
                for (unsigned s = 1; s < 64 && patch.styles[s] != 255; ++s)
                    if ((double)maxima[s] > __dadd_rn((double)maximum, c.epsilon)) {
                        maximum = maxima[s]; best = int(s);
                    }
            }
            unsigned char *styles = pass ? patch.result.directstyle : patch.result.totalstyle;
            float (*result)[3] = pass ? patch.result.direct : patch.result.total;
            if (best < 0) styles[dest] = 255;
            else {
                maxima[best] = 0; styles[dest] = patch.styles[best];
                for (unsigned channel = 0; channel < 3; ++channel) result[dest][channel] = values[best][channel];
            }
        }
        for (unsigned s = 0; s < 64; ++s) patch.discarded[pass][s] = maxima[s];
    }
}
__device__ void choose_native_finish_face_impl(LMNativeFinishConfig c, float *maxima,
    const LMNativeFinishPatch *patches, LMNativeFinishResult *metadata) {
    auto &out = *metadata;
    for (unsigned s = 0; s < c.capacity && out.styles[s] != 255; ++s)
        if ((double)maxima[s] <= __dmul_rn((double)c.coring[out.styles[s]], .1)) {
            native_finish_discard(out, maxima[s], c.face_center, c.epsilon);
            maxima[s] = 0;
        }
    for (unsigned dest = 0; dest < 4; ++dest) {
        int best = dest ? -1 : 0;
        if (dest) {
            float maximum = 0;
            for (unsigned s = 1; s < c.capacity && out.styles[s] != 255; ++s)
                if ((double)maxima[s] > __dadd_rn((double)maximum, c.epsilon)) {
                    maximum = maxima[s]; best = int(s);
                }
        }
        out.slots[dest] = best;
        if (best >= 0) maxima[best] = 0;
    }
    for (unsigned s = 1; s < c.capacity && out.styles[s] != 255; ++s)
        native_finish_discard(out, maxima[s], c.face_center, c.epsilon);
    // Diagnostic updates retain face, patch, total/direct and style order.
    for (unsigned p = 0; p < c.patches; ++p)
        for (unsigned pass = 0; pass < 2; ++pass)
            for (unsigned s = 1; s < 64 && patches[p].styles[s] != 255; ++s)
                native_finish_discard(out, patches[p].discarded[pass][s], patches[p].origin, c.epsilon);
}
extern "C" __global__ void prepare_native_finish(const unsigned char *styles, LMNativeFinishConfig c, LMNativeFinishResult *output) {
    if (blockIdx.x || threadIdx.x) return; prepare_native_finish_face(styles, c, output);
}
extern "C" __global__ void add_native_finish_light(float *light, LMNativeFinishConfig c, const LMNativeFinishResult *metadata) {
    unsigned sample = blockIdx.x * blockDim.x + threadIdx.x; if (sample >= c.samples) return;
    add_native_finish_sample(light, c, metadata, sample);
}
extern "C" __global__ void maximum_native_finish_light(const float *light, LMNativeFinishConfig c, const LMNativeFinishResult *metadata, float *maxima) {
    unsigned slot = blockIdx.x * blockDim.x + threadIdx.x; if (slot >= c.capacity) return;
    maximum_native_finish_slot(light, c, metadata, maxima, slot);
}
extern "C" __global__ void choose_native_finish_patch(LMNativeFinishPatch *patches, LMNativeFinishConfig c) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x; if (id >= c.patches) return; choose_native_finish_patch_impl(patches, c, id);
}
extern "C" __global__ void choose_native_finish_face(LMNativeFinishConfig c, float *maxima, const LMNativeFinishPatch *patches, LMNativeFinishResult *metadata) {
    if (blockIdx.x || threadIdx.x) return; choose_native_finish_face_impl(c, maxima, patches, metadata);
}
extern "C" __global__ void prepare_add_vhlt_finish_batches(const LMVhltFinishJob *jobs, unsigned count,
    const unsigned char *styles, float *light, LMNativeFinishResult *metadata) {
    unsigned face = blockIdx.x; if (face >= count) return; const auto &job = jobs[face];
    if (!threadIdx.x) prepare_native_finish_face(styles + (unsigned long long)face * 64, job.config, metadata + face);
    __syncthreads();
    for (unsigned sample = threadIdx.x; sample < job.config.samples; sample += blockDim.x)
        add_native_finish_sample(light + job.light, job.config, metadata + face, sample);
}
extern "C" __global__ void maximum_vhlt_finish_batches(const LMVhltFinishJob *jobs, unsigned count,
    const float *light, const LMNativeFinishResult *metadata, float *maxima) {
    unsigned face = blockIdx.x; if (face >= count) return; const auto &job = jobs[face];
    if (threadIdx.x < job.config.capacity) maximum_native_finish_slot(light + job.light, job.config, metadata + face,
        maxima + (unsigned long long)face * 64, threadIdx.x);
}
extern "C" __global__ void choose_vhlt_finish_batch_patches(const LMVhltFinishJob *jobs, unsigned count, LMNativeFinishPatch *patches) {
    unsigned face = blockIdx.x; if (face >= count) return; const auto &job = jobs[face];
    for (unsigned patch = threadIdx.x; patch < job.config.patches; patch += blockDim.x)
        choose_native_finish_patch_impl(patches + job.patches, job.config, patch);
}
extern "C" __global__ void choose_vhlt_finish_batch_faces(const LMVhltFinishJob *jobs, unsigned count,
    float *maxima, const LMNativeFinishPatch *patches, LMNativeFinishResult *metadata) {
    if (blockIdx.x || threadIdx.x) return;
    for (unsigned face = 0; face < count; ++face) {
        if (face) {
            metadata[face].discarded = metadata[face - 1].discarded;
            for (unsigned c = 0; c < 3; ++c) metadata[face].discard_position[c] = metadata[face - 1].discard_position[c];
        }
        choose_native_finish_face_impl(jobs[face].config, maxima + (unsigned long long)face * 64, patches + jobs[face].patches, metadata + face);
    }
}

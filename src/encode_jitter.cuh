// Microsoft CRT's generator advanced to a draw's original ordinal. Encoding
// threads retain the face/style/sample traversal of a serial CPU reference.
__device__ unsigned encoding_jitter_random(unsigned seed, unsigned ordinal) {
    unsigned multiplier = 214013u, increment = 2531011u, factor = 1, offset = 0;
    unsigned steps = ordinal + 1;
    while (steps) {
        if (steps & 1) { offset = offset * multiplier + increment; factor *= multiplier; }
        increment *= multiplier + 1; multiplier *= multiplier; steps >>= 1;
    }
    return ((factor * seed + offset) >> 16) & 32767u;
}
// glibc's default degree-31 additive generator. Seed expansion and discarded
// warm-up draws match glibc-2.42 stdlib/random_r.c; no host random work runs.
struct EncodingGlibcRandom {
    unsigned state[31], rear = 0;
    __device__ unsigned next() {
        unsigned front = (rear + 3) % 31;
        state[front] += state[rear]; unsigned value = state[front] >> 1;
        rear = (rear + 1) % 31; return value;
    }
    __device__ void initialize(unsigned seed) {
        if (!seed) seed = 1; state[0] = seed; int word = (int)seed;
        for (unsigned i = 1; i < 31; ++i) {
            long long value = 16807ll * (word % 127773) - 2836ll * (word / 127773);
            word = int(value < 0 ? value + 2147483647ll : value); state[i] = (unsigned)word;
        }
        rear = 0; for (unsigned i = 0; i < 310; ++i) next();
    }
};
__device__ void apply_encoding_jitter(float *value, LMEncodeConfig config, unsigned ordinal) {
    const bool colour = config.colour_jitter[0] || config.colour_jitter[1] || config.colour_jitter[2];
    const bool mono = config.mono_jitter[0] || config.mono_jitter[1] || config.mono_jitter[2];
    if (colour) for (unsigned c = 0; c < 3; ++c) {
        float ratio = __fdiv_rn((float)encoding_jitter_random(config.jitter_seed, ordinal++), 32767.0f);
        double perturbation = __dmul_rn((double)config.colour_jitter[c], __dsub_rn((double)ratio, .5));
        value[c] = __double2float_rn(__dadd_rn((double)value[c], perturbation));
        if (value[c] < 0) value[c] = 0; else if (value[c] > 255) value[c] = 255;
    }
    if (mono) {
        float ratio = __fdiv_rn((float)encoding_jitter_random(config.jitter_seed, ordinal), 32767.0f);
        float perturbation = __double2float_rn(__dsub_rn((double)ratio, .5));
        for (unsigned c = 0; c < 3; ++c) {
            value[c] = __fadd_rn(value[c], __fmul_rn(config.mono_jitter[c], perturbation));
            if (value[c] < 0) value[c] = 0; else if (value[c] > 255) value[c] = 255;
        }
    }
}
extern "C" __global__ void prepare_encoding_jitter(const LMEncodeSample *samples,
    const LMEncodeJitterGroup *groups, LMEncodeConfig config, unsigned *ordinals) {
    if (blockIdx.x || threadIdx.x) return;
    if (config.jitter_mode == 2) {
        EncodingGlibcRandom random; random.initialize(config.jitter_seed);
        bool colour = config.colour_jitter[0] || config.colour_jitter[1] || config.colour_jitter[2];
        bool mono = config.mono_jitter[0] || config.mono_jitter[1] || config.mono_jitter[2];
        for (unsigned g = 0; g < config.jitter_groups; ++g) {
            const auto &group = groups[g];
            for (unsigned row = group.first; row < group.first + group.count; ++row) {
                unsigned *draws = ordinals + (unsigned long long)row * 4;
                for (unsigned c = 0; c < 3; ++c) draws[c] = colour ? random.next() : 0;
                draws[3] = mono ? random.next() : 0;
            }
        }
        return;
    }
    unsigned draws = (config.colour_jitter[0] || config.colour_jitter[1] || config.colour_jitter[2]) ? 3 : 0;
    if (config.mono_jitter[0] || config.mono_jitter[1] || config.mono_jitter[2]) ++draws;
    unsigned ordinal = 0;
    for (unsigned g = 0; g < config.jitter_groups; ++g) {
        const auto &group = groups[g];
        for (unsigned style = 0; style < (config.jitter_mode ? 1u : samples[group.first].styles); ++style)
            for (unsigned row = group.first; row < group.first + group.count; ++row) {
                ordinals[(unsigned long long)row * 4 + style] = ordinal; ordinal += draws;
            }
    }
}
__device__ void apply_vhlt_encoding_jitter(int *value, LMEncodeConfig config, unsigned ordinal, const unsigned *draws) {
    float maximum = config.jitter_mode == 2 ? 0x1p31f : 32767.f;
    if (config.colour_jitter[0] || config.colour_jitter[1] || config.colour_jitter[2])
        for (unsigned c = 0; c < 3; ++c) {
            unsigned draw = config.jitter_mode == 2 ? draws[c] : encoding_jitter_random(config.jitter_seed, ordinal++);
            float ratio = __fdiv_rn(__uint2float_rn(draw), maximum);
            double noise = __dmul_rn((double)config.colour_jitter[c], __dsub_rn((double)ratio, .5));
            // VL34's lbi is integer: each compound assignment truncates before
            // the next noise term. Color uses double, mono uses float.
            value[c] = __double2int_rz(__dadd_rn((double)value[c], noise));
        }
    if (config.mono_jitter[0] || config.mono_jitter[1] || config.mono_jitter[2]) {
        unsigned draw = config.jitter_mode == 2 ? draws[3] : encoding_jitter_random(config.jitter_seed, ordinal);
        float ratio = __fdiv_rn(__uint2float_rn(draw), maximum);
        float noise = __double2float_rn(__dsub_rn((double)ratio, .5));
        for (unsigned c = 0; c < 3; ++c)
            value[c] = __float2int_rz(__fadd_rn(__int2float_rn(value[c]), __fmul_rn(config.mono_jitter[c], noise)));
    }
}

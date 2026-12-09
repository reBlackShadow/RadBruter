// VHLT's original blur traversal, wall-bleed rejection and normal correction.
// Each sample preserves s/t order; each color accumulates separately rounded
// products. The final reciprocal and scaling use the native double expression.
__device__ unsigned native_filter_flags(const LMNativeFilterConfig &c, const unsigned *flags,
                                        int center_s, int center_t, int ds, int dt) {
    unsigned result = flags[(center_s + ds) + size_t(c.grid_width) * (center_t + dt)];
    int coord[2] = {ds, dt};
    int axis = abs(ds) >= abs(dt) ? 0 : 1;
    int sign = coord[axis] >= 0 ? 1 : -1;
    bool blocked1 = false, blocked2 = false;
    for (int distance = 1; distance < abs(coord[axis]); ++distance) {
        int test1[2], test2[2];
        test1[axis] = test2[axis] = sign * distance;
        double intercept = __ddiv_rn(__dmul_rn((double)coord[1 - axis], (double)test1[axis]),
                                     (double)coord[axis]);
        test1[1 - axis] = (int)floor(__dadd_rn(intercept, .01));
        test2[1 - axis] = (int)ceil(__dadd_rn(intercept, -.01));
        unsigned a = flags[(center_s + test1[0]) + size_t(c.grid_width) * (center_t + test1[1])];
        unsigned b = flags[(center_s + test2[0]) + size_t(c.grid_width) * (center_t + test2[1])];
        blocked1 |= (a & 1u) != 0;
        blocked2 |= (b & 1u) != 0;
    }
    if (blocked1 && blocked2) result |= 4u;
    return result;
}
__device__ double native_filter_interval(float half, int delta) {
    float high = __fsub_rn(half, (float)delta);
    float low = __fsub_rn(-half, (float)delta);
    double upper = (double)high < .5 ? (double)high : .5;
    double lower = (double)low > -.5 ? (double)low : -.5;
    return __dadd_rn(upper, -lower);
}
__device__ void prepare_native_filter_sample(const float *normals, const unsigned *flags,
                                                 LMNativeFilterConfig c, unsigned *indices,
                                                 float *weights, float *totals, unsigned sample) {
    unsigned diameter = 2 * c.side + 1, window = diameter * diameter;
    size_t first = size_t(sample) * window;
    int center_s = (sample % c.sample_width) * c.density + c.offset;
    int center_t = (sample / c.sample_width) * c.density + c.offset;
    size_t center = (center_s + size_t(c.grid_width) * center_t) * 3;
    float half = __double2float_rn(__dmul_rn(__dmul_rn(.5, (double)c.blur), (double)c.density));
    totals[sample] = 0;
    for (unsigned pass = 0; pass < 2; ++pass) {
        float total = 0;
        unsigned n = 0;
        for (int ds = -(int)c.side; ds <= (int)c.side; ++ds)
            for (int dt = -(int)c.side; dt <= (int)c.side; ++dt, ++n) {
                indices[first + n] = ~0u;
                if (c.bleedfix && !c.drawnudge) {
                    unsigned wall = native_filter_flags(c, flags, center_s, center_t, ds, dt);
                    if ((wall & 6u) || (!pass && (wall & 1u))) continue;
                }
                unsigned pos = center_s + ds + c.grid_width * (center_t + dt);
                size_t normal = size_t(pos) * 3;
                float dot = __fadd_rn(__fadd_rn(__fmul_rn(normals[normal], normals[center]),
                                               __fmul_rn(normals[normal + 1], normals[center + 1])),
                                      __fmul_rn(normals[normal + 2], normals[center + 2]));
                float correction = dot > 0 ? __fmul_rn(dot, dot) : 0;
                float weight = __double2float_rn(__dmul_rn(native_filter_interval(half, ds),
                                                           native_filter_interval(half, dt)));
                weight = __fmul_rn(weight, correction);
                indices[first + n] = pos;
                weights[first + n] = weight;
                total = __fadd_rn(total, weight);
            }
        if (total > c.epsilon) {
            totals[sample] = total;
            return;
        }
        // The original clears every accumulated color after a failed pass.
    }
}
extern "C" __global__ void prepare_native_filter(const float *normals, const unsigned *flags,
    LMNativeFilterConfig c, unsigned *indices, float *weights, float *totals) {
    unsigned sample = blockIdx.x * blockDim.x + threadIdx.x; if (sample >= c.samples) return;
    prepare_native_filter_sample(normals, flags, c, indices, weights, totals, sample);
}
__device__ void accumulate_native_filter_component(const float *light, LMNativeFilterConfig c,
                                                     const unsigned *indices, const float *weights,
                                                     const float *totals, float *result, size_t task) {
    size_t stride = size_t(c.styles) * 3;
    unsigned sample = unsigned(task / stride), component = unsigned(task % stride);
    float sum = 0;
    if (totals[sample] > 0) {
        unsigned diameter = 2 * c.side + 1, window = diameter * diameter;
        size_t first = size_t(sample) * window;
        for (unsigned n = 0; n < window; ++n) {
            unsigned pos = indices[first + n];
            if (pos != ~0u)
                sum = __fadd_rn(sum, __fmul_rn(weights[first + n], light[size_t(pos) * stride + component]));
        }
        sum = __double2float_rn(__dmul_rn((double)sum, __ddiv_rn(1.0, (double)totals[sample])));
    }
    result[task] = sum;
}
extern "C" __global__ void accumulate_native_filter(const float *light, LMNativeFilterConfig c,
    const unsigned *indices, const float *weights, const float *totals, float *result) {
    size_t task = size_t(blockIdx.x) * blockDim.x + threadIdx.x; if (task >= size_t(c.samples) * c.styles * 3) return;
    accumulate_native_filter_component(light, c, indices, weights, totals, result, task);
}
extern "C" __global__ void prepare_vhlt_filter_batch(const LMVhltFilterFeedbackJob *jobs, unsigned count,
    const float *normals, const unsigned *flags, unsigned *indices, float *weights, float *totals, unsigned long long samples) {
    unsigned long long sample = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; if (sample >= samples) return;
    unsigned low = 0, high = count;
    while (low < high) {
        unsigned middle = low + (high - low) / 2;
        if (sample >= jobs[middle].totals + jobs[middle].filter.samples) low = middle + 1; else high = middle;
    }
    const auto &job = jobs[low];
    prepare_native_filter_sample(normals + job.normal, flags + job.flags, job.filter, indices + job.weights,
        weights + job.weights, totals + job.totals, (unsigned)(sample - job.totals));
}
extern "C" __global__ void accumulate_vhlt_filter_batch(const LMVhltFilterFeedbackJob *jobs, unsigned count,
    const float *light, const unsigned *indices, const float *weights, const float *totals, float *result, unsigned long long components) {
    unsigned long long component = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; if (component >= components) return;
    unsigned low = 0, high = count;
    while (low < high) {
        unsigned middle = low + (high - low) / 2;
        if (component >= jobs[middle].output + (unsigned long long)jobs[middle].filter.samples * jobs[middle].filter.styles * 3) low = middle + 1; else high = middle;
    }
    const auto &job = jobs[low];
    accumulate_native_filter_component(light + job.light, job.filter, indices + job.weights, weights + job.weights,
        totals + job.totals, result + job.output, (size_t)(component - job.output));
}

__device__ unsigned native_feedback_clean(float *points, unsigned count, float epsilon) {
    for (unsigned i = 0; i < count;) {
        float a[3], b[3];
        for (unsigned c = 0; c < 3; ++c) {
            a[c] = __fsub_rn(points[i * 3 + c], points[((i + count - 1) % count) * 3 + c]);
            b[c] = __fsub_rn(points[((i + 1) % count) * 3 + c], points[i * 3 + c]);
        }
        float ab = direct_dot(a, b), aa = direct_dot(a, a), bb = direct_dot(b, b);
        float epsilon2 = __fmul_rn(epsilon, epsilon);
        float limit = __fsub_rn(__fmul_rn(aa, bb),
            __fmul_rn(epsilon2, __fadd_rn(__fadd_rn(aa, bb), epsilon2)));
        if (__fmul_rn(ab, ab) >= limit) {
            --count;
            for (unsigned j = i; j < count; ++j)
                for (unsigned c = 0; c < 3; ++c) points[j * 3 + c] = points[(j + 1) * 3 + c];
            i = 0;
        } else ++i;
    }
    return count;
}
__device__ float native_feedback_distance(const float *point, unsigned axis, float sign, float distance) {
    float normal[3] = {0, 0, 0}; normal[axis] = sign;
    return __fsub_rn(direct_dot(point, normal), distance);
}
__device__ int native_feedback_side(float value, float epsilon) {
    return value > epsilon ? 0 : value < -epsilon ? 1 : 2;
}
__device__ unsigned native_feedback_clip(const float *input, unsigned count, unsigned axis,
    float sign, float distance, float epsilon, float *output, unsigned capacity, unsigned *errors) {
    unsigned front = 0, back = 0;
    for (unsigned i = 0; i < count; ++i) {
        int side = native_feedback_side(native_feedback_distance(input + i * 3, axis, sign, distance), epsilon);
        front += side == 0; back += side == 1;
    }
    if (!front) return 0;
    if (!back) {
        for (unsigned i = 0; i < count * 3; ++i) output[i] = input[i];
        return count;
    }
    unsigned size = 0;
    for (unsigned i = 0; i < count; ++i) {
        const float *a = input + i * 3, *b = input + ((i + 1) % count) * 3;
        float da = native_feedback_distance(a, axis, sign, distance);
        float db = native_feedback_distance(b, axis, sign, distance);
        int side = native_feedback_side(da, epsilon), next = native_feedback_side(db, epsilon);
        if (side == 2 || side == 0) {
            if (size >= capacity) { atomicOr(errors, 1u); return 0; }
            for (unsigned c = 0; c < 3; ++c) output[size * 3 + c] = a[c];
            ++size;
            if (side == 2) continue;
        }
        if (next == 2 || next == side) continue;
        if (size >= capacity) { atomicOr(errors, 1u); return 0; }
        float fraction = __fdiv_rn(da, __fsub_rn(da, db));
        for (unsigned c = 0; c < 3; ++c)
            output[size * 3 + c] = c == axis ? (sign == 1 ? distance : -distance) :
                __fadd_rn(a[c], __fmul_rn(fraction, __fsub_rn(b[c], a[c])));
        ++size;
    }
    return native_feedback_clean(output, size, epsilon);
}
__device__ float native_feedback_area(const float *points, unsigned count) {
    float total = 0;
    for (unsigned i = 2; i < count; ++i) {
        float a[3], b[3], cross[3];
        for (unsigned c = 0; c < 3; ++c) {
            a[c] = __fsub_rn(points[(i - 1) * 3 + c], points[c]);
            b[c] = __fsub_rn(points[i * 3 + c], points[c]);
        }
        native_cross(a, b, cross);
        total = __double2float_rn(__dadd_rn((double)total, __dmul_rn(.5, native_interp_length(cross))));
    }
    return __fdiv_rn(total, 256.f);
}
__device__ void collect_native_feedback_patch(LMNativeFeedbackPatch *patches,
    const float *vertices, const float *light, const unsigned char *styles,
    LMNativeFeedbackConfig c, float *workspace, unsigned *errors,
    unsigned sample_first, unsigned sample_count, unsigned id) {
    auto &patch = patches[id];
    float epsilon = __double2float_rn(c.epsilon);
    float *original = workspace + size_t(id) * c.capacity * 9;
    float *first = original + c.capacity * 3, *second = first + c.capacity * 3;
    for (unsigned i = 0; i < patch.count; ++i) {
        original[i * 3] = original[i * 3 + 1] = original[i * 3 + 2] = 0;
        for (unsigned channel = 0; channel < 3; ++channel) {
            float delta = __fsub_rn(__fsub_rn(vertices[(patch.first + i) * 3 + channel],
                                             c.face_offset[channel]), c.texorg[channel]);
            for (unsigned axis = 0; axis < 2; ++axis)
                original[i * 3 + axis] = __fadd_rn(original[i * 3 + axis], __fmul_rn(delta, c.worldtotex[axis][channel]));
        }
    }
    unsigned original_count = native_feedback_clean(original, patch.count, epsilon);
    for (unsigned sample = sample_first; sample < sample_first + sample_count; ++sample) {
        float centers[2] = {(float)(c.texmins[0] * 16 + int(sample % c.width) * 16),
                            (float)(c.texmins[1] * 16 + int(sample / c.width) * 16)};
        for (unsigned i = 0; i < original_count * 3; ++i) first[i] = original[i];
        float *input = first, *output = second;
        unsigned count = original_count;
        for (unsigned plane = 0; plane < 4 && count; ++plane) {
            unsigned axis = plane / 2; float sign = plane % 2 ? -1.f : 1.f;
            float distance = plane % 2 ? -__fadd_rn(centers[axis], 8.f) : __fsub_rn(centers[axis], 8.f);
            count = native_feedback_clip(input, count, axis, sign, distance, epsilon, output, c.capacity, errors);
            float *swap = input; input = output; output = swap;
        }
        if (!count) continue;
        float area = native_feedback_area(input, count);
        patch.samples = __fadd_rn(patch.samples, area);
        for (unsigned slot = 0; slot < c.styles; ++slot) {
            unsigned style = styles[slot], dest = 0;
            while (dest < 64 && patch.styles[dest] != 255 && patch.styles[dest] != style) ++dest;
            if (dest == 64) { atomicOr(errors, 2u); continue; }
            patch.styles[dest] = style;
            for (unsigned channel = 0; channel < 3; ++channel)
                patch.samplelight[dest][channel] = __fadd_rn(patch.samplelight[dest][channel],
                    __fmul_rn(area, light[(size_t(sample) * c.styles + slot) * 3 + channel]));
        }
    }
    if (sample_first + sample_count != c.samples) return;
    if ((double)patch.samples <= __dmul_rn(c.epsilon, c.epsilon)) patch.samples = 0;
    if (patch.samples) {
        float inverse = __fdiv_rn(1.f, patch.samples);
        for (unsigned slot = 0; slot < 64 && patch.styles[slot] != 255; ++slot)
            for (unsigned channel = 0; channel < 3; ++channel)
                patch.direct[slot][channel] = __fadd_rn(patch.direct[slot][channel],
                    __fmul_rn(patch.samplelight[slot][channel], inverse));
    }
}
extern "C" __global__ void collect_native_feedback(LMNativeFeedbackPatch *patches,
    const float *vertices, const float *light, const unsigned char *styles, LMNativeFeedbackConfig c,
    float *workspace, unsigned *errors, unsigned sample_first, unsigned sample_count) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x; if (id >= c.patches) return;
    collect_native_feedback_patch(patches, vertices, light, styles, c, workspace, errors, sample_first, sample_count, id);
}
extern "C" __global__ void collect_vhlt_feedback_batch(const LMVhltFilterFeedbackJob *jobs, unsigned count,
    LMNativeFeedbackPatch *patches, const float *vertices, const float *light, const unsigned char *styles,
    float *workspace, unsigned *errors, unsigned long long patch_count, unsigned sample_first) {
    unsigned long long id = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; if (id >= patch_count) return;
    unsigned low = 0, high = count;
    while (low < high) {
        unsigned middle = low + (high - low) / 2;
        if (id >= jobs[middle].patches + jobs[middle].feedback.patches) low = middle + 1; else high = middle;
    }
    const auto &job = jobs[low]; if (sample_first >= job.feedback.samples) return;
    unsigned samples = job.feedback.samples - sample_first; if (samples > 128) samples = 128;
    collect_native_feedback_patch(patches + job.patches, vertices + job.vertices, light + job.output, styles + job.styles,
        job.feedback, workspace + job.workspace, errors, sample_first, samples, (unsigned)(id - job.patches));
}

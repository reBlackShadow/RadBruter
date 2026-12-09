// Recovery models use double precision. Independent samples/columns are parallel;
// ordered sums and the consensus sweep preserve the reference operation order.
extern "C" __global__ void recovery_difference(const double *base, const double *plus,
    const double *minus, LMRecoveryMathConfig config, double *output, unsigned *errors) {
    unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= config.rows) return;
    unsigned first = config.channel < 3 ? config.channel : 0;
    unsigned end = config.channel < 3 ? config.channel + 1 : 3;
    for (unsigned c = first; c < end; ++c) {
        unsigned long long index = (unsigned long long)row * 3 + c;
        double value;
        if (config.flags == 3) {
            double a = __ddiv_rn(__dmul_rn(config.negative[c], __dsub_rn(plus[index], base[index])), config.positive[c]);
            double b = __ddiv_rn(__dmul_rn(config.positive[c], __dsub_rn(base[index], minus[index])), config.negative[c]);
            value = __ddiv_rn(__dadd_rn(a, b), __dadd_rn(config.positive[c], config.negative[c]));
        } else if (config.flags == 1) value = __ddiv_rn(__dsub_rn(plus[index], base[index]), config.positive[c]);
        else value = __ddiv_rn(__dsub_rn(base[index], minus[index]), config.negative[c]);
        if (!isfinite(value)) atomicOr(errors, 1u);
        output[config.channel < 3 ? row : index] = value;
    }
}
extern "C" __global__ void recovery_scale(const double *input, const double *scale,
    LMRecoveryMathConfig config, double *output, unsigned *errors) {
    unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long count = (unsigned long long)config.rows * config.columns;
    if (index >= count) return;
    double value = __dmul_rn(input[index], scale[index / config.rows]);
    if (!isfinite(value)) atomicOr(errors, 1u);
    output[index] = value;
}
extern "C" __global__ void recovery_match(const double *base, const double *actual,
    const double *m0, const double *m1, const double *m2, const double *values,
    const double *origin, LMRecoveryMathConfig config, unsigned *result, unsigned *errors) {
    unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= config.rows) return;
    const double *matrices[3] = {m0, m1, m2};
    for (unsigned c = 0; c < 3; ++c) {
        double sum = 0;
        for (unsigned j = 0; j < config.columns; ++j) {
            double delta = __dsub_rn(values[j * 3 + c], origin[j * 3 + c]);
            sum = __dadd_rn(sum, __dmul_rn(matrices[c][(unsigned long long)j * config.rows + row], delta));
        }
        unsigned long long index = (unsigned long long)row * 3 + c;
        double predicted = __dadd_rn(base[index], sum);
        double tolerance = __dadd_rn(__dmul_rn(fabs(actual[index]), 4e-6), 1e-4);
        if (!isfinite(predicted) || !isfinite(actual[index])) atomicOr(errors, 1u);
        if (fabs(__dsub_rn(predicted, actual[index])) > tolerance) atomicOr(result, 1u);
    }
}
extern "C" __global__ void recovery_encoder(LMRecoveryEncoding config, LMRecoveryEncoder *output) {
    if (blockIdx.x || threadIdx.x) return;
    LMRecoveryEncoder result{};
    result.cap = __longlong_as_double(0x7ff0000000000000LL); result.supported = 1;
    for (unsigned c = 0; c < 3; ++c) {
        result.scale[c] = config.scale[c];
        result.supported &= config.gamma[c] > 0 && config.scale[c] > 0 && config.gamma[c] == config.gamma[0];
        for (unsigned q = 1; q < 256; ++q) {
            double value = __dsub_rn((double)q, config.rounding);
            if (value < 0) value = 0;
            result.cut[c][q] = __dmul_rn(256.0, pow(__ddiv_rn(value, 256.0), __ddiv_rn(1.0, config.gamma[c])));
        }
        result.cut[c][256] = __longlong_as_double(0x7ff0000000000000LL);
    }
    double minimum = floor(__dadd_rn(config.minimum, config.rounding));
    result.minimum = minimum <= 0 ? 0 : minimum >= 255 ? 255 : (unsigned)minimum;
    if (config.preclip >= 0) result.cap = config.preclip;
    if (config.postclip >= 0) {
        double value = __dmul_rn(256.0, pow(__ddiv_rn(config.postclip, 256.0), __ddiv_rn(1.0, config.gamma[0])));
        if (value < result.cap) result.cap = value;
    }
    *output = result;
}
extern "C" __global__ void recovery_residual(const double *base, const double *target,
    const double *m0, const double *m1, const double *m2, const double *values,
    LMRecoveryEncoding encoding, LMRecoveryMathConfig config, double *output, unsigned *errors) {
    unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= config.rows) return;
    const double *matrices[3] = {m0, m1, m2};
    for (unsigned c = 0; c < 3; ++c) {
        unsigned long long index = (unsigned long long)row * 3 + c;
        double value = __dadd_rn(target[index], .5), decoded;
        if (!config.flags) decoded = __ddiv_rn(__dmul_rn(value, value), __dmul_rn(256.0, encoding.scale[c]));
        else {
            value = __dsub_rn(value, encoding.rounding);
            value = __ddiv_rn(value, 256.0); if (value < 0) value = 0;
            decoded = __ddiv_rn(__dmul_rn(256.0, pow(value, __ddiv_rn(1.0, encoding.gamma[c]))), encoding.scale[c]);
        }
        double sum = 0;
        for (unsigned j = 0; j < config.columns; ++j)
            sum = __dadd_rn(sum, __dmul_rn(matrices[c][(unsigned long long)j * config.rows + row], values[j * 3 + c]));
        double result = __dmul_rn(__dsub_rn(decoded, __dadd_rn(base[index], sum)), .5);
        if (!isfinite(result)) atomicOr(errors, 1u);
        output[index] = result;
    }
}
extern "C" __global__ void recovery_update(const double *base, const double *derivative,
    LMRecoveryMathConfig config, double *output, unsigned *errors) {
    unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= config.rows) return;
    for (unsigned c = 0; c < 3; ++c) {
        unsigned long long index = (unsigned long long)row * 3 + c;
        double value = base[index];
        if (c == config.channel) value = __dadd_rn(value, __dmul_rn(derivative[row], config.positive[0]));
        if (!isfinite(value)) atomicOr(errors, 1u);
        output[index] = value;
    }
}
extern "C" __global__ void recovery_quality_rows(const double *bytes, const double *target,
    const unsigned char *flags, const double *previous, unsigned rows,
    LMRecoveryTotals *partial, unsigned *errors) {
    __shared__ LMRecoveryTotals shared[256];
    unsigned tid = threadIdx.x, row = blockIdx.x * 256 + tid;
    LMRecoveryTotals value{};
    if (row < rows) for (unsigned c = 0; c < 3; ++c) {
        unsigned long long index = (unsigned long long)row * 3 + c;
        double sample = bytes[index], reference = target[index];
        if (!isfinite(sample) || !isfinite(reference) || sample < 0 || sample > 255 || reference < 0 || reference > 255 ||
            sample != floor(sample) || reference != floor(reference)) { atomicOr(errors, 1u); continue; }
        unsigned error = (unsigned)fabs(__dsub_rn(sample, reference));
        ++value.value[0]; value.value[1] += error; value.value[2] += error < 3 ? error : 3;
        value.value[3] += error * error; value.value[4] += error == 0; value.value[5] += error <= 2;
        if (flags[row] & 1) {
            ++value.value[6]; value.value[7] += error == 0; value.value[8] += error;
            if (flags[row] & 2) { ++value.value[9]; value.value[10] += error; value.value[11] += error < 3 ? error : 3; }
            else { ++value.value[12]; value.value[13] += error; }
        }
        if (previous) {
            double old = previous[index];
            if (!isfinite(old) || old < 0 || old > 255 || old != floor(old)) atomicOr(errors, 1u);
            double increase = __dsub_rn((double)error, fabs(__dsub_rn(old, reference)));
            unsigned long long shifted = (unsigned long long)__dadd_rn(increase, 255.0);
            if (shifted > value.value[14]) value.value[14] = shifted;
        }
    }
    shared[tid] = value; __syncthreads();
    for (unsigned step = 128; step; step >>= 1) {
        if (tid < step) {
            for (unsigned j = 0; j < 14; ++j) shared[tid].value[j] += shared[tid + step].value[j];
            if (shared[tid + step].value[14] > shared[tid].value[14]) shared[tid].value[14] = shared[tid + step].value[14];
        }
        __syncthreads();
    }
    if (!tid) partial[blockIdx.x] = shared[0];
}
extern "C" __global__ void recovery_quality_finish(const LMRecoveryTotals *partial,
    unsigned blocks, unsigned comparison, LMRecoveryQuality *output) {
    if (blockIdx.x || threadIdx.x) return;
    LMRecoveryTotals sums{};
    for (unsigned i = 0; i < blocks; ++i) {
        for (unsigned j = 0; j < 14; ++j) sums.value[j] += partial[i].value[j];
        if (partial[i].value[14] > sums.value[14]) sums.value[14] = partial[i].value[14];
    }
    const auto *v = sums.value;
    double count = v[0] ? (double)v[0] : 1, style = v[6] ? (double)v[6] : 1;
    double train = v[9] ? (double)v[9] : 1, heldout = v[12] ? (double)v[12] : 1;
    LMRecoveryQuality result{};
    result.mae = __ddiv_rn((double)v[1], count); result.capped = __ddiv_rn((double)v[2], count);
    result.rmse = __dsqrt_rn(__ddiv_rn((double)v[3], count));
    result.exact = __ddiv_rn((double)v[4], count); result.within2 = __ddiv_rn((double)v[5], count);
    result.train_mae = __ddiv_rn((double)v[10], train); result.train_capped = __ddiv_rn((double)v[11], train);
    result.heldout_mae = __ddiv_rn((double)v[13], heldout);
    result.style0_exact = __ddiv_rn((double)v[7], style); result.style0_mae = __ddiv_rn((double)v[8], style);
    result.max_increase = comparison ? __dsub_rn((double)v[14], 255.0) : 0;
    result.style0_count = v[6]; result.style0_exact_count = v[7]; result.style0_absolute = v[8];
    *output = result;
}
__device__ unsigned recovery_byte(double value, unsigned channel, const LMRecoveryEncoder &encoder) {
    unsigned lo = 0, hi = 257;
    while (lo < hi) {
        unsigned mid = (lo + hi) / 2;
        if (value < encoder.cut[channel][mid]) hi = mid; else lo = mid + 1;
    }
    unsigned byte = lo ? lo - 1 : 0;
    return byte > encoder.minimum ? byte : encoder.minimum;
}
extern "C" __global__ void recovery_recipe_rows(const double *base, const double *d0,
    const double *d1, const double *d2, const double *candidates, const double *origin,
    const double *floor, const double *target, const unsigned char *flags,
    const LMRecoveryEncoder *encoder_pointer, unsigned rows, LMRecoveryScore *partial, unsigned *errors) {
    __shared__ LMRecoveryScore shared[256];
    unsigned tid = threadIdx.x, row = blockIdx.x * 256 + tid, candidate = blockIdx.y;
    LMRecoveryScore score{};
    const auto &encoder = *encoder_pointer;
    if (row < rows && (flags[row] & 1)) {
        const double *derivative[3] = {d0, d1, d2};
        double linear[3], peak = 0;
        for (unsigned c = 0; c < 3; ++c) {
            double delta = __dsub_rn(candidates[candidate * 3 + c], origin[c]);
            double raw = __dadd_rn(base[(unsigned long long)row * 3 + c], __dmul_rn(derivative[c][row], delta));
            double minimum = floor[row] > 0 ? floor[row] : 0;
            linear[c] = __dmul_rn(raw, encoder.scale[c]);
            if (linear[c] < minimum) linear[c] = minimum;
            if (linear[c] > peak) peak = linear[c];
            if (!isfinite(raw) || !isfinite(floor[row])) atomicOr(errors, 1u);
        }
        if (peak > encoder.cap) {
            double factor = __ddiv_rn(encoder.cap, peak);
            for (unsigned c = 0; c < 3; ++c) linear[c] = __dmul_rn(linear[c], factor);
        }
        for (unsigned c = 0; c < 3; ++c) {
            double reference_value = target[(unsigned long long)row * 3 + c];
            if (!isfinite(reference_value) || reference_value < 0 || reference_value > 255 || reference_value != trunc(reference_value)) {
                atomicOr(errors, 1u); continue;
            }
            unsigned reference = (unsigned)reference_value;
            bool exact = reference >= encoder.minimum && (reference == encoder.minimum || linear[c] >= encoder.cut[c][reference]) &&
                         linear[c] < encoder.cut[c][reference + 1];
            score.exact += exact;
            if (!exact) { int error = (int)recovery_byte(linear[c], c, encoder) - (int)reference; score.absolute += error < 0 ? -error : error; }
        }
    }
    shared[tid] = score; __syncthreads();
    for (unsigned step = 128; step; step >>= 1) {
        if (tid < step) { shared[tid].exact += shared[tid + step].exact; shared[tid].absolute += shared[tid + step].absolute; }
        __syncthreads();
    }
    if (!tid) partial[(unsigned long long)candidate * gridDim.x + blockIdx.x] = shared[0];
}
extern "C" __global__ void recovery_recipe_finish(const LMRecoveryScore *partial,
    unsigned blocks, unsigned candidates, LMRecoveryScore *output) {
    unsigned candidate = blockIdx.x * blockDim.x + threadIdx.x;
    if (candidate >= candidates) return;
    LMRecoveryScore score{};
    for (unsigned i = 0; i < blocks; ++i) {
        const auto &value = partial[(unsigned long long)candidate * blocks + i];
        score.exact += value.exact; score.absolute += value.absolute;
    }
    output[candidate] = score;
}
__device__ bool recovery_event_less(const LMRecoveryEvent &a, const LMRecoveryEvent &b) {
    return a.point != b.point ? a.point < b.point : a.order < b.order;
}
__device__ void recovery_sample_interval(const LMRecoveryEncoder &encoder, const double *raw,
    double floor, unsigned moving, unsigned output, unsigned target, double &lo, double &hi) {
    lo = -__longlong_as_double(0x7ff0000000000000LL); hi = __longlong_as_double(0x7ff0000000000000LL);
    if (target < encoder.minimum) { lo = 1; hi = 0; return; }
    double lower = target == encoder.minimum ? 0 : encoder.cut[output][target], upper = encoder.cut[output][target + 1];
    double fixed[3], other_peak = 0;
    for (unsigned c = 0; c < 3; ++c) {
        fixed[c] = __dmul_rn(raw[c], encoder.scale[c]);
        double minimum = floor > 0 ? floor : 0;
        if (fixed[c] < minimum) fixed[c] = minimum;
        if (c != moving && fixed[c] > other_peak) other_peak = fixed[c];
    }
    double factor = other_peak > encoder.cap ? __ddiv_rn(encoder.cap, other_peak) : 1;
    if (moving == output) {
        if (lower > encoder.cap || upper <= 0 || factor <= 0) { lo = 1; hi = 0; return; }
        lo = __ddiv_rn(lower, factor);
        if (upper <= encoder.cap) hi = __ddiv_rn(upper, factor);
    } else {
        double maximum = __dmul_rn(fixed[output], factor);
        if (lower > maximum || upper <= 0) { lo = 1; hi = 0; return; }
        if (!isfinite(encoder.cap) || fixed[output] == 0) {
            if (!(maximum >= lower && maximum < upper)) { lo = 1; hi = 0; }
            return;
        }
        if (upper <= maximum) lo = __ddiv_rn(__dmul_rn(fixed[output], encoder.cap), upper);
        if (lower > 0) hi = __ddiv_rn(__dmul_rn(fixed[output], encoder.cap), lower);
    }
    if (floor < 0) floor = 0;
    if (hi <= floor) { lo = 1; hi = 0; return; }
    if (lo <= floor) lo = -__longlong_as_double(0x7ff0000000000000LL);
}
extern "C" __global__ void recovery_plateau_events(const double *raw, const double *floor,
    const double *target, const double *derivative, const unsigned char *flags,
    const LMRecoveryEncoder *encoder_pointer, LMRecoveryMathConfig config, LMRecoveryEvent *events, unsigned *errors) {
    unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= config.rows) return;
    const auto &encoder = *encoder_pointer;
    for (unsigned c = 0; c < 6; ++c) events[row * 6 + c] = {__longlong_as_double(0x7ff0000000000000LL), 0, row * 6 + c};
    double lower = config.positive[0], upper = config.negative[0];
    if (!(flags[row] & 1) || fabs(derivative[row]) * __dsub_rn(upper, lower) < 1e-10) return;
    if (!isfinite(derivative[row]) || !isfinite(floor[row])) { atomicOr(errors, 1u); return; }
    double slope = __dmul_rn(derivative[row], encoder.scale[config.channel]);
    for (unsigned c = 0; c < 3; ++c) {
        double reference = target[(unsigned long long)row * 3 + c];
        if (!isfinite(reference) || reference < 0 || reference > 255 || reference != trunc(reference) ||
            !isfinite(raw[(unsigned long long)row * 3 + c])) { atomicOr(errors, 1u); continue; }
        double lo, hi;
        recovery_sample_interval(encoder, raw + (unsigned long long)row * 3, floor[row], config.channel, c,
                                 (unsigned)reference, lo, hi);
        if (hi <= lo) continue;
        double origin = __dmul_rn(raw[(unsigned long long)row * 3 + config.channel], encoder.scale[config.channel]);
        double a = __ddiv_rn(__dsub_rn(lo, origin), slope), b = __ddiv_rn(__dsub_rn(hi, origin), slope);
        if (a > b) { double tmp = a; a = b; b = tmp; }
        if (a < lower) a = lower; if (b > upper) b = upper;
        if (a >= b || (a == lower && b == upper)) continue;
        if (!isfinite(a) || !isfinite(b)) { atomicOr(errors, 1u); continue; }
        events[row * 6 + c * 2] = {a, 1, row * 6 + c * 2};
        events[row * 6 + c * 2 + 1] = {b, -1, row * 6 + c * 2 + 1};
    }
}
extern "C" __global__ void recovery_compact_events(const LMRecoveryEvent *input,
    unsigned count, LMRecoveryEvent *output, unsigned *total) {
    unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count || !isfinite(input[index].point)) return;
    // Event order is restored by the sort's original ordinal tie-breaker.
    // Empty slots never participate in the reference maximum-overlap sweep.
    unsigned destination = atomicAdd(total, 1u);
    output[destination] = input[index];
}
extern "C" __global__ void recovery_sort_event_tiles(const LMRecoveryEvent *input,
    unsigned count, LMRecoveryEvent *output) {
    __shared__ LMRecoveryEvent tile[256];
    unsigned tid = threadIdx.x, index = blockIdx.x * 256 + tid;
    tile[tid] = index < count ? input[index] : LMRecoveryEvent{__longlong_as_double(0x7ff0000000000000LL), 0, index};
    __syncthreads();
    for (unsigned width = 2; width <= 256; width <<= 1) for (unsigned stride = width >> 1; stride; stride >>= 1) {
        unsigned other = tid ^ stride;
        if (other > tid) {
            bool ascending = !(tid & width);
            if (ascending ? recovery_event_less(tile[other], tile[tid]) : recovery_event_less(tile[tid], tile[other])) {
                LMRecoveryEvent swap = tile[tid]; tile[tid] = tile[other]; tile[other] = swap;
            }
        }
        __syncthreads();
    }
    output[index] = tile[tid];
}
extern "C" __global__ void recovery_merge_events(const LMRecoveryEvent *input,
    unsigned count, unsigned width, LMRecoveryEvent *output) {
    unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    unsigned group = index / (width * 2) * (width * 2), middle = group + width;
    unsigned end = group + width * 2; if (end > count) end = count;
    unsigned first = index < middle ? middle : group, last = index < middle ? end : middle;
    if (first > count) first = count; if (last > count) last = count;
    unsigned lo = first, hi = last;
    LMRecoveryEvent value = input[index];
    while (lo < hi) { unsigned mid = (lo + hi) / 2; if (recovery_event_less(input[mid], value)) lo = mid + 1; else hi = mid; }
    unsigned local = index < middle ? index - group : index - middle;
    output[group + local + lo - first] = value;
}
__device__ void recovery_plateau_segment(LMRecoveryPlateau &result, double previous, double end,
    int count, int &best) {
    if (end <= previous) return;
    if (previous <= 0 && end > 0) result.current = count;
    double distance = previous > 0 ? previous : end < 0 ? -end : 0;
    double old_distance = result.lo > 0 ? result.lo : result.hi < 0 ? -result.hi : 0;
    if (count > best || (count == best && distance < old_distance)) {
        best = count; result.lo = previous; result.hi = end;
    } else if (count == best && previous == result.hi) result.hi = end;
}
extern "C" __global__ void recovery_plateau_finish(const LMRecoveryEvent *events,
    unsigned count, double lower, double upper, LMRecoveryPlateau *output) {
    if (blockIdx.x || threadIdx.x) return;
    LMRecoveryPlateau result{lower, upper, 0, 0, 0, 1};
    unsigned valid = 0; while (valid < count && isfinite(events[valid].point)) ++valid;
    result.votes = (int)(valid / 2);
    if (!valid) { *output = result; return; }
    int active = 0, best = -1; double previous = lower;
    for (unsigned i = 0; i < valid;) {
        double point = events[i].point;
        recovery_plateau_segment(result, previous, point, active, best);
        do { active += events[i++].change; } while (i < valid && events[i].point == point);
        previous = point;
    }
    recovery_plateau_segment(result, previous, upper, active, best);
    result.support = best > 0 ? best : 0;
    result.limited = result.lo == lower || result.hi == upper;
    *output = result;
}

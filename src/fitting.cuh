__device__ __forceinline__ void fit_normalize(double *value, double jac[3][3], double limit) {
    unsigned peak = 0;
    double peak_value = value[0];
    if (value[1] > peak_value) { peak = 1; peak_value = value[1]; }
    if (value[2] > peak_value) { peak = 2; peak_value = value[2]; }
    if (limit < 0 || peak_value <= limit) return;
    double factor = __ddiv_rn(limit, peak_value), peak_jac[3];
    #pragma unroll
    for (unsigned c = 0; c < 3; ++c) peak_jac[c] = peak == 0 ? jac[0][c] : peak == 1 ? jac[1][c] : jac[2][c];
    #pragma unroll
    for (unsigned c = 0; c < 3; ++c) for (unsigned d = 0; d < 3; ++d)
        jac[c][d] = __dmul_rn(factor, __dsub_rn(jac[c][d], __dmul_rn(__ddiv_rn(value[c], peak_value), peak_jac[d])));
    #pragma unroll
    for (unsigned c = 0; c < 3; ++c) value[c] = __dmul_rn(value[c], factor);
}
// Each bit covers a parameter across 32 adjacent rows. All three channels
// must be zero before a warp can omit the corresponding products.
extern "C" __global__ void build_fitting_activity(const double *m0, const double *m1, const double *m2,
    unsigned rows, unsigned parameters, unsigned *activity) {
    unsigned row = blockIdx.x * blockDim.x + threadIdx.x, parameter = blockIdx.y;
    unsigned long long index = (unsigned long long)parameter * rows + row;
    bool active = row < rows && (m0[index] != 0 || m1[index] != 0 || m2[index] != 0);
    unsigned mask = __ballot_sync(0xffffffffu, active);
    if (!(threadIdx.x & 31) && row < rows && mask)
        atomicOr(activity + (unsigned long long)(row / 32) * ((parameters + 31) / 32) + parameter / 32,
                 1u << (parameter % 32));
}
template <bool Qrad, bool Memo, bool Sparse = false>
__device__ __forceinline__ void fitting_rows_body(const double *base, const double *target, const double *floor,
    const double *m0, const double *m1, const double *m2, const double *x, LMFitConfig config,
    double *losses, double *gradient, unsigned *errors, const LMFitSolveState *state,
    LMFitRowMemo *memo, const unsigned *activity = nullptr) {
    if (state && state->status) return;
    unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= config.rows) return;
    LMFitRowMemo *cached = Memo && memo ? memo + row : nullptr;
    const bool reusable = cached && state && state->evaluations;
    const double *matrix[3] = {m0, m1, m2};
    double value[3], jac[3][3]{};
    double lower = floor[row] > 1e-12 ? floor[row] : 1e-12;
    if (!isfinite(floor[row])) atomicOr(errors, 1u);
    double raw_values[3];
    #pragma unroll
    for (unsigned c = 0; c < 3; ++c) {
        double sum = 0;
        if (Sparse) {
            unsigned words = (config.parameters + 31) / 32;
            for (unsigned word = 0; word < words; ++word) {
                unsigned mask = activity[(unsigned long long)(row / 32) * words + word];
                while (mask) {
                    unsigned j = word * 32 + __ffs(mask) - 1;
                    sum = __dadd_rn(sum, __dmul_rn(matrix[c][(unsigned long long)j * config.rows + row], x[j * 3 + c]));
                    mask &= mask - 1;
                }
            }
        } else for (unsigned j = 0; j < config.parameters; ++j)
            sum = __dadd_rn(sum, __dmul_rn(matrix[c][(unsigned long long)j * config.rows + row], x[j * 3 + c]));
        double raw = __dadd_rn(base[(unsigned long long)row * 3 + c], sum);
        if (!isfinite(raw) || !isfinite(target[(unsigned long long)row * 3 + c])) atomicOr(errors, 1u);
        raw_values[c] = raw;
        raw = __dmul_rn(raw, config.scale[c]);
        value[c] = raw > lower ? raw : lower;
        jac[c][c] = raw > lower ? config.scale[c] : 0;
    }
    if (Sparse) {
        // Loss and gradient buffers retain the preceding evaluation. Identical
        // raw inputs under this solve's fixed encoder/objective reproduce all
        // later operations exactly. First evaluations always refresh the data.
        double *previous = losses + config.rows + (unsigned long long)row * 3;
        bool same = state && state->evaluations;
        for (unsigned c = 0; c < 3; ++c)
            same = same && __double_as_longlong(previous[c]) == __double_as_longlong(raw_values[c]);
        if (same) return;
        for (unsigned c = 0; c < 3; ++c) previous[c] = raw_values[c];
    }
    if (Qrad) {
        // QRAD's fitting encoder uses sqrt directly at its default gamma and
        // its own clipping derivative. Preserve that expression order instead
        // of routing it through the native compiler's general gamma/Jacobian
        // calculation; other -gamma values use the same power law.
        double scaled[3], local[3], result[3], loss = 0, weighted = 0;
        unsigned peak_channel = 0;
        #pragma unroll
        for (unsigned c = 0; c < 3; ++c) {
            double v = __dmul_rn(raw_values[c], config.scale[c]);
            scaled[c] = v > lower ? v : lower;
        }
        double peak = scaled[0];
        if (scaled[1] > peak) { peak_channel = 1; peak = scaled[1]; }
        if (scaled[2] > peak) { peak_channel = 2; peak = scaled[2]; }
        double factor = __ddiv_rn(255.0, peak);
        if (factor > 1) factor = 1;
        #pragma unroll
        for (unsigned c = 0; c < 3; ++c) {
            double clipped = __dmul_rn(scaled[c], factor);
            double term;
            if (reusable && cached->input[c] == clipped) {
                term = cached->loss[c]; local[c] = cached->local[c];
            } else {
                const double power = config.gamma[c];
                const bool root = power == .5;
                double prediction = root ? __dmul_rn(16.0, __dsqrt_rn(clipped))
                                         : __dmul_rn(256.0, pow(__ddiv_rn(clipped, 256.0), power));
                double difference = __dsub_rn(prediction, target[(unsigned long long)row * 3 + c]);
                double residual;
                if (config.interval) {
                    double lo = __dsub_rn(difference, config.margin);
                    double hi = __dadd_rn(__dsub_rn(difference, 1.0), config.margin);
                    residual = __dadd_rn(lo < 0 ? lo : 0, hi > 0 ? hi : 0);
                } else residual = __dsub_rn(difference, .5);
                double z = __ddiv_rn(residual, config.width), squared = __dmul_rn(z, z), derivative;
                if (config.cauchy) {
                    term = __dmul_rn(__dmul_rn(__dmul_rn(.5, config.width), config.width), log1p(squared));
                    derivative = __ddiv_rn(residual, __dadd_rn(1.0, squared));
                } else {
                    double r = __dsqrt_rn(__dadd_rn(1.0, squared));
                    term = __dmul_rn(__dmul_rn(config.width, config.width), __dsub_rn(r, 1.0));
                    derivative = __ddiv_rn(residual, r);
                }
                local[c] = root ? __ddiv_rn(__dmul_rn(derivative, 8.0), __dsqrt_rn(clipped))
                                : __dmul_rn(__dmul_rn(derivative, power), pow(__ddiv_rn(clipped, 256.0), __dsub_rn(power, 1.0)));
                if (cached) { cached->input[c] = clipped; cached->loss[c] = term; cached->local[c] = local[c]; }
            }
            loss = __dadd_rn(loss, term);
            weighted = __dadd_rn(weighted, __dmul_rn(local[c], scaled[c]));
            result[c] = __dmul_rn(local[c], factor);
        }
        if (peak > 255) {
            double correction = __dmul_rn(__ddiv_rn(factor, peak), weighted);
            #pragma unroll
            for (unsigned c = 0; c < 3; ++c) if (c == peak_channel) result[c] = __dsub_rn(result[c], correction);
        }
        #pragma unroll
        for (unsigned c = 0; c < 3; ++c) {
            double scale = __dmul_rn(raw_values[c], config.scale[c]) > lower ? __ddiv_rn(config.scale[c], (double)(config.rows * 3)) : 0;
            double g = __dmul_rn(result[c], scale);
            gradient[(unsigned long long)row * 3 + c] = g;
            if (!isfinite(g)) atomicOr(errors, 1u);
        }
        losses[row] = loss;
        if (!isfinite(loss)) atomicOr(errors, 1u);
        return;
    }
    fit_normalize(value, jac, config.preclip);
    #pragma unroll
    for (unsigned c = 0; c < 3; ++c) {
        double input = __ddiv_rn(value[c], 256.0);
        double slope;
        if (reusable && cached->input[c] == input) {
            slope = cached->slope[c]; value[c] = cached->encoded[c];
        } else {
            slope = __dmul_rn(config.gamma[c], pow(input, __dsub_rn(config.gamma[c], 1.0)));
            value[c] = __dmul_rn(256.0, pow(input, config.gamma[c]));
            if (cached) { cached->input[c] = input; cached->encoded[c] = value[c]; cached->slope[c] = slope; }
        }
        #pragma unroll
        for (unsigned d = 0; d < 3; ++d) jac[c][d] = __dmul_rn(jac[c][d], slope);
    }
    fit_normalize(value, jac, config.postclip);
    double local[3], loss = 0;
    #pragma unroll
    for (unsigned c = 0; c < 3; ++c) {
        if (value[c] < config.minimum || value[c] > 255.0) {
            value[c] = value[c] < config.minimum ? config.minimum : 255.0;
            for (unsigned d = 0; d < 3; ++d) jac[c][d] = 0;
        }
        double term;
        if (reusable && cached->value[c] == value[c]) {
            term = cached->loss[c]; local[c] = cached->local[c];
        } else {
            double expected = __dsub_rn(target[(unsigned long long)row * 3 + c], config.rounding);
            double difference = __dsub_rn(value[c], expected), residual;
            if (config.interval) {
                double low = __dsub_rn(difference, config.margin);
                double high = __dadd_rn(__dsub_rn(difference, 1.0), config.margin);
                residual = __dadd_rn(low < 0 ? low : 0, high > 0 ? high : 0);
            } else residual = __dsub_rn(difference, .5);
            double z = __ddiv_rn(residual, config.width), squared = __dmul_rn(z, z);
            if (config.cauchy) {
                term = __dmul_rn(__dmul_rn(__dmul_rn(.5, config.width), config.width), log1p(squared));
                local[c] = __ddiv_rn(residual, __dadd_rn(1.0, squared));
            } else {
                double r = __dsqrt_rn(__dadd_rn(1.0, squared));
                term = __dmul_rn(__dmul_rn(config.width, config.width), __dsub_rn(r, 1.0));
                local[c] = __ddiv_rn(residual, r);
            }
            if (cached) { cached->value[c] = value[c]; cached->loss[c] = term; cached->local[c] = local[c]; }
        }
        loss = __dadd_rn(loss, term);
    }
    losses[row] = loss;
    if (!isfinite(loss)) atomicOr(errors, 1u);
    #pragma unroll
    for (unsigned d = 0; d < 3; ++d) {
        double sum = 0;
        #pragma unroll
        for (unsigned c = 0; c < 3; ++c)
            sum = __dadd_rn(sum, __ddiv_rn(__dmul_rn(local[c], jac[c][d]), (double)(config.rows * 3)));
        gradient[(unsigned long long)row * 3 + d] = sum;
        if (!isfinite(sum)) atomicOr(errors, 1u);
    }
}
#define LM_FIT_ROW_ARGUMENTS const double *base, const double *target, const double *floor, \
    const double *m0, const double *m1, const double *m2, const double *x, LMFitConfig config, \
    double *losses, double *gradient, unsigned *errors, const LMFitSolveState *state, LMFitRowMemo *memo
#define LM_FIT_ROW_VALUES base, target, floor, m0, m1, m2, x, config, losses, gradient, errors, state, memo
extern "C" __global__ void fitting_rows(LM_FIT_ROW_ARGUMENTS) {
    if (config.qrad) fitting_rows_body<true, false>(LM_FIT_ROW_VALUES);
    else fitting_rows_body<false, false>(LM_FIT_ROW_VALUES);
}
extern "C" __global__ void fitting_rows_qrad(LM_FIT_ROW_ARGUMENTS) { fitting_rows_body<true, false>(LM_FIT_ROW_VALUES); }
extern "C" __global__ void fitting_rows_qrad_memo(LM_FIT_ROW_ARGUMENTS) { fitting_rows_body<true, true>(LM_FIT_ROW_VALUES); }
extern "C" __global__ void fitting_rows_native(LM_FIT_ROW_ARGUMENTS) { fitting_rows_body<false, false>(LM_FIT_ROW_VALUES); }
extern "C" __global__ void fitting_rows_native_memo(LM_FIT_ROW_ARGUMENTS) { fitting_rows_body<false, true>(LM_FIT_ROW_VALUES); }
extern "C" __global__ void fitting_rows_native_sparse(LM_FIT_ROW_ARGUMENTS, const unsigned *activity) {
    fitting_rows_body<false, false, true>(LM_FIT_ROW_VALUES, activity);
}
extern "C" __global__ void fitting_rows_native_sparse_memo(LM_FIT_ROW_ARGUMENTS, const unsigned *activity) {
    fitting_rows_body<false, true, true>(LM_FIT_ROW_VALUES, activity);
}
#undef LM_FIT_ROW_ARGUMENTS
#undef LM_FIT_ROW_VALUES
extern "C" __global__ void fitting_reduce(const double *losses, const double *gradient,
    const double *m0, const double *m1, const double *m2, unsigned rows, double *partial,
    const LMFitSolveState *state) {
    if (state && state->status) return;
    unsigned component = blockIdx.y, thread = threadIdx.x;
    const double *matrix[3] = {m0, m1, m2};
    double sum = 0;
    for (unsigned row = blockIdx.x * blockDim.x + thread; row < rows; row += gridDim.x * blockDim.x) {
        double term = component ? __dmul_rn(matrix[(component - 1) % 3][(unsigned long long)((component - 1) / 3) * rows + row],
                                           gradient[(unsigned long long)row * 3 + (component - 1) % 3]) : losses[row];
        sum = __dadd_rn(sum, term);
    }
    __shared__ double sums[256];
    sums[thread] = sum;
    __syncthreads();
    for (unsigned step = 128; step; step >>= 1) {
        if (thread < step) sums[thread] = __dadd_rn(sums[thread], sums[thread + step]);
        __syncthreads();
    }
    if (!thread) partial[(unsigned long long)component * gridDim.x + blockIdx.x] = sums[0];
}
extern "C" __global__ void fitting_finish(const double *partial, unsigned blocks, unsigned components,
    unsigned rows, double *output, const LMFitSolveState *state) {
    if (state && state->status) return;
    unsigned component = blockIdx.x * blockDim.x + threadIdx.x;
    if (component >= components) return;
    double sum = 0;
    for (unsigned i = 0; i < blocks; ++i) sum = __dadd_rn(sum, partial[(unsigned long long)component * blocks + i]);
    output[component] = component ? sum : __ddiv_rn(sum, (double)(rows * 3));
}

// One block reduces all three channels of an emitter. Each channel retains
// the reference row traversal and 256-lane addition tree; gradient reads and
// barriers are shared instead of being repeated in three separate blocks.
template <bool Sparse>
__device__ __forceinline__ void fitting_reduce_colors_body(const double *losses, const double *gradient,
    const double *m0, const double *m1, const double *m2, unsigned rows, double *partial,
    const LMFitSolveState *state, const unsigned *activity, unsigned parameters) {
    if (state && state->status) return;
    unsigned parameter = blockIdx.y, thread = threadIdx.x;
    const double *matrix[3] = {m0, m1, m2};
    double sum[3]{}, loss = 0;
    for (unsigned row = blockIdx.x * blockDim.x + thread; row < rows; row += gridDim.x * blockDim.x) {
        if (!Sparse || (activity[(unsigned long long)(row / 32) * ((parameters + 31) / 32) + parameter / 32] & (1u << (parameter % 32))))
            for (unsigned c = 0; c < 3; ++c)
                sum[c] = __dadd_rn(sum[c], __dmul_rn(matrix[c][(unsigned long long)parameter * rows + row],
                                                  gradient[(unsigned long long)row * 3 + c]));
        if (!parameter) loss = __dadd_rn(loss, losses[row]);
    }
    __shared__ double sums[3][256];
    for (unsigned c = 0; c < 3; ++c) sums[c][thread] = sum[c];
    __syncthreads();
    for (unsigned step = 128; step; step >>= 1) {
        if (thread < step) for (unsigned c = 0; c < 3; ++c)
            sums[c][thread] = __dadd_rn(sums[c][thread], sums[c][thread + step]);
        __syncthreads();
    }
    if (!thread) for (unsigned c = 0; c < 3; ++c)
        partial[(unsigned long long)(parameter * 3 + c + 1) * gridDim.x + blockIdx.x] = sums[c][0];
    if (parameter) return;
    // The loss uses the same tree, reusing shared storage after color results
    // have been consumed. Only emitter zero computes the loss component.
    __syncthreads(); sums[0][thread] = loss; __syncthreads();
    for (unsigned step = 128; step; step >>= 1) {
        if (thread < step) sums[0][thread] = __dadd_rn(sums[0][thread], sums[0][thread + step]);
        __syncthreads();
    }
    if (!thread) partial[blockIdx.x] = sums[0][0];
}
extern "C" __global__ void fitting_reduce_colors(const double *losses, const double *gradient,
    const double *m0, const double *m1, const double *m2, unsigned rows, double *partial,
    const LMFitSolveState *state) {
    fitting_reduce_colors_body<false>(losses, gradient, m0, m1, m2, rows, partial, state, nullptr, 0);
}
extern "C" __global__ void fitting_reduce_sparse(const double *losses, const double *gradient,
    const double *m0, const double *m1, const double *m2, unsigned rows, double *partial,
    const LMFitSolveState *state, const unsigned *activity, unsigned parameters) {
    fitting_reduce_colors_body<true>(losses, gradient, m0, m1, m2, rows, partial, state, activity, parameters);
}

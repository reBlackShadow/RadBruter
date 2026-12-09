// Gram/RHS construction and robust row weights run independently on CUDA.
// The active-set solve retains the original admission and rejection order.
extern "C" __global__ void fitting_nnls_prepare(const LMFitNnlsRow *input, LMFitNnlsConfig config,
    double *target, double *weights, unsigned *eligible, unsigned *errors) {
    unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= config.rows) return;
    const auto &sample = input[row];
    double value = sample.target[config.channel];
    double decoded;
    if (config.native) {
        double centered = __dsub_rn(__dadd_rn(value, .5), config.rounding);
        double power = pow(__ddiv_rn(fmax(centered, 0.0), 256), __ddiv_rn(1, config.gamma));
        decoded = __ddiv_rn(__dmul_rn(256, power), config.scale);
    } else if (config.gamma == .5) {
        double centered = __dadd_rn(value, .5);
        decoded = __ddiv_rn(__dmul_rn(centered, centered), __dmul_rn(256, config.scale));
    } else {
        double power = pow(__ddiv_rn(__dadd_rn(value, .5), 256), __ddiv_rn(1, config.gamma));
        decoded = __ddiv_rn(__dmul_rn(256, power), config.scale);
    }
    double peak = fmax(sample.target[0], fmax(sample.target[1], sample.target[2]));
    bool selected = sample.eligible && peak < config.ceiling;
    if (config.exclude_floor)
        selected = selected && (config.native ? __dmul_rn(decoded, config.scale) > __dadd_rn(sample.floor, 1) :
            value > __dadd_rn(config.gamma == .5 ? __dmul_rn(16, __dsqrt_rn(sample.floor))
                                                 : __dmul_rn(256, pow(__ddiv_rn(sample.floor, 256), config.gamma)), 2));
    else selected = selected && peak > 5;
    target[row] = selected ? __dsub_rn(decoded, sample.baseline) : 0;
    eligible[row] = selected; weights[row] = selected ? 1 : 0;
    if (!isfinite(decoded) || !isfinite(sample.baseline) || !isfinite(sample.floor) || sample.reserved)
        atomicOr(errors, 16u);
}
extern "C" __global__ void fitting_nnls_gram(const double *a, const double *b, const double *weights,
    LMFitNnlsConfig config, double *gram, double *rhs, unsigned *errors) {
    unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned n = config.columns;
    if (index >= n * (n + 1)) return;
    unsigned row = index / (n + 1), column = index % (n + 1);
    double sum = 0;
    for (unsigned i = 0; i < config.rows; ++i) {
        double left = __dmul_rn(a[(unsigned long long)row * config.rows + i], weights[i]);
        double right = __dmul_rn(column == n ? b[i] : a[(unsigned long long)column * config.rows + i], weights[i]);
        sum = __dadd_rn(sum, __dmul_rn(left, right));
    }
    if (!isfinite(sum)) atomicOr(errors, 1u);
    if (column == n) rhs[row] = sum;
    else gram[(unsigned long long)row * n + column] = sum;
}
// Coalesced reads across a warp retain the reference's serial row addition
// order. Each warp owns one Gram/RHS cell; only lane zero accumulates it.
extern "C" __global__ void fitting_nnls_gram_warp(const double *a, const double *b, const double *weights,
    LMFitNnlsConfig config, double *gram, double *rhs, unsigned *errors) {
    unsigned lane = threadIdx.x & 31, index = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    unsigned n = config.columns;
    if (index >= n * (n + 1)) return;
    unsigned row = index / (n + 1), column = index % (n + 1);
    double sum = 0;
    for (unsigned first = 0; first < config.rows; first += 32) {
        unsigned i = first + lane;
        double term = 0;
        if (i < config.rows) {
            double left = __dmul_rn(a[(unsigned long long)row * config.rows + i], weights[i]);
            double right = __dmul_rn(column == n ? b[i] : a[(unsigned long long)column * config.rows + i], weights[i]);
            term = __dmul_rn(left, right);
        }
        unsigned count = config.rows - first < 32 ? config.rows - first : 32;
        for (unsigned k = 0; k < count; ++k) {
            double value = __shfl_sync(0xffffffffu, term, k);
            if (!lane) sum = __dadd_rn(sum, value);
        }
    }
    if (!lane) {
        if (!isfinite(sum)) atomicOr(errors, 1u);
        if (column == n) rhs[row] = sum;
        else gram[(unsigned long long)row * n + column] = sum;
    }
}
__device__ bool fitting_nnls_local(double *matrix, double *eigenvectors, const double *rhs,
    const unsigned *indices, unsigned count, double *candidate, unsigned n) {
    for (unsigned i = 0; i < count; ++i) for (unsigned j = 0; j < count; ++j)
        eigenvectors[(unsigned long long)i * count + j] = i == j ? 1 : 0;
    // A symmetric eigensolve gives the minimum-norm solution when the active
    // Gram matrix is rank deficient. It avoids regularization or changed bounds.
    for (unsigned sweep = 0; sweep < 80; ++sweep) {
        double scale = 0;
        for (unsigned i = 0; i < count; ++i) scale = fmax(scale, fabs(matrix[(unsigned long long)i * count + i]));
        bool changed = false;
        for (unsigned p = 0; p < count; ++p) for (unsigned q = p + 1; q < count; ++q) {
            double off = matrix[(unsigned long long)p * count + q];
            if (fabs(off) <= __dmul_rn(scale, 2.2204460492503131e-16)) continue;
            double pp = matrix[(unsigned long long)p * count + p], qq = matrix[(unsigned long long)q * count + q];
            double tau = __ddiv_rn(__dsub_rn(qq, pp), __dmul_rn(2, off));
            double t = __ddiv_rn(tau >= 0 ? 1 : -1, __dadd_rn(fabs(tau), hypot(1.0, tau)));
            double c = __ddiv_rn(1, __dsqrt_rn(__dadd_rn(1, __dmul_rn(t, t)))), s = __dmul_rn(t, c);
            matrix[(unsigned long long)p * count + p] = __dsub_rn(pp, __dmul_rn(t, off));
            matrix[(unsigned long long)q * count + q] = __dadd_rn(qq, __dmul_rn(t, off));
            matrix[(unsigned long long)p * count + q] = matrix[(unsigned long long)q * count + p] = 0;
            for (unsigned k = 0; k < count; ++k) {
                if (k != p && k != q) {
                    double kp = matrix[(unsigned long long)k * count + p], kq = matrix[(unsigned long long)k * count + q];
                    double a = __dsub_rn(__dmul_rn(c, kp), __dmul_rn(s, kq));
                    double b = __dadd_rn(__dmul_rn(s, kp), __dmul_rn(c, kq));
                    matrix[(unsigned long long)k * count + p] = matrix[(unsigned long long)p * count + k] = a;
                    matrix[(unsigned long long)k * count + q] = matrix[(unsigned long long)q * count + k] = b;
                }
                double kp = eigenvectors[(unsigned long long)k * count + p], kq = eigenvectors[(unsigned long long)k * count + q];
                eigenvectors[(unsigned long long)k * count + p] = __dsub_rn(__dmul_rn(c, kp), __dmul_rn(s, kq));
                eigenvectors[(unsigned long long)k * count + q] = __dadd_rn(__dmul_rn(s, kp), __dmul_rn(c, kq));
            }
            changed = true;
        }
        if (!changed) break;
        if (sweep == 79) return false;
    }
    for (unsigned i = 0; i < n; ++i) candidate[i] = 0;
    double scale = 0;
    for (unsigned j = 0; j < count; ++j) scale = fmax(scale, fabs(matrix[(unsigned long long)j * count + j]));
    double threshold = __dmul_rn(__dmul_rn(scale, (double)count), 2.2204460492503131e-16);
    for (unsigned j = 0; j < count; ++j) {
        double eigenvalue = matrix[(unsigned long long)j * count + j];
        if (eigenvalue <= threshold) continue;
        double projection = 0;
        for (unsigned k = 0; k < count; ++k)
            projection = __dadd_rn(projection, __dmul_rn(eigenvectors[(unsigned long long)k * count + j], rhs[indices[k]]));
        projection = __ddiv_rn(projection, eigenvalue);
        for (unsigned k = 0; k < count; ++k)
            candidate[indices[k]] = __dadd_rn(candidate[indices[k]], __dmul_rn(eigenvectors[(unsigned long long)k * count + j], projection));
    }
    return true;
}
extern "C" __global__ void fitting_nnls_solve(const double *gram, const double *rhs,
    unsigned n, double *x, double *matrix, double *eigenvectors, double *candidate,
    unsigned *active, unsigned *indices, unsigned *errors) {
    if (blockIdx.x || threadIdx.x) return;
    double magnitude = 1;
    for (unsigned j = 0; j < n; ++j) { active[j] = 0; x[j] = 0; magnitude = fmax(magnitude, fabs(rhs[j])); }
    double tolerance = __dmul_rn(1e-11, magnitude);
    for (unsigned iteration = 0; iteration < n * 30; ++iteration) {
        int best = -1; double largest = tolerance;
        for (unsigned j = 0; j < n; ++j) if (!active[j]) {
            double product = 0;
            for (unsigned k = 0; k < n; ++k) product = __dadd_rn(product, __dmul_rn(gram[(unsigned long long)j * n + k], x[k]));
            double gradient = __dsub_rn(rhs[j], product);
            if (gradient > largest) { best = j; largest = gradient; }
        }
        if (best < 0) break;
        active[best] = 1;
        for (unsigned inner = 0; inner < n * 3; ++inner) {
            unsigned count = 0;
            for (unsigned j = 0; j < n; ++j) if (active[j]) indices[count++] = j;
            for (unsigned i = 0; i < count; ++i) for (unsigned j = 0; j < count; ++j)
                matrix[(unsigned long long)i * count + j] = gram[(unsigned long long)indices[i] * n + indices[j]];
            if (!fitting_nnls_local(matrix, eigenvectors, rhs, indices, count, candidate, n)) { atomicOr(errors, 2u); return; }
            bool positive = true;
            for (unsigned j = 0; j < count; ++j) if (candidate[indices[j]] <= 0) positive = false;
            if (positive) { for (unsigned j = 0; j < n; ++j) x[j] = candidate[j]; break; }
            double alpha = 1;
            for (unsigned k = 0; k < count; ++k) {
                unsigned j = indices[k];
                if (candidate[j] <= 0 && x[j] > candidate[j]) alpha = fmin(alpha, __ddiv_rn(x[j], __dsub_rn(x[j], candidate[j])));
            }
            for (unsigned j = 0; j < n; ++j) x[j] = __dadd_rn(x[j], __dmul_rn(alpha, __dsub_rn(candidate[j], x[j])));
            for (unsigned k = 0; k < count; ++k) {
                unsigned j = indices[k];
                if (x[j] <= 1e-12) { x[j] = 0; active[j] = 0; }
            }
        }
    }
    for (unsigned j = 0; j < n; ++j) {
        x[j] = fmax(x[j], 0.0);
        if (!isfinite(x[j])) atomicOr(errors, 4u);
    }
}
extern "C" __global__ void fitting_nnls_weights(const double *a, const double *b,
    const double *x, LMFitNnlsConfig config, double *weights, unsigned *errors, const unsigned *eligible) {
    unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= config.rows) return;
    if (config.prepare && !eligible[row]) { weights[row] = 0; return; }
    double predicted = 0;
    for (unsigned j = 0; j < config.columns; ++j)
        predicted = __dadd_rn(predicted, __dmul_rn(a[(unsigned long long)j * config.rows + row], x[j]));
    double residual = __dsub_rn(predicted, b[row]);
    weights[row] = __dsqrt_rn(__ddiv_rn(1, fmax(1.0, __ddiv_rn(fabs(residual), 3.0))));
    if (!isfinite(weights[row])) atomicOr(errors, 8u);
}

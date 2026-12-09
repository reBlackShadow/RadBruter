// Host twin of fit_nnls.cuh's single-thread active-set solve. The dense
// eigensolves are sequential, so one GPU thread ran them far slower than a
// host core. Same algorithm and operation order, with separately rounded
// double operations under strict floating point.
static double nnls_mul(double a, double b) { return a * b; }
static double nnls_add(double a, double b) { return a + b; }
static double nnls_sub(double a, double b) { return a - b; }
static double nnls_div(double a, double b) { return a / b; }
static bool nnls_local_host(double *matrix, double *eigenvectors, const double *rhs,
    const unsigned *indices, unsigned count, double *candidate, unsigned n) {
    for (unsigned i = 0; i < count; ++i) for (unsigned j = 0; j < count; ++j)
        eigenvectors[(unsigned long long)i * count + j] = i == j ? 1 : 0;
    // A symmetric eigensolve gives the minimum-norm solution when the active
    // Gram matrix is rank deficient. It avoids regularization or changed bounds.
    for (unsigned sweep = 0; sweep < 80; ++sweep) {
        double scale = 0;
        for (unsigned i = 0; i < count; ++i) scale = std::fmax(scale, std::fabs(matrix[(unsigned long long)i * count + i]));
        bool changed = false;
        for (unsigned p = 0; p < count; ++p) for (unsigned q = p + 1; q < count; ++q) {
            double off = matrix[(unsigned long long)p * count + q];
            if (std::fabs(off) <= nnls_mul(scale, 2.2204460492503131e-16)) continue;
            double pp = matrix[(unsigned long long)p * count + p], qq = matrix[(unsigned long long)q * count + q];
            double tau = nnls_div(nnls_sub(qq, pp), nnls_mul(2, off));
            double t = nnls_div(tau >= 0 ? 1 : -1, nnls_add(std::fabs(tau), std::hypot(1.0, tau)));
            double c = nnls_div(1, std::sqrt(nnls_add(1, nnls_mul(t, t)))), s = nnls_mul(t, c);
            matrix[(unsigned long long)p * count + p] = nnls_sub(pp, nnls_mul(t, off));
            matrix[(unsigned long long)q * count + q] = nnls_add(qq, nnls_mul(t, off));
            matrix[(unsigned long long)p * count + q] = matrix[(unsigned long long)q * count + p] = 0;
            for (unsigned k = 0; k < count; ++k) {
                if (k != p && k != q) {
                    double kp = matrix[(unsigned long long)k * count + p], kq = matrix[(unsigned long long)k * count + q];
                    double a = nnls_sub(nnls_mul(c, kp), nnls_mul(s, kq));
                    double b = nnls_add(nnls_mul(s, kp), nnls_mul(c, kq));
                    matrix[(unsigned long long)k * count + p] = matrix[(unsigned long long)p * count + k] = a;
                    matrix[(unsigned long long)k * count + q] = matrix[(unsigned long long)q * count + k] = b;
                }
                double kp = eigenvectors[(unsigned long long)k * count + p], kq = eigenvectors[(unsigned long long)k * count + q];
                eigenvectors[(unsigned long long)k * count + p] = nnls_sub(nnls_mul(c, kp), nnls_mul(s, kq));
                eigenvectors[(unsigned long long)k * count + q] = nnls_add(nnls_mul(s, kp), nnls_mul(c, kq));
            }
            changed = true;
        }
        if (!changed) break;
        if (sweep == 79) return false;
    }
    for (unsigned i = 0; i < n; ++i) candidate[i] = 0;
    double scale = 0;
    for (unsigned j = 0; j < count; ++j) scale = std::fmax(scale, std::fabs(matrix[(unsigned long long)j * count + j]));
    double threshold = nnls_mul(nnls_mul(scale, (double)count), 2.2204460492503131e-16);
    for (unsigned j = 0; j < count; ++j) {
        double eigenvalue = matrix[(unsigned long long)j * count + j];
        if (eigenvalue <= threshold) continue;
        double projection = 0;
        for (unsigned k = 0; k < count; ++k)
            projection = nnls_add(projection, nnls_mul(eigenvectors[(unsigned long long)k * count + j], rhs[indices[k]]));
        projection = nnls_div(projection, eigenvalue);
        for (unsigned k = 0; k < count; ++k)
            candidate[indices[k]] = nnls_add(candidate[indices[k]], nnls_mul(eigenvectors[(unsigned long long)k * count + j], projection));
    }
    return true;
}
static void nnls_solve_host(const double *gram, const double *rhs,
    unsigned n, double *x, double *matrix, double *eigenvectors, double *candidate,
    unsigned *active, unsigned *indices, unsigned *errors) {
    double magnitude = 1;
    for (unsigned j = 0; j < n; ++j) { active[j] = 0; x[j] = 0; magnitude = std::fmax(magnitude, std::fabs(rhs[j])); }
    double tolerance = nnls_mul(1e-11, magnitude);
    for (unsigned iteration = 0; iteration < n * 30; ++iteration) {
        int best = -1; double largest = tolerance;
        for (unsigned j = 0; j < n; ++j) if (!active[j]) {
            double product = 0;
            for (unsigned k = 0; k < n; ++k) product = nnls_add(product, nnls_mul(gram[(unsigned long long)j * n + k], x[k]));
            double gradient = nnls_sub(rhs[j], product);
            if (gradient > largest) { best = j; largest = gradient; }
        }
        if (best < 0) break;
        active[best] = 1;
        for (unsigned inner = 0; inner < n * 3; ++inner) {
            unsigned count = 0;
            for (unsigned j = 0; j < n; ++j) if (active[j]) indices[count++] = j;
            for (unsigned i = 0; i < count; ++i) for (unsigned j = 0; j < count; ++j)
                matrix[(unsigned long long)i * count + j] = gram[(unsigned long long)indices[i] * n + indices[j]];
            if (!nnls_local_host(matrix, eigenvectors, rhs, indices, count, candidate, n)) { (*errors |= 2u); return; }
            bool positive = true;
            for (unsigned j = 0; j < count; ++j) if (candidate[indices[j]] <= 0) positive = false;
            if (positive) { for (unsigned j = 0; j < n; ++j) x[j] = candidate[j]; break; }
            double alpha = 1;
            for (unsigned k = 0; k < count; ++k) {
                unsigned j = indices[k];
                if (candidate[j] <= 0 && x[j] > candidate[j]) alpha = std::fmin(alpha, nnls_div(x[j], nnls_sub(x[j], candidate[j])));
            }
            for (unsigned j = 0; j < n; ++j) x[j] = nnls_add(x[j], nnls_mul(alpha, nnls_sub(candidate[j], x[j])));
            for (unsigned k = 0; k < count; ++k) {
                unsigned j = indices[k];
                if (x[j] <= 1e-12) { x[j] = 0; active[j] = 0; }
            }
        }
    }
    for (unsigned j = 0; j < n; ++j) {
        x[j] = std::fmax(x[j], 0.0);
        if (!std::isfinite(x[j])) (*errors |= 4u);
    }
}
void fitting_nnls_request(int fd, LMFitNnlsConfig config) {
    // reserved=1 selects the original scalar-per-cell kernel for exact audits.
    if (!config.rows || config.rows > (1u << 24) || !config.columns || config.columns > 1024 ||
        !config.passes || config.passes > 4 || config.reserved > 1)
        throw std::runtime_error("Invalid CUDA NNLS dimensions or pass count");
    const unsigned n = config.columns;
    const size_t matrix_bytes = lm::size_mul(uint64_t(config.rows) * n, sizeof(double));
    require_gpu_memory(matrix_bytes + lm::size_mul(uint64_t(n) * n * 3 + config.rows * 4ull + n * 6ull, sizeof(double)));
    DeviceBuffer a, b, weights, gram, rhs, x, errors, prepared, eligibility;
    std::vector<double> data(size_t(config.rows) * n);
    read_all(fd, data.data(), matrix_bytes); a.upload(data.data(), matrix_bytes, stream, device);
    data.resize(config.rows);
    if (config.prepare) {
        if (config.prepare != 1 || config.native > 1 || config.exclude_floor > 1 || config.channel > 2 ||
            !std::isfinite(config.ceiling) || !std::isfinite(config.scale) || config.scale <= 0 ||
            !std::isfinite(config.gamma) || config.gamma <= 0 || !std::isfinite(config.rounding))
            throw std::runtime_error("Invalid CUDA coarse-fitting encoder");
        std::vector<LMFitNnlsRow> rows(config.rows);
        read_all(fd, rows.data(), rows.size() * sizeof(rows[0]));
        prepared.upload(rows.data(), rows.size() * sizeof(rows[0]), stream, device);
        b.reserve(data.size() * 8); weights.reserve(data.size() * 8); eligibility.reserve(data.size() * 4);
    } else {
        read_all(fd, data.data(), data.size() * 8); b.upload(data.data(), data.size() * 8, stream, device);
        std::fill(data.begin(), data.end(), 1); weights.upload(data.data(), data.size() * 8, stream, device);
    }
    const size_t square = size_t(n) * n * 8;
    gram.reserve(square); rhs.reserve(n * 8); x.reserve(n * 8);
    std::vector<double> host_gram(size_t(n) * n), host_rhs(n), host_x(n), host_matrix(size_t(n) * n),
        host_vectors(size_t(n) * n), host_candidate(n);
    std::vector<unsigned> host_active(n), host_indices(n);
    const auto start = Clock::now();
    errors.initialize(4, stream, 0);
    if (config.prepare) {
        void *prepare[] = {&prepared.ptr, &config, &b.ptr, &weights.ptr, &eligibility.ptr, &errors.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(fit_nnls_prepare, (config.rows + 255) / 256, 1, 1, 256, 1, 1, 0, stream, prepare, nullptr));
    }
    for (unsigned pass = 0; pass < config.passes; ++pass) {
        void *construct[] = {&a.ptr, &b.ptr, &weights.ptr, &config, &gram.ptr, &rhs.ptr, &errors.ptr};
        const bool cooperative = !config.reserved && config.rows >= 1024;
        cuda_check(lm::gpu_api().cuLaunchKernel(cooperative ? fit_nnls_gram_warp : fit_nnls_gram,
            (n * (n + 1) + (cooperative ? 3 : 127)) / (cooperative ? 4 : 128),
            1, 1, 128, 1, 1, 0, stream, construct, nullptr));
        // The O(rows) Gram construction and reweighting stay on the device;
        // the small dense active-set solve runs on this host.
        gram.stage(square, stream); rhs.stage(n * 8, stream);
        cuda_check(lm::gpu_api().cuStreamSynchronize(stream));
        gram.read(host_gram.data(), square); rhs.read(host_rhs.data(), n * 8);
        unsigned solve_errors = 0;
        nnls_solve_host(host_gram.data(), host_rhs.data(), n, host_x.data(), host_matrix.data(), host_vectors.data(),
                        host_candidate.data(), host_active.data(), host_indices.data(), &solve_errors);
        if (solve_errors) throw std::runtime_error("CUDA NNLS numerical failure (" + std::to_string(solve_errors) + ")");
        x.upload(host_x.data(), n * 8, stream, device);
        if (pass + 1 < config.passes) {
            void *reweight[] = {&a.ptr, &b.ptr, &x.ptr, &config, &weights.ptr, &errors.ptr, &eligibility.ptr};
            cuda_check(lm::gpu_api().cuLaunchKernel(fit_nnls_weights, (config.rows + 255) / 256, 1, 1, 256, 1, 1, 0, stream, reweight, nullptr));
        }
    }
    unsigned error = 0; errors.download(&error, sizeof error, stream);
    if (error) throw std::runtime_error("CUDA NNLS numerical failure (" + std::to_string(error) + ")");
    data.resize(n); x.download(data.data(), data.size() * 8, stream);
    GpuReply reply; reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
    write_all(fd, &reply, sizeof reply); write_all(fd, data.data(), data.size() * 8);
}

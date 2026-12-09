// Included inside the CUDA service. Requests never execute numerical work on
// the host: it validates dimensions, binds device buffers and transports results.
void recovery_math_request(int fd, const GpuHeader &header) {
#ifdef RB_GPU_TESTS
    if (const char *fault = getenv("RB_TEST_GPU_FAULT"); fault && !strcmp(fault, "recovery"))
        throw std::runtime_error("Injected CUDA recovery mathematics failure");
#endif
    LMRecoveryMathConfig config{}; read_all(fd, &config, sizeof config);
    if (!config.rows || config.rows > (1u << 24) || config.columns > (1u << 16) ||
        config.rows != header.rows || config.columns != header.entries ||
        config.operation > LM_RECOVERY_CONSENSUS || config.reserved[0] || config.reserved[1] || config.reserved[2])
        throw std::runtime_error("Invalid CUDA recovery mathematics dimensions");
    const auto start = Clock::now();
    const size_t rgb = lm::size_mul(size_t(config.rows), 3), blocks = (config.rows + 255) / 256;
    auto &a = recovery_buffers[0], &b = recovery_buffers[1], &c = recovery_buffers[2], &d = recovery_buffers[3];
    auto &e = recovery_buffers[4], &f = recovery_buffers[5], &g = recovery_buffers[6], &h = recovery_buffers[7];
    auto &flags = recovery_buffers[8], &encoder = recovery_buffers[9], &errors = recovery_buffers[10];
    auto &partial = recovery_buffers[11], &output = recovery_buffers[12];
    // Reuse the small/common workspaces, but return large scenes' temporary
    // storage before the next compiler bake or fitting session needs VRAM.
    struct TrimWorkspace {
        std::array<DeviceBuffer, 13> &buffers;
        ~TrimWorkspace() {
            size_t bytes = 0; for (const auto &buffer : buffers) bytes += buffer.capacity;
            if (bytes <= (256ull << 20)) return;
            lm::gpu_api().cuCtxSynchronize();
            for (auto &buffer : buffers) { DeviceBuffer empty; buffer.swap(empty); }
        }
    } trim{recovery_buffers};
    errors.initialize(sizeof(unsigned), stream, 0);
    auto kernel = [&](const char *name) {
        if (auto found = recovery_kernels.find(name); found != recovery_kernels.end()) return found->second;
        CUfunction result = nullptr; cuda_check(lm::gpu_api().cuModuleGetFunction(&result, module, name));
        cuda_check(lm::gpu_api().cuFuncLoad(result)); recovery_kernels.emplace(name, result); return result;
    };
    auto doubles = [&](DeviceBuffer &buffer, size_t count) {
        if (count > (1u << 28)) throw std::runtime_error("CUDA recovery matrix exceeds its bounded workspace");
        std::vector<double> data(count); read_all(fd, data.data(), count * sizeof(double));
        buffer.upload(data.data(), count * sizeof(double), stream, device);
    };
    auto row_flags = [&] {
        std::vector<unsigned char> data(config.rows); read_all(fd, data.data(), data.size());
        for (auto value : data) if (value > 3) throw std::runtime_error("Invalid CUDA recovery sample flags");
        flags.upload(data.data(), data.size(), stream, device);
    };
    auto read_encoder = [&] {
        LMRecoveryEncoder data{}; read_all(fd, &data, sizeof data);
        if (data.minimum > 255 || data.supported != 1 || std::isnan(data.cap) || data.cap < 0)
            throw std::runtime_error("Invalid CUDA recovery encoder");
        for (unsigned channel = 0; channel < 3; ++channel) {
            if (!std::isfinite(data.scale[channel]) || data.scale[channel] <= 0 || data.cut[channel][0] != 0 ||
                data.cut[channel][256] != INFINITY) throw std::runtime_error("Invalid CUDA recovery quantization table");
            for (unsigned byte = 1; byte < 256; ++byte)
                if (!std::isfinite(data.cut[channel][byte]) || data.cut[channel][byte] < data.cut[channel][byte - 1])
                    throw std::runtime_error("Invalid CUDA recovery quantization boundary");
        }
        encoder.upload(&data, sizeof data, stream, device);
    };
    auto reply = [&](const void *data, size_t size) {
        unsigned error = 0; errors.download(&error, sizeof error, stream);
        if (error) throw std::runtime_error("Non-finite or invalid CUDA recovery mathematics input/result");
        GpuReply result; result.seconds = std::chrono::duration<double>(Clock::now() - start).count();
        write_all(fd, &result, sizeof result); write_all(fd, data, size);
    };
    // Both transport paths run the same event collection, ordering and sweep.
    // g/h are scratch; d/e/f can retain all three derivative matrices.
    auto plateau = [&](CUdeviceptr derivative, LMRecoveryMathConfig coordinate) {
        unsigned events = config.rows * 6, padded = (events + 255) / 256 * 256;
        partial.reserve(size_t(padded) * sizeof(LMRecoveryEvent)); output.reserve(size_t(padded) * sizeof(LMRecoveryEvent));
        void *collect[] = {&a.ptr, &b.ptr, &c.ptr, &derivative, &flags.ptr, &encoder.ptr, &coordinate, &partial.ptr, &errors.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(kernel("recovery_plateau_events"), unsigned(blocks), 1, 1, 256, 1, 1, 0, stream, collect, nullptr));
        g.initialize(sizeof(unsigned), stream, 0);
        void *compact[] = {&partial.ptr, &events, &output.ptr, &g.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(kernel("recovery_compact_events"), padded / 256, 1, 1, 256, 1, 1, 0, stream, compact, nullptr));
        unsigned valid = 0; g.download(&valid, sizeof valid, stream);
        if (valid > events) throw std::runtime_error("CUDA consensus event count exceeds its workspace");
        padded = (valid + 255) / 256 * 256;
        if (valid) {
            void *sort[] = {&output.ptr, &valid, &partial.ptr};
            cuda_check(lm::gpu_api().cuLaunchKernel(kernel("recovery_sort_event_tiles"), padded / 256, 1, 1, 256, 1, 1, 0, stream, sort, nullptr));
            output.swap(partial);
        }
        for (unsigned width = 256; width < padded; width *= 2) {
            void *merge[] = {&output.ptr, &padded, &width, &partial.ptr};
            cuda_check(lm::gpu_api().cuLaunchKernel(kernel("recovery_merge_events"), padded / 256, 1, 1, 256, 1, 1, 0, stream, merge, nullptr));
            output.swap(partial);
        }
        h.reserve(sizeof(LMRecoveryPlateau));
        void *finish[] = {&output.ptr, &valid, &coordinate.positive[0], &coordinate.negative[0], &h.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(kernel("recovery_plateau_finish"), 1, 1, 1, 1, 1, 1, 0, stream, finish, nullptr));
        LMRecoveryPlateau result{}; h.download(&result, sizeof result, stream); return result;
    };
    switch (config.operation) {
    case LM_RECOVERY_DIFFERENCE: {
        if (config.columns || config.channel > 3 || !config.flags || config.flags > 3)
            throw std::runtime_error("Invalid CUDA derivative request");
        for (unsigned channel = 0; channel < 3; ++channel) if (config.channel == 3 || config.channel == channel) {
            if (((config.flags & 1) && (!std::isfinite(config.positive[channel]) || config.positive[channel] <= 0)) ||
                ((config.flags & 2) && (!std::isfinite(config.negative[channel]) || config.negative[channel] <= 0)))
                throw std::runtime_error("Invalid CUDA derivative interval");
        }
        const size_t count = config.channel < 3 ? config.rows : rgb;
        require_gpu_memory(lm::size_mul(rgb * (1 + bool(config.flags & 1) + bool(config.flags & 2)) + count, sizeof(double)));
        doubles(a, rgb); if (config.flags & 1) doubles(b, rgb); if (config.flags & 2) doubles(c, rgb);
        output.reserve(count * sizeof(double));
        void *args[] = {&a.ptr, &b.ptr, &c.ptr, &config, &output.ptr, &errors.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(kernel("recovery_difference"), unsigned(blocks), 1, 1, 256, 1, 1, 0, stream, args, nullptr));
        std::vector<double> result(count); output.download(result.data(), count * sizeof(double), stream);
        reply(result.data(), count * sizeof(double)); return;
    }
    case LM_RECOVERY_SCALE: {
        const size_t count = lm::size_mul(size_t(config.rows), config.columns);
        if (!config.columns || count > (1u << 28) || config.flags)
            throw std::runtime_error("Invalid CUDA derivative scaling request");
        require_gpu_memory(lm::size_mul(count * 2 + config.columns, sizeof(double)));
        doubles(a, count); doubles(b, config.columns); output.reserve(count * sizeof(double));
        void *args[] = {&a.ptr, &b.ptr, &config, &output.ptr, &errors.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(kernel("recovery_scale"), unsigned((count + 255) / 256), 1, 1, 256, 1, 1, 0, stream, args, nullptr));
        std::vector<double> result(count); output.download(result.data(), count * sizeof(double), stream);
        reply(result.data(), count * sizeof(double)); return;
    }
    case LM_RECOVERY_MATCH: {
        const size_t count = lm::size_mul(size_t(config.rows), config.columns);
        if (count > (1u << 28) || config.flags) throw std::runtime_error("Invalid CUDA model validation request");
        require_gpu_memory(lm::size_mul(rgb * 2 + count * 3 + size_t(config.columns) * 6, sizeof(double)));
        doubles(a, rgb); doubles(b, rgb); doubles(c, count); doubles(d, count); doubles(e, count);
        doubles(f, size_t(config.columns) * 3); doubles(g, size_t(config.columns) * 3);
        output.initialize(sizeof(unsigned), stream, 0);
        void *args[] = {&a.ptr, &b.ptr, &c.ptr, &d.ptr, &e.ptr, &f.ptr, &g.ptr, &config, &output.ptr, &errors.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(kernel("recovery_match"), unsigned(blocks), 1, 1, 256, 1, 1, 0, stream, args, nullptr));
        unsigned result = 0; output.download(&result, sizeof result, stream); reply(&result, sizeof result); return;
    }
    case LM_RECOVERY_ENCODER: {
        if (config.rows != 1 || config.columns || config.flags) throw std::runtime_error("Invalid CUDA encoder preparation request");
        LMRecoveryEncoding input{}; read_all(fd, &input, sizeof input);
        for (unsigned channel = 0; channel < 3; ++channel)
            if (!std::isfinite(input.scale[channel]) || !std::isfinite(input.gamma[channel]) || input.gamma[channel] <= 0)
                throw std::runtime_error("Invalid CUDA encoder parameters");
        if (!std::isfinite(input.preclip) || !std::isfinite(input.postclip) || !std::isfinite(input.minimum) || !std::isfinite(input.rounding))
            throw std::runtime_error("Invalid CUDA encoder clipping parameters");
        output.reserve(sizeof(LMRecoveryEncoder)); void *args[] = {&input, &output.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(kernel("recovery_encoder"), 1, 1, 1, 1, 1, 1, 0, stream, args, nullptr));
        LMRecoveryEncoder result{}; output.download(&result, sizeof result, stream); reply(&result, sizeof result); return;
    }
    case LM_RECOVERY_QUALITY: {
        if (config.columns || config.flags > 1) throw std::runtime_error("Invalid CUDA accuracy request");
        require_gpu_memory(lm::size_mul(rgb * (2 + config.flags), sizeof(double)) + blocks * sizeof(LMRecoveryTotals) + config.rows);
        doubles(a, rgb); doubles(b, rgb); row_flags(); if (config.flags) doubles(c, rgb);
        partial.reserve(blocks * sizeof(LMRecoveryTotals)); output.reserve(sizeof(LMRecoveryQuality));
        CUdeviceptr previous = config.flags ? c.ptr : 0;
        void *rows_args[] = {&a.ptr, &b.ptr, &flags.ptr, &previous, &config.rows, &partial.ptr, &errors.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(kernel("recovery_quality_rows"), unsigned(blocks), 1, 1, 256, 1, 1, 0, stream, rows_args, nullptr));
        unsigned block_count = unsigned(blocks); void *finish[] = {&partial.ptr, &block_count, &config.flags, &output.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(kernel("recovery_quality_finish"), 1, 1, 1, 1, 1, 1, 0, stream, finish, nullptr));
        LMRecoveryQuality result{}; output.download(&result, sizeof result, stream); reply(&result, sizeof result); return;
    }
    case LM_RECOVERY_RECIPES: {
        if (!config.columns || config.columns > 256 || config.flags) throw std::runtime_error("Invalid CUDA recipe batch");
        const size_t partial_count = lm::size_mul(blocks, config.columns);
        require_gpu_memory((rgb * 2 + size_t(config.rows) * 4 + size_t(config.columns) * 3 + 3) * sizeof(double) +
                           partial_count * sizeof(LMRecoveryScore) + config.rows + sizeof(LMRecoveryEncoder));
        doubles(a, rgb); doubles(b, config.rows); doubles(c, config.rows); doubles(d, config.rows);
        doubles(e, size_t(config.columns) * 3); doubles(f, 3); doubles(g, config.rows); doubles(h, rgb);
        row_flags(); read_encoder(); partial.reserve(partial_count * sizeof(LMRecoveryScore));
        output.reserve(size_t(config.columns) * sizeof(LMRecoveryScore));
        void *rows_args[] = {&a.ptr, &b.ptr, &c.ptr, &d.ptr, &e.ptr, &f.ptr, &g.ptr, &h.ptr, &flags.ptr,
                            &encoder.ptr, &config.rows, &partial.ptr, &errors.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(kernel("recovery_recipe_rows"), unsigned(blocks), config.columns, 1, 256, 1, 1, 0, stream, rows_args, nullptr));
        unsigned block_count = unsigned(blocks); void *finish[] = {&partial.ptr, &block_count, &config.columns, &output.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(kernel("recovery_recipe_finish"), (config.columns + 127) / 128, 1, 1, 128, 1, 1, 0, stream, finish, nullptr));
        std::vector<LMRecoveryScore> result(config.columns); output.download(result.data(), result.size() * sizeof(result[0]), stream);
        reply(result.data(), result.size() * sizeof(result[0])); return;
    }
    case LM_RECOVERY_PLATEAU: {
        if (config.columns || config.channel >= 3 || config.flags || !std::isfinite(config.positive[0]) ||
            !std::isfinite(config.negative[0]) || !(config.negative[0] > config.positive[0]))
            throw std::runtime_error("Invalid CUDA consensus bounds");
        unsigned events = config.rows * 6, padded = (events + 255) / 256 * 256;
        require_gpu_memory((rgb * 2 + size_t(config.rows) * 2) * sizeof(double) +
                           size_t(padded) * sizeof(LMRecoveryEvent) * 2 + config.rows + sizeof(LMRecoveryEncoder));
        doubles(a, rgb); doubles(b, config.rows); doubles(c, rgb); doubles(d, config.rows); row_flags(); read_encoder();
        auto result = plateau(d.ptr, config); reply(&result, sizeof result); return;
    }
    case LM_RECOVERY_CONSENSUS: {
        const size_t count = lm::size_mul(size_t(config.rows), config.columns);
        if (!config.columns || count > (1u << 28) || config.flags || config.channel)
            throw std::runtime_error("Invalid CUDA consensus model");
        const size_t padded = (size_t(config.rows) * 6 + 255) / 256 * 256;
        require_gpu_memory((rgb * 2 + config.rows + count * 3) * sizeof(double) +
                           padded * sizeof(LMRecoveryEvent) * 2 + config.rows + sizeof(LMRecoveryEncoder));
        doubles(a, rgb); doubles(b, config.rows); doubles(c, rgb);
        doubles(d, count); doubles(e, count); doubles(f, count); row_flags(); read_encoder();
        reply(nullptr, 0);
        for (;;) {
            LMRecoveryConsensusCommand command{}; read_all(fd, &command, sizeof command);
            if (command.reserved || command.operation > LM_CONSENSUS_CLOSE ||
                command.column >= config.columns || command.channel >= 3 ||
                !std::isfinite(command.lo) || !std::isfinite(command.hi) || !std::isfinite(command.step))
                throw std::runtime_error("Invalid CUDA consensus command");
            if (command.operation == LM_CONSENSUS_CLOSE) { reply(nullptr, 0); return; }
            if (command.operation == LM_CONSENSUS_READ) {
                std::vector<double> result(rgb); a.download(result.data(), rgb * sizeof(double), stream);
                reply(result.data(), rgb * sizeof(double)); continue;
            }
            CUdeviceptr derivative = (command.channel == 0 ? d.ptr : command.channel == 1 ? e.ptr : f.ptr) +
                size_t(command.column) * config.rows * sizeof(double);
            LMRecoveryMathConfig coordinate{}; coordinate.rows = config.rows; coordinate.channel = command.channel;
            if (command.operation == LM_CONSENSUS_PLATEAU) {
                if (!(command.hi > command.lo)) throw std::runtime_error("Invalid CUDA consensus bounds");
                coordinate.positive[0] = command.lo; coordinate.negative[0] = command.hi;
                auto result = plateau(derivative, coordinate); reply(&result, sizeof result);
            } else {
                coordinate.positive[0] = command.step;
                void *args[] = {&a.ptr, &derivative, &coordinate, &a.ptr, &errors.ptr};
                cuda_check(lm::gpu_api().cuLaunchKernel(kernel("recovery_update"), unsigned(blocks), 1, 1, 256, 1, 1, 0, stream, args, nullptr));
                reply(nullptr, 0);
            }
        }
    }
    case LM_RECOVERY_RESIDUAL: {
        const size_t count = lm::size_mul(size_t(config.rows), config.columns);
        if (count > (1u << 28) || config.flags > 1) throw std::runtime_error("Invalid CUDA residual model request");
        require_gpu_memory((rgb * 3 + count * 3 + size_t(config.columns) * 3) * sizeof(double));
        doubles(a, rgb); doubles(b, rgb); doubles(c, count); doubles(d, count); doubles(e, count);
        doubles(f, size_t(config.columns) * 3);
        LMRecoveryEncoding settings{}; read_all(fd, &settings, sizeof settings);
        if (config.flags) for (unsigned channel = 0; channel < 3; ++channel)
            if (!std::isfinite(settings.scale[channel]) || settings.scale[channel] <= 0 ||
                !std::isfinite(settings.gamma[channel]) || settings.gamma[channel] <= 0)
                throw std::runtime_error("Invalid CUDA residual encoding");
        output.reserve(rgb * sizeof(double));
        void *args[] = {&a.ptr, &b.ptr, &c.ptr, &d.ptr, &e.ptr, &f.ptr, &settings, &config, &output.ptr, &errors.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(kernel("recovery_residual"), unsigned(blocks), 1, 1, 256, 1, 1, 0, stream, args, nullptr));
        std::vector<double> result(rgb); output.download(result.data(), rgb * sizeof(double), stream);
        reply(result.data(), rgb * sizeof(double)); return;
    }
    case LM_RECOVERY_UPDATE: {
        if (config.columns || config.channel >= 3 || config.flags || !std::isfinite(config.positive[0]))
            throw std::runtime_error("Invalid CUDA consensus update");
        require_gpu_memory((rgb * 2 + config.rows) * sizeof(double));
        doubles(a, rgb); doubles(b, config.rows); output.reserve(rgb * sizeof(double));
        void *args[] = {&a.ptr, &b.ptr, &config, &output.ptr, &errors.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(kernel("recovery_update"), unsigned(blocks), 1, 1, 256, 1, 1, 0, stream, args, nullptr));
        std::vector<double> result(rgb); output.download(result.data(), rgb * sizeof(double), stream);
        reply(result.data(), rgb * sizeof(double)); return;
    }
    }
    throw std::runtime_error("Unknown CUDA recovery mathematics operation");
}

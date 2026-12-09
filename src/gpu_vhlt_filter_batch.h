// Queue independent face operations on one stream; retain the native sample
// order inside each feedback patch and collect after one result barrier.
void vhlt_filter_feedback_batch_session(int fd, const GpuHeader &frame) {
#ifdef RB_GPU_TESTS
    if (const char *fault = getenv("RB_TEST_GPU_FAULT")) {
        if (!strcmp(fault, "filter")) throw std::runtime_error("Injected VHLT CUDA sample filter failure");
        if (!strcmp(fault, "feedback")) throw std::runtime_error("Injected VHLT CUDA patch feedback failure");
    }
#endif
    if (!frame.rows || frame.rows > 4096) throw std::runtime_error("Invalid VHLT filter batch count");
    std::vector<LMVhltFilterFeedbackJob> jobs(frame.rows); read_all(fd, jobs.data(), jobs.size() * sizeof(jobs[0]));
    uint64_t light_count = 0, normal_count = 0, flag_count = 0, output_count = 0, weight_count = 0, total_count = 0;
    uint64_t patch_count = 0, vertex_count = 0, style_count = 0, workspace_count = 0;
    for (const auto &job : jobs) {
        const auto &c = job.filter; const auto &f = job.feedback;
        uint64_t points = uint64_t(c.grid_width) * c.grid_height, diameter = 2ull * c.side + 1;
        if (!points || points > (1u << 26) || !c.grid_width || !c.grid_height || !c.sample_width ||
            !c.samples || c.samples > (1u << 20) || c.samples % c.sample_width || !c.styles || c.styles > 64 ||
            !c.density || c.density > 64 || c.side > 32767 || c.offset < c.side || c.bleedfix > 1 || c.drawnudge > 1 ||
            !std::isfinite(c.blur) || c.blur < 0 || !std::isfinite(c.epsilon) || c.epsilon <= 0 ||
            uint64_t(c.sample_width - 1) * c.density + c.offset + c.side >= c.grid_width ||
            uint64_t(c.samples / c.sample_width - 1) * c.density + c.offset + c.side >= c.grid_height ||
            f.samples != c.samples || f.styles != c.styles || f.width != c.sample_width || !f.patches || f.patches > (1u << 20) ||
            !f.vertices || f.vertices > (1u << 26) || f.capacity < 16 || f.capacity > (1u << 20) || !std::isfinite(f.epsilon) || f.epsilon <= 0)
            throw std::runtime_error("Invalid VHLT filter/feedback batch configuration");
        if (job.light != light_count || job.normal != normal_count || job.flags != flag_count || job.output != output_count ||
            job.weights != weight_count || job.totals != total_count || job.patches != patch_count || job.vertices != vertex_count ||
            job.styles != style_count || job.workspace != workspace_count)
            throw std::runtime_error("Invalid VHLT filter batch packing");
        for (unsigned axis = 0; axis < 2; ++axis) {
            int64_t minimum = int64_t(f.texmins[axis]) * 16;
            uint64_t extent = axis ? f.samples / f.width : f.width;
            if (minimum < INT32_MIN || minimum + int64_t(extent - 1) * 16 > INT32_MAX)
                throw std::runtime_error("Invalid VHLT feedback sample coordinate");
            for (float value : f.worldtotex[axis]) if (!std::isfinite(value)) throw std::runtime_error("Invalid VHLT feedback texture vector");
        }
        for (unsigned channel = 0; channel < 3; ++channel)
            if (!std::isfinite(f.texorg[channel]) || !std::isfinite(f.face_offset[channel])) throw std::runtime_error("Invalid VHLT feedback origin");
        light_count = lm::size_add(light_count, lm::size_mul(points, c.styles * 3));
        normal_count = lm::size_add(normal_count, lm::size_mul(points, 3)); flag_count = lm::size_add(flag_count, points);
        output_count = lm::size_add(output_count, lm::size_mul(c.samples, c.styles * 3));
        weight_count = lm::size_add(weight_count, lm::size_mul(c.samples, lm::size_mul(diameter, diameter)));
        total_count = lm::size_add(total_count, c.samples); patch_count = lm::size_add(patch_count, f.patches);
        vertex_count = lm::size_add(vertex_count, lm::size_mul(f.vertices, 3)); style_count = lm::size_add(style_count, f.styles);
        workspace_count = lm::size_add(workspace_count, lm::size_mul(lm::size_mul(f.patches, f.capacity), 9));
    }
    if (frame.entries != light_count) throw std::runtime_error("Invalid VHLT filter batch light count");
    GpuMemoryStage memory_stage("VHLT batched filtering/feedback");
    uint64_t bytes = lm::size_mul(lm::size_add(lm::size_add(light_count, normal_count), lm::size_add(output_count, total_count)), sizeof(float));
    bytes = lm::size_add(bytes, lm::size_mul(weight_count, sizeof(float) + sizeof(unsigned)));
    bytes = lm::size_add(bytes, lm::size_mul(flag_count, sizeof(unsigned)));
    bytes = lm::size_add(bytes, lm::size_mul(patch_count, sizeof(LMNativeFeedbackPatch)));
    bytes = lm::size_add(bytes, lm::size_mul(lm::size_add(vertex_count, workspace_count), sizeof(float))); bytes = lm::size_add(bytes, style_count + 4);
    require_gpu_memory(bytes);
    std::vector<float> light(size_t(light_count), 0), normals(size_t(normal_count), 0), vertices(size_t(vertex_count), 0), output(size_t(output_count), 0);
    std::vector<unsigned> flags(size_t(flag_count), 0); std::vector<LMNativeFeedbackPatch> patches(size_t(patch_count), LMNativeFeedbackPatch{});
    std::vector<unsigned char> styles(size_t(style_count), 0);
    auto receive = [&](auto &values) { read_all(fd, values.data(), values.size() * sizeof(values[0])); };
    receive(light); receive(normals); receive(flags); receive(patches); receive(vertices); receive(styles);
    for (const auto &job : jobs) {
        const auto &f = job.feedback; std::array<bool, 256> seen{};
        for (unsigned s = 0; s < f.styles; ++s) {
            unsigned style = styles[size_t(job.styles) + s];
            if (style == 255 || seen[style]) throw std::runtime_error("Invalid VHLT feedback style order"); seen[style] = true;
        }
        for (unsigned p = 0; p < f.patches; ++p) {
            const auto &patch = patches[size_t(job.patches) + p];
            if (uint64_t(patch.first) + patch.count > f.vertices || patch.count > f.capacity - 16 || !std::isfinite(patch.samples))
                throw std::runtime_error("Invalid VHLT batch feedback winding");
            seen.fill(false); bool ended = false;
            for (unsigned style : patch.styles) {
                if (style == 255) { ended = true; continue; }
                if (ended || seen[style]) throw std::runtime_error("Invalid VHLT patch feedback styles"); seen[style] = true;
            }
        }
    }
    for (float value : vertices) if (!std::isfinite(value)) throw std::runtime_error("Invalid VHLT feedback vertex");
    const auto start = Clock::now();
    auto upload = [&](DeviceBuffer &buffer, const auto &values) { buffer.upload(values.data(), values.size() * sizeof(values[0]), stream, device); };
    upload(vhlt_batch_light, light); upload(vhlt_batch_normals, normals); upload(vhlt_batch_flags, flags);
    upload(vhlt_batch_patches, patches); upload(vhlt_batch_vertices, vertices); upload(vhlt_batch_styles, styles);
    upload(vhlt_batch_filter_jobs, jobs);
    vhlt_batch_output.reserve(output.size() * sizeof(float)); vhlt_batch_indices.reserve(size_t(weight_count) * sizeof(unsigned));
    vhlt_batch_weights.reserve(size_t(weight_count) * sizeof(float)); vhlt_batch_totals.reserve(size_t(total_count) * sizeof(float));
    vhlt_batch_workspace.reserve(size_t(workspace_count) * sizeof(float)); auto &errors = vhlt_aux_output[2]; errors.initialize(4, stream, 0);
    unsigned count = frame.rows;
    void *prepare[] = {&vhlt_batch_filter_jobs.ptr, &count, &vhlt_batch_normals.ptr, &vhlt_batch_flags.ptr,
        &vhlt_batch_indices.ptr, &vhlt_batch_weights.ptr, &vhlt_batch_totals.ptr, &total_count};
    cuda_check(lm::gpu_api().cuLaunchKernel(vhlt_filter_prepare_batch_kernel, unsigned((total_count + 63) / 64),
        1, 1, 64, 1, 1, 0, stream, prepare, nullptr));
    void *accumulate[] = {&vhlt_batch_filter_jobs.ptr, &count, &vhlt_batch_light.ptr, &vhlt_batch_indices.ptr,
        &vhlt_batch_weights.ptr, &vhlt_batch_totals.ptr, &vhlt_batch_output.ptr, &output_count};
    cuda_check(lm::gpu_api().cuLaunchKernel(vhlt_filter_accumulate_batch_kernel, unsigned((output_count + 127) / 128),
        1, 1, 128, 1, 1, 0, stream, accumulate, nullptr));
    unsigned maximum = 0; for (const auto &job : jobs) maximum = std::max(maximum, job.feedback.samples);
    for (unsigned first = 0; first < maximum; first += 128) {
        void *feedback[] = {&vhlt_batch_filter_jobs.ptr, &count, &vhlt_batch_patches.ptr, &vhlt_batch_vertices.ptr,
            &vhlt_batch_output.ptr, &vhlt_batch_styles.ptr, &vhlt_batch_workspace.ptr, &errors.ptr, &patch_count, &first};
        cuda_check(lm::gpu_api().cuLaunchKernel(vhlt_feedback_batch_kernel, unsigned((patch_count + 31) / 32),
            1, 1, 32, 1, 1, 0, stream, feedback, nullptr));
    }
    errors.stage(4, stream); vhlt_batch_output.stage(output.size() * sizeof(float), stream); vhlt_batch_patches.stage(patches.size() * sizeof(patches[0]), stream);
    cuda_check(lm::gpu_api().cuStreamSynchronize(stream)); unsigned error = 0; errors.read(&error, 4);
    if (error) throw std::runtime_error("VHLT batched feedback failed (" + std::to_string(error) + ")");
    vhlt_batch_output.read(output.data(), output.size() * sizeof(float)); vhlt_batch_patches.read(patches.data(), patches.size() * sizeof(patches[0]));
    GpuReply reply; reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
    write_all(fd, &reply, sizeof reply); write_all(fd, output.data(), output.size() * sizeof(float)); write_all(fd, patches.data(), patches.size() * sizeof(patches[0]));
}

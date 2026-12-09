// Face colors/styles are independent. Only the discarded-light diagnostic
// crosses faces, and its native epsilon/visit order stays serialized on CUDA.
void vhlt_finish_batch_session(int fd, const GpuHeader &frame) {
#ifdef RB_GPU_TESTS
    if (const char *fault = getenv("RB_TEST_GPU_FAULT"); fault && !strcmp(fault, "finish"))
        throw std::runtime_error("Injected VHLT CUDA face finishing failure");
#endif
    if (!frame.rows || frame.rows > 4096) throw std::runtime_error("Invalid VHLT finish batch count");
    std::vector<LMVhltFinishJob> jobs(frame.rows); read_all(fd, jobs.data(), jobs.size() * sizeof(jobs[0]));
    uint64_t light_count = 0, patch_count = 0;
    for (const auto &job : jobs) {
        const auto &c = job.config;
        if (!c.samples || c.samples > (1u << 20) || !c.styles || c.styles > 64 || c.capacity < c.styles || c.capacity > 64 ||
            c.capacity != std::min(64u, c.styles + c.has_emission) || c.patches > (1u << 20) || c.has_emission > 1 ||
            c.circus > 1 || (c.has_emission && c.emitstyle >= 64) || !std::isfinite(c.epsilon) || c.epsilon <= 0 ||
            !std::isfinite(c.discarded) || job.light != light_count || job.patches != patch_count)
            throw std::runtime_error("Invalid VHLT finish batch configuration");
        for (unsigned channel = 0; channel < 3; ++channel)
            if (!std::isfinite(c.ambient[channel]) || !std::isfinite(c.emission[channel]) ||
                !std::isfinite(c.face_center[channel]) || !std::isfinite(c.discard_position[channel]))
                throw std::runtime_error("Invalid VHLT finish color/position");
        for (float value : c.coring) if (!std::isfinite(value)) throw std::runtime_error("Invalid VHLT finish coring");
        light_count = lm::size_add(light_count, lm::size_mul(c.samples, c.capacity * 3)); patch_count = lm::size_add(patch_count, c.patches);
    }
    if (light_count != frame.entries) throw std::runtime_error("Invalid VHLT finish batch light extent");
    std::vector<unsigned char> styles(size_t(frame.rows) * 64); std::vector<float> light(size_t(light_count), 0);
    std::vector<LMNativeFinishPatch> patches(size_t(patch_count), LMNativeFinishPatch{});
    auto receive = [&](auto &values) { read_all(fd, values.data(), values.size() * sizeof(values[0])); };
    receive(styles); receive(light); receive(patches);
    auto check_styles = [](const unsigned char *values, unsigned count) {
        std::array<bool, 64> seen{};
        for (unsigned s = 0; s < 64; ++s) {
            if (s >= count) { if (values[s] != 255) throw std::runtime_error("Invalid VHLT finish style tail"); }
            else {
                if (values[s] >= 64 || seen[values[s]]) throw std::runtime_error("Invalid VHLT finish style order"); seen[values[s]] = true;
            }
        }
    };
    for (unsigned i = 0; i < jobs.size(); ++i) {
        const auto &job = jobs[i]; check_styles(styles.data() + size_t(i) * 64, job.config.styles);
        for (unsigned p = 0; p < job.config.patches; ++p) {
            const auto &patch = patches[size_t(job.patches) + p]; unsigned count = 0;
            while (count < 64 && patch.styles[count] != 255) ++count;
            if (!count) throw std::runtime_error("Missing VHLT finish patch base style"); check_styles(patch.styles, count);
        }
    }
    GpuMemoryStage memory_stage("VHLT batched face finishing");
    uint64_t bytes = lm::size_add(light.size() * sizeof(float), patches.size() * sizeof(patches[0]));
    bytes = lm::size_add(bytes, uint64_t(frame.rows) * (64 + sizeof(LMNativeFinishResult) + 64 * sizeof(float))); require_gpu_memory(bytes);
    const auto start = Clock::now();
    auto upload = [&](DeviceBuffer &buffer, const auto &values) { buffer.upload(values.data(), values.size() * sizeof(values[0]), stream, device); };
    upload(vhlt_batch_finish_styles, styles); upload(vhlt_batch_finish_light, light); upload(vhlt_batch_finish_patches, patches);
    upload(vhlt_batch_finish_jobs, jobs);
    vhlt_batch_finish_metadata.reserve(size_t(frame.rows) * sizeof(LMNativeFinishResult)); vhlt_batch_finish_maxima.reserve(size_t(frame.rows) * 64 * sizeof(float));
    unsigned count = frame.rows;
    void *prepare[] = {&vhlt_batch_finish_jobs.ptr, &count, &vhlt_batch_finish_styles.ptr, &vhlt_batch_finish_light.ptr, &vhlt_batch_finish_metadata.ptr};
    cuda_check(lm::gpu_api().cuLaunchKernel(vhlt_finish_prepare_batch_kernel, count, 1, 1, 128, 1, 1, 0, stream, prepare, nullptr));
    void *maximum[] = {&vhlt_batch_finish_jobs.ptr, &count, &vhlt_batch_finish_light.ptr, &vhlt_batch_finish_metadata.ptr, &vhlt_batch_finish_maxima.ptr};
    cuda_check(lm::gpu_api().cuLaunchKernel(vhlt_finish_maximum_batch_kernel, count, 1, 1, 64, 1, 1, 0, stream, maximum, nullptr));
    void *finish_patches[] = {&vhlt_batch_finish_jobs.ptr, &count, &vhlt_batch_finish_patches.ptr};
    cuda_check(lm::gpu_api().cuLaunchKernel(vhlt_finish_patch_batch_kernel, count, 1, 1, 64, 1, 1, 0, stream, finish_patches, nullptr));
    void *faces[] = {&vhlt_batch_finish_jobs.ptr, &count, &vhlt_batch_finish_maxima.ptr, &vhlt_batch_finish_patches.ptr, &vhlt_batch_finish_metadata.ptr};
    cuda_check(lm::gpu_api().cuLaunchKernel(vhlt_finish_face_batch_kernel, 1, 1, 1, 1, 1, 1, 0, stream, faces, nullptr));
    std::vector<LMNativeFinishResult> metadata(frame.rows);
    vhlt_batch_finish_metadata.stage(metadata.size() * sizeof(metadata[0]), stream); vhlt_batch_finish_light.stage(light.size() * sizeof(float), stream);
    vhlt_batch_finish_patches.stage(patches.size() * sizeof(patches[0]), stream); cuda_check(lm::gpu_api().cuStreamSynchronize(stream));
    vhlt_batch_finish_metadata.read(metadata.data(), metadata.size() * sizeof(metadata[0])); vhlt_batch_finish_light.read(light.data(), light.size() * sizeof(float));
    vhlt_batch_finish_patches.read(patches.data(), patches.size() * sizeof(patches[0]));
    GpuReply reply; reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
    write_all(fd, &reply, sizeof reply); write_all(fd, metadata.data(), metadata.size() * sizeof(metadata[0]));
    write_all(fd, light.data(), light.size() * sizeof(float)); write_all(fd, patches.data(), patches.size() * sizeof(patches[0]));
}

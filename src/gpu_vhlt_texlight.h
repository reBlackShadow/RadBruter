void vhlt_texlight_session(int fd, const GpuHeader &header) {
#ifdef RB_GPU_TESTS
    if (const char *fault = getenv("RB_TEST_GPU_FAULT"); fault && !strcmp(fault, "texlightselection"))
        throw std::runtime_error("Injected VHLT CUDA texture-light selection failure");
#endif
    if (header.rows < 3 || header.rows > 32767 || !header.entries || header.entries > MAX_MAP_ENTITIES)
        throw std::runtime_error("Invalid VHLT texture-light selection dimensions");
    LMVhltTexlightFace face{}; std::vector<float> raw(size_t(header.rows) * 3);
    std::vector<LMVhltTexlightCandidate> candidates(size_t(header.entries));
    read_all(fd, &face, sizeof face); read_all(fd, raw.data(), raw.size() * sizeof(float));
    read_all(fd, candidates.data(), candidates.size() * sizeof(candidates[0]));
    for (float v : face.normal) if (!std::isfinite(v)) throw std::runtime_error("Invalid VHLT texture-light normal");
    for (float v : face.offset) if (!std::isfinite(v)) throw std::runtime_error("Invalid VHLT texture-light offset");
    for (float v : raw) if (!std::isfinite(v)) throw std::runtime_error("Invalid VHLT texture-light vertex");
    for (const auto &candidate : candidates) {
        for (float v : candidate.origin) if (!std::isfinite(v)) throw std::runtime_error("Invalid VHLT texture-light origin");
        if (candidate.flags > 3 || !std::isfinite(candidate.range) || !std::isfinite(candidate.plane_range))
            throw std::runtime_error("Invalid VHLT texture-light range");
    }
    GpuMemoryStage memory_stage("VHLT texture-light selection");
    require_gpu_memory(raw.size() * sizeof(float) + candidates.size() * sizeof(candidates[0]) + sizeof(unsigned));
    const auto start = Clock::now(); DeviceBuffer points, lights, result;
    points.upload(raw.data(), raw.size() * sizeof(float), stream, device);
    lights.upload(candidates.data(), candidates.size() * sizeof(candidates[0]), stream, device); result.reserve(sizeof(unsigned));
    unsigned count = unsigned(candidates.size()), vertices = header.rows;
    void *args[]{&face, &points.ptr, &vertices, &lights.ptr, &count, &result.ptr};
    cuda_check(lm::gpu_api().cuLaunchKernel(vhlt_texlight_kernel, 1, 1, 1, 1, 1, 1, 0, stream, args, nullptr));
    unsigned selected = ~0u; result.download(&selected, sizeof selected, stream);
    if (selected != ~0u && selected >= count) throw std::runtime_error("Invalid VHLT texture-light selection result");
    GpuReply reply; reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
    write_all(fd, &reply, sizeof reply); write_all(fd, &selected, sizeof selected);
}

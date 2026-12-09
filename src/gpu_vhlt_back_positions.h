void vhlt_back_position_session(int fd, const GpuHeader &frame) {
#ifdef RB_GPU_TESTS
    if (const char *fault = getenv("RB_TEST_GPU_FAULT"); fault && !strcmp(fault, "backpositions"))
        throw std::runtime_error("Injected VHLT CUDA translucent back position failure");
#endif
    if (!frame.rows || frame.rows > (1u << 16) || frame.entries || !vhlt_fragment_config.faces)
        throw std::runtime_error("Invalid VHLT translucent back position batch");
    std::vector<LMVhltBackPositionQuery> queries(frame.rows); std::vector<std::array<float, 3>> output(frame.rows);
    read_all(fd, queries.data(), queries.size() * sizeof(queries[0]));
    for (const auto &query : queries) {
        if (query.mode > 1 || query.face >= vhlt_fragment_config.faces || !std::isfinite(query.depth))
            throw std::runtime_error("Invalid VHLT translucent back position query");
        for (float v : query.position) if (!std::isfinite(v)) throw std::runtime_error("Invalid VHLT translucent sample position");
        for (float v : query.normal) if (!std::isfinite(v)) throw std::runtime_error("Invalid VHLT translucent sample normal");
    }
    GpuMemoryStage memory_stage("VHLT translucent back positions");
    require_gpu_memory(uint64_t(frame.rows) * (sizeof(queries[0]) + sizeof(output[0])) + 4);
    const auto start = Clock::now();
    auto &input = vhlt_aux_input[0], &result = vhlt_aux_output[0], &errors = vhlt_aux_output[2];
    input.upload(queries.data(), queries.size() * sizeof(queries[0]), stream, device); result.reserve(output.size() * sizeof(output[0]));
    errors.initialize(4, stream, 0); unsigned count = frame.rows;
    void *args[]{&vhlt_fragment_faces.ptr, &input.ptr, &count, &result.ptr, &errors.ptr};
    cuda_check(lm::gpu_api().cuLaunchKernel(vhlt_back_position_kernel, (count + 63) / 64, 1, 1, 64, 1, 1, 0, stream, args, nullptr));
    unsigned error = 0; errors.download(&error, sizeof error, stream);
    if (error) throw std::runtime_error("VHLT CUDA translucent back position construction failed");
    result.download(output.data(), output.size() * sizeof(output[0]), stream);
    GpuReply reply; reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
    write_all(fd, &reply, sizeof reply); write_all(fd, output.data(), output.size() * sizeof(output[0]));
}

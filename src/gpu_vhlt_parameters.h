void vhlt_parameter_session(int fd, const GpuHeader &header) {
#ifdef RB_GPU_TESTS
    if (const char *fault = getenv("RB_TEST_GPU_FAULT"); fault && !strcmp(fault, "parameters"))
        throw std::runtime_error("Injected VHLT CUDA material parameter failure");
#endif
    if (!header.rows || header.rows > (1u << 24) || header.entries) throw std::runtime_error("Invalid VHLT parameter batch");
    std::vector<LMVhltParameter> input(header.rows); std::vector<std::array<float,3>> output(header.rows);
    read_all(fd, input.data(), input.size() * sizeof(input[0]));
    for (const auto &value : input)
        if (value.operation > 5 || value.math_mode > 1 || value.math_mode != input[0].math_mode ||
            !std::isfinite(value.first) || !std::isfinite(value.second))
            throw std::runtime_error("Invalid VHLT material parameter");
    GpuMemoryStage memory_stage("VHLT material parameter conversion");
    require_gpu_memory(uint64_t(header.rows) * (sizeof(LMVhltParameter) + sizeof(output[0])));
    const auto start = Clock::now(); DeviceBuffer data, result;
    unsigned mode = input[0].math_mode; void *mode_args[]{&mode};
    cuda_check(lm::gpu_api().cuLaunchKernel(native_math_mode_kernel, 1, 1, 1, 1, 1, 1, 0, stream, mode_args, nullptr));
    data.upload(input.data(), input.size() * sizeof(input[0]), stream, device); result.reserve(output.size() * sizeof(output[0]));
    unsigned count = header.rows; void *args[] = {&data.ptr, &count, &result.ptr};
    cuda_check(lm::gpu_api().cuLaunchKernel(vhlt_parameter_kernel, (count + 127) / 128, 1, 1, 128, 1, 1, 0, stream, args, nullptr));
    result.download(output.data(), output.size() * sizeof(output[0]), stream);
    GpuReply reply; reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
    write_all(fd, &reply, sizeof reply); write_all(fd, output.data(), output.size() * sizeof(output[0]));
}

void propagate_vhlt_sample_grids(const std::vector<LMVhltSamplePropagationJob> &jobs, std::vector<LMVhltSurfaceSample> &samples) {
    GpuMemoryStage memory_stage("VHLT valid-sample propagation");
    auto &data = vhlt_aux_input[0], &job_data = vhlt_aux_input[1];
    for (unsigned first = 0; first < jobs.size();) {
        unsigned last = first, points = 0;
        while (last < jobs.size() && uint64_t(points) + jobs[last].count <= (1u << 20)) points += jobs[last++].count;
        if (last == first) throw std::runtime_error("VHLT sample grid exceeds its native propagation limit");
        unsigned offset = jobs[first].first; std::vector<LMVhltSamplePropagationJob> tile(jobs.begin() + first, jobs.begin() + last);
        for (auto &job : tile) job.first -= offset;
        require_gpu_memory(uint64_t(points) * sizeof(samples[0]) + tile.size() * sizeof(tile[0]));
        data.upload(samples.data() + offset, size_t(points) * sizeof(samples[0]), stream, device);
        job_data.upload(tile.data(), tile.size() * sizeof(tile[0]), stream, device); unsigned count = unsigned(tile.size());
        void *args[]{&job_data.ptr, &count, &data.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(vhlt_sample_propagation_kernel, (count + 63) / 64, 1, 1, 64, 1, 1, 0, stream, args, nullptr));
        data.download(samples.data() + offset, size_t(points) * sizeof(samples[0]), stream); first = last;
    }
}
void vhlt_sample_propagation_session(int fd, const GpuHeader &frame) {
#ifdef RB_GPU_TESTS
    if (const char *fault = getenv("RB_TEST_GPU_FAULT"); fault && !strcmp(fault, "samplepropagation"))
        throw std::runtime_error("Injected VHLT CUDA sample propagation failure");
#endif
    if (!frame.rows || frame.rows > 4096 || !frame.entries || frame.entries > (1u << 28))
        throw std::runtime_error("Invalid VHLT sample propagation batch");
    std::vector<LMVhltSamplePropagationJob> jobs(frame.rows); std::vector<LMVhltSurfaceSample> samples(size_t(frame.entries));
    read_all(fd, jobs.data(), jobs.size() * sizeof(jobs[0])); read_all(fd, samples.data(), samples.size() * sizeof(samples[0]));
    unsigned expected = 0;
    for (const auto &job : jobs) {
        if (!job.width || !job.height || job.width > 65536 || job.height > 65536 || job.first != expected ||
            !job.count || job.count > (1u << 20) || uint64_t(job.width) * job.height != job.count ||
            uint64_t(job.first) + job.count > samples.size()) throw std::runtime_error("Invalid VHLT sample propagation grid");
        expected += job.count;
    }
    if (expected != samples.size()) throw std::runtime_error("Invalid VHLT sample propagation ranges");
    for (const auto &sample : samples) {
        if (sample.flag > 5 || sample.surface >= vhlt_fragment_config.faces) throw std::runtime_error("Invalid VHLT sample propagation flag/surface");
        for (float v : sample.point) if (!std::isfinite(v)) throw std::runtime_error("Invalid VHLT propagation point");
        for (float v : sample.position) if (!std::isfinite(v)) throw std::runtime_error("Invalid VHLT propagation tracing position");
    }
    const auto start = Clock::now(); propagate_vhlt_sample_grids(jobs, samples);
    GpuReply reply; reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
    write_all(fd, &reply, sizeof reply); write_all(fd, samples.data(), samples.size() * sizeof(samples[0]));
}

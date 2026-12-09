// Each face uses the unchanged subdivision/hunt equations. Only integer
// output packing is on the host; total area is accumulated in native order.
void vhlt_patch_batch_session(int fd, const GpuHeader &frame, LMVhltPatchConfig config,
    LMNativeTransferDeviceScene world) {
    if (!frame.rows || frame.rows > MAX_MAP_FACES || frame.entries) throw std::runtime_error("Invalid VHLT patch batch dimensions");
    std::vector<LMVhltPatchJob> jobs(frame.rows); read_all(fd, jobs.data(), jobs.size() * sizeof(jobs[0]));
    for (const auto &job : jobs) {
        if (job.winding.count < 3 || job.winding.count > 128 || !job.edges || job.edges > 32767 ||
            job.prepared_center > 1 || (!job.prepared_center && job.edges > 128) || job.style < 0 || job.style >= 64 ||
            job.bounce_style < -1 || job.bounce_style >= 64 || job.has_custom_light > 1 || job.has_texture_color > 1 ||
            job.has_custom_chop > 1 || job.has_emission_scale > 1 || job.world > 1 || job.hidden > 1 || job.raw_winding > 1 ||
            (job.opaque != ~0u && job.opaque > 3)) throw std::runtime_error("Invalid VHLT batch patch job");
        for (unsigned i = 0; i < job.winding.count; ++i) for (float value : job.winding.point[i])
            if (!std::isfinite(value)) throw std::runtime_error("Invalid VHLT batch patch vertex");
    }
    GpuMemoryStage memory_stage("VHLT batched patch geometry"); const auto start = Clock::now();
    vhlt_patch_jobs.upload(jobs.data(), jobs.size() * sizeof(jobs[0]), stream, device);
    vhlt_patch_summaries.reserve(jobs.size() * sizeof(LMVhltPatchSummary));
    size_t available = 0, total = 0; cuda_check(lm::gpu_api().cuMemGetInfo(&available, &total));
    uint64_t per_face = 64ull * sizeof(LMWinding128) + 4096ull * sizeof(LMVhltPatchResult);
    unsigned tile = available ? unsigned(std::max<uint64_t>(1, std::min<uint64_t>(512, available / 4 / per_face))) : 1;
    tile = std::min(tile, frame.rows); require_gpu_memory(uint64_t(tile) * per_face);
    vhlt_patch_batch_strips.reserve(size_t(tile) * 64 * sizeof(LMWinding128));
    vhlt_patch_batch_workspace.reserve(size_t(tile) * 4096 * sizeof(LMVhltPatchResult));
    std::vector<LMVhltPatchSummary> summaries(frame.rows); std::vector<unsigned> offsets(size_t(frame.rows) + 1);
    std::vector<LMVhltPatchResult> patches; auto &errors = vhlt_aux_output[2]; errors.initialize(4, stream, 0);
    for (unsigned first = 0; first < frame.rows;) {
        unsigned count = std::min(tile, frame.rows - first);
        CUdeviceptr input = vhlt_patch_jobs.ptr + size_t(first) * sizeof(jobs[0]);
        CUdeviceptr summary = vhlt_patch_summaries.ptr + size_t(first) * sizeof(summaries[0]);
        void *build[] = {&input, &count, &config, &vhlt_patch_batch_strips.ptr, &vhlt_patch_batch_workspace.ptr, &summary, &errors.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(vhlt_patch_batch_build_kernel, (count + 31) / 32,
            1, 1, 32, 1, 1, 0, stream, build, nullptr));
        errors.stage(4, stream); copy_gpu_buffer(summary, vhlt_patch_summaries.staging + size_t(first) * sizeof(summaries[0]), count * sizeof(summaries[0]), stream);
        cuda_check(lm::gpu_api().cuStreamSynchronize(stream)); unsigned error = 0; errors.read(&error, 4);
        if (error) throw std::runtime_error("VHLT CUDA patch batch subdivision failed (" + std::to_string(error) + ")");
        memcpy(summaries.data() + first, static_cast<const char *>(vhlt_patch_summaries.host) + size_t(first) * sizeof(summaries[0]), count * sizeof(summaries[0]));
        std::vector<unsigned> local_offsets(size_t(count) + 1);
        for (unsigned i = 0; i < count; ++i) {
            if (summaries[first + i].patches > 4096 || uint64_t(offsets[first + i]) + summaries[first + i].patches > (1u << 20))
                throw std::runtime_error("VHLT CUDA patch batch exceeds output limits");
            local_offsets[i + 1] = local_offsets[i] + summaries[first + i].patches;
            offsets[first + i + 1] = offsets[first + i] + summaries[first + i].patches;
        }
        unsigned rows = local_offsets.back(); patches.resize(offsets[first + count]);
        vhlt_patch_offsets.upload(local_offsets.data(), local_offsets.size() * sizeof(unsigned), stream, device);
        vhlt_patch_batch_output.reserve(size_t(rows) * sizeof(LMVhltPatchResult));
        if (rows) {
            void *finish[] = {&input, &count, &vhlt_patch_offsets.ptr, &config, &world, &rows,
                &vhlt_patch_batch_workspace.ptr, &vhlt_patch_batch_output.ptr, &errors.ptr};
            cuda_check(lm::gpu_api().cuLaunchKernel(vhlt_patch_batch_finish_kernel, (rows + 63) / 64,
                1, 1, 64, 1, 1, 0, stream, finish, nullptr));
        }
        errors.stage(4, stream); vhlt_patch_batch_output.stage(size_t(rows) * sizeof(LMVhltPatchResult), stream);
        cuda_check(lm::gpu_api().cuStreamSynchronize(stream)); errors.read(&error, 4);
        if (error) throw std::runtime_error("VHLT CUDA patch batch hunting failed (" + std::to_string(error) + ")");
        vhlt_patch_batch_output.read(patches.data() + offsets[first], size_t(rows) * sizeof(LMVhltPatchResult)); first += count;
    }
    unsigned count = frame.rows; void *area[] = {&vhlt_patch_jobs.ptr, &vhlt_patch_summaries.ptr, &count};
    cuda_check(lm::gpu_api().cuLaunchKernel(vhlt_patch_area_prefix_kernel, 1, 1, 1, 1, 1, 1, 0, stream, area, nullptr));
    vhlt_patch_summaries.download(summaries.data(), summaries.size() * sizeof(summaries[0]), stream);
    GpuReply reply; reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
    write_all(fd, &reply, sizeof reply); write_all(fd, summaries.data(), summaries.size() * sizeof(summaries[0]));
    write_all(fd, offsets.data(), offsets.size() * sizeof(unsigned)); write_all(fd, patches.data(), patches.size() * sizeof(patches[0]));
}

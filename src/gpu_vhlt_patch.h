// Included inside GPU. A face stream shares the uploaded BSP and opaque scene.
void vhlt_patch_geometry_session(int fd, const GpuHeader &frame) {
#ifdef RB_GPU_TESTS
    if (const char *fault = getenv("RB_TEST_GPU_FAULT"); fault && !strcmp(fault, "patchgeometry"))
        throw std::runtime_error("Injected VHLT CUDA patch geometry failure");
#endif
    LMVhltPatchConfig c{}; read_all(fd, &c, sizeof c); const auto &t = c.trace;
    if (!c.nodes || c.nodes > MAX_MAP_NODES || !c.leaves || c.leaves > MAX_MAP_LEAFS ||
        c.nodes != t.nodes || frame.rows != c.nodes || frame.entries != c.leaves ||
        t.opaque_nodes > MAX_MAP_NODES || t.faces > MAX_MAP_FACES || t.models > MAX_MAP_FACES ||
        t.edges > (1u << 24) || t.canvas > (1u << 30) || t.sdhlt || t.studio_models ||
        t.studio_facets || t.studio_planes || t.studio_nodes || t.studio_links ||
        c.texscale > 1 || c.subdivide > 1 || c.no_emitter_range > 1 ||
        !std::isfinite(c.chop) || !std::isfinite(c.texchop) || !std::isfinite(c.threshold) ||
        !std::isfinite(c.reflect_gamma) || !std::isfinite(c.reflect_scale))
        throw std::runtime_error("Invalid VHLT CUDA patch geometry scene");
    LMNativeShadowScene scene; size_native_shadow(scene, t);
    std::vector<LMTraceNode> nodes(c.nodes); std::vector<int> leaf_contents(c.leaves);
    auto receive = [&](auto &values) { read_all(fd, values.data(), values.size() * sizeof(values[0])); };
    lm_shadow_arrays(scene, receive); receive(nodes); receive(leaf_contents);
    for (const auto &node : nodes) {
        if (!std::isfinite(node.dist)) throw std::runtime_error("Invalid VHLT patch BSP distance");
        for (float v : node.normal) if (!std::isfinite(v)) throw std::runtime_error("Invalid VHLT patch BSP normal");
        for (int child : node.children)
            if ((child >= 0 && unsigned(child) >= c.nodes) || (child < 0 && uint64_t(-int64_t(child) - 1) >= c.leaves))
                throw std::runtime_error("Invalid VHLT patch BSP child");
    }
    for (const auto &node : scene.opaque_nodes)
        if (uint64_t(node.first) + node.count > t.faces) throw std::runtime_error("Invalid VHLT patch opaque face range");
    for (const auto &face : scene.faces)
        if (uint64_t(face.first) + face.count > t.edges || (face.alpha &&
            (!face.width || !face.height || uint64_t(face.canvas) + uint64_t(face.width) * face.height > t.canvas)))
            throw std::runtime_error("Invalid VHLT patch opaque texture or edges");
    for (const auto &model : scene.models)
        if (model.root < 0 || unsigned(model.root) >= t.opaque_nodes || model.solid > 1)
            throw std::runtime_error("Invalid VHLT patch opaque root");
    GpuMemoryStage memory_stage("VHLT patch geometry");
    uint64_t bytes = sizeof(LMVhltPatchJob) + sizeof(LMVhltPatchSummary) + 4 +
        64ull * sizeof(LMWinding128) + 4096ull * sizeof(LMVhltPatchResult);
    auto add_size = [&](const auto &values) { bytes = lm::size_add(bytes, lm::size_mul(values.size(), sizeof(values[0]))); };
    add_size(nodes); add_size(leaf_contents); lm_shadow_arrays(scene, add_size); require_gpu_memory(bytes);
    DeviceBuffer bsp, contents, models, opaque_nodes, faces, edges, canvas, input, strips, patches, summary, errors;
    auto upload = [&](DeviceBuffer &buffer, const auto &values) {
        buffer.upload(values.data(), values.size() * sizeof(values[0]), stream, device);
    };
    upload(bsp, nodes); upload(contents, leaf_contents); upload(models, scene.models);
    upload(opaque_nodes, scene.opaque_nodes); upload(faces, scene.faces); upload(edges, scene.edges); upload(canvas, scene.canvas);
    input.reserve(sizeof(LMVhltPatchJob)); strips.reserve(64 * sizeof(LMWinding128));
    patches.reserve(4096 * sizeof(LMVhltPatchResult)); summary.reserve(sizeof(LMVhltPatchSummary));
    LMNativeTransferDeviceScene world{}; world.config.geometry.trace = t; world.config.geometry.leaves = c.leaves;
    world.bsp = reinterpret_cast<const LMTraceNode *>(bsp.ptr); world.contents = reinterpret_cast<const int *>(contents.ptr);
    world.models = reinterpret_cast<const LMNativeOpaqueModel *>(models.ptr);
    world.opaque_nodes = reinterpret_cast<const LMNativeOpaqueNode *>(opaque_nodes.ptr);
    world.faces = reinterpret_cast<const LMNativeOpaqueFace *>(faces.ptr); world.edges = reinterpret_cast<const float *>(edges.ptr);
    world.canvas = reinterpret_cast<const unsigned char *>(canvas.ptr);
    GpuReply ready; write_all(fd, &ready, sizeof ready);
    DeviceBuffer winding_points, winding_endpoints, winding_offset, winding_result, winding_ranges;
    for (;;) {
        GpuHeader request{}; read_all(fd, &request, sizeof request);
        if (request.magic == vhlt_parameter_gpu_magic) { vhlt_parameter_session(fd, request); continue; }
        if (request.magic == vhlt_texlight_select_gpu_magic) { vhlt_texlight_session(fd, request); continue; }
        if (request.magic == vhlt_patch_end_gpu_magic) {
            if (request.rows || request.entries) throw std::runtime_error("Invalid VHLT patch end frame");
            GpuReply done; write_all(fd, &done, sizeof done); return;
        }
        if (request.magic == vhlt_patch_batch_gpu_magic) {
            vhlt_patch_batch_session(fd, request, c, world); continue;
        }
        if (request.magic == vhlt_patch_winding_batch_gpu_magic) {
#ifdef RB_GPU_TESTS
            if (const char *fault = getenv("RB_TEST_GPU_FAULT"); fault && !strcmp(fault, "winding"))
                throw std::runtime_error("Injected VHLT CUDA raw winding failure");
#endif
            unsigned count = request.rows;
            if (!count || count > MAX_MAP_FACES || request.entries > (1u << 24))
                throw std::runtime_error("Invalid VHLT model winding dimensions");
            std::vector<LMVhltWindingRange> ranges(count); std::vector<float> raw(size_t(request.entries) * 3), endpoint_values(size_t(request.entries) * 6);
            float offset[3]; receive(ranges); receive(raw); receive(endpoint_values); read_all(fd, offset, sizeof offset);
            unsigned expected = 0;
            for (const auto &range : ranges) {
                if (range.first != expected || (range.count && range.count < 3) || range.count > 32767 ||
                    uint64_t(range.first) + range.count > request.entries) throw std::runtime_error("Invalid VHLT model winding range");
                expected += range.count;
            }
            if (expected != request.entries) throw std::runtime_error("Incomplete VHLT model winding ranges");
            for (float v : raw) if (!std::isfinite(v)) throw std::runtime_error("Invalid VHLT model winding vertex");
            for (float v : endpoint_values) if (!std::isfinite(v)) throw std::runtime_error("Invalid VHLT model winding endpoint");
            for (float v : offset) if (!std::isfinite(v)) throw std::runtime_error("Invalid VHLT model winding offset");
            const auto start = Clock::now(); upload(winding_points, raw); upload(winding_endpoints, endpoint_values); upload(winding_ranges, ranges);
            winding_offset.upload(offset, sizeof offset, stream, device); winding_result.reserve(size_t(count) * sizeof(LMVhltPatchWindingResult));
            errors.initialize(4, stream, 0);
            void *args[] = {&winding_points.ptr, &winding_endpoints.ptr, &winding_ranges.ptr, &count, &winding_offset.ptr, &winding_result.ptr, &errors.ptr};
            cuda_check(lm::gpu_api().cuLaunchKernel(vhlt_model_winding_kernel, (count + 31) / 32, 1, 1, 32, 1, 1, 0, stream, args, nullptr));
            std::vector<LMVhltPatchWindingResult> result(count); errors.stage(4, stream); winding_result.stage(result.size() * sizeof(result[0]), stream);
            cuda_check(lm::gpu_api().cuStreamSynchronize(stream)); unsigned error = 0; errors.read(&error, 4);
            if (error) throw std::runtime_error("VHLT CUDA model winding exceeds native patch limit");
            winding_result.read(result.data(), result.size() * sizeof(result[0]));
            GpuReply reply; reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
            write_all(fd, &reply, sizeof reply); write_all(fd, result.data(), result.size() * sizeof(result[0])); continue;
        }
        if (request.magic == vhlt_patch_winding_gpu_magic) {
#ifdef RB_GPU_TESTS
            if (const char *fault = getenv("RB_TEST_GPU_FAULT"); fault && !strcmp(fault, "winding"))
                throw std::runtime_error("Injected VHLT CUDA raw winding failure");
#endif
            unsigned count = request.rows;
            if (count < 3 || count > 32767 || request.entries != uint64_t(count) * 2)
                throw std::runtime_error("Invalid VHLT raw winding dimensions");
            require_gpu_memory(lm::size_add(bytes, uint64_t(count) * 9 * sizeof(float) + sizeof(LMVhltPatchWindingResult) + 12));
            std::vector<float> raw(size_t(count) * 3), endpoint_values(size_t(count) * 6); float offset[3];
            read_all(fd, raw.data(), raw.size() * sizeof(float));
            read_all(fd, endpoint_values.data(), endpoint_values.size() * sizeof(float)); read_all(fd, offset, sizeof offset);
            for (float v : raw) if (!std::isfinite(v)) throw std::runtime_error("Invalid VHLT raw winding vertex");
            for (float v : endpoint_values) if (!std::isfinite(v)) throw std::runtime_error("Invalid VHLT raw winding endpoint");
            for (float v : offset) if (!std::isfinite(v)) throw std::runtime_error("Invalid VHLT raw winding offset");
            const auto start = Clock::now(); upload(winding_points, raw); upload(winding_endpoints, endpoint_values);
            winding_offset.upload(offset, sizeof offset, stream, device); winding_result.reserve(sizeof(LMVhltPatchWindingResult));
            errors.initialize(4, stream, 0);
            void *args[] = {&winding_points.ptr, &winding_endpoints.ptr, &count, &winding_offset.ptr, &winding_result.ptr, &errors.ptr};
            cuda_check(lm::gpu_api().cuLaunchKernel(vhlt_patch_winding_kernel, 1, 1, 1, 1, 1, 1, 0, stream, args, nullptr));
            unsigned error = 0; errors.download(&error, sizeof error, stream);
            if (error) throw std::runtime_error("VHLT CUDA raw winding exceeds native patch limit");
            LMVhltPatchWindingResult result{}; winding_result.download(&result, sizeof result, stream);
            GpuReply reply; reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
            write_all(fd, &reply, sizeof reply); write_all(fd, &result, sizeof result); continue;
        }
        if (request.magic != vhlt_patch_face_gpu_magic || request.rows != 1 || request.entries)
            throw std::runtime_error("Invalid VHLT patch face frame");
        LMVhltPatchJob job{}; read_all(fd, &job, sizeof job);
        if (job.winding.count < 3 || job.winding.count > 128 || !job.edges || job.edges > 32767 ||
            job.prepared_center > 1 || (!job.prepared_center && job.edges > 128) ||
            job.style < 0 || job.style >= 64 || job.bounce_style < -1 || job.bounce_style >= 64 ||
            job.has_custom_light > 1 || job.has_texture_color > 1 || job.has_custom_chop > 1 ||
            job.has_emission_scale > 1 || job.world > 1 || job.hidden > 1 || job.raw_winding > 1 ||
            (job.opaque != ~0u && job.opaque > 3)) throw std::runtime_error("Invalid VHLT patch face input");
        for (unsigned i = 0; i < job.winding.count; ++i)
            for (float v : job.winding.point[i]) if (!std::isfinite(v)) throw std::runtime_error("Invalid VHLT patch vertex");
        const auto start = Clock::now(); input.upload(&job, sizeof job, stream, device); errors.initialize(4, stream, 0);
        void *build[] = {&input.ptr, &c, &strips.ptr, &patches.ptr, &summary.ptr, &errors.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(vhlt_patch_build_kernel, 1, 1, 1, 1, 1, 1, 0, stream, build, nullptr));
        unsigned error = 0; LMVhltPatchSummary result{};
        errors.stage(4, stream); summary.stage(sizeof result, stream);
        cuda_check(lm::gpu_api().cuStreamSynchronize(stream)); errors.read(&error, 4); summary.read(&result, sizeof result);
        if (error) throw std::runtime_error("VHLT CUDA patch subdivision failed (" + std::to_string(error) + ")");
        if (result.patches > 4096) throw std::runtime_error("Invalid VHLT CUDA patch output count");
        unsigned count = result.patches;
        void *finish[] = {&input.ptr, &c, &world, &count, &patches.ptr, &errors.ptr};
        if (count) cuda_check(lm::gpu_api().cuLaunchKernel(vhlt_patch_finish_kernel, (count + 63) / 64, 1, 1, 64, 1, 1, 0, stream, finish, nullptr));
        std::vector<LMVhltPatchResult> output(count);
        errors.stage(4, stream); patches.stage(output.size() * sizeof(output[0]), stream);
        cuda_check(lm::gpu_api().cuStreamSynchronize(stream)); errors.read(&error, 4);
        if (error) throw std::runtime_error("VHLT CUDA patch origin hunting failed (" + std::to_string(error) + ")");
        patches.read(output.data(), output.size() * sizeof(output[0]));
        GpuReply reply; reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
        write_all(fd, &reply, sizeof reply); write_all(fd, &result, sizeof result);
        write_all(fd, output.data(), output.size() * sizeof(output[0]));
    }
}

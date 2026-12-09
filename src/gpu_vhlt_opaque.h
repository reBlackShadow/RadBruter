void vhlt_opaque_session(int fd, const GpuHeader &header) {
#ifdef RB_GPU_TESTS
    if (const char *fault = getenv("RB_TEST_GPU_FAULT"); fault && !strcmp(fault, "opaquegeometry"))
        throw std::runtime_error("Injected VHLT CUDA opaque geometry failure");
#endif
    LMVhltOpaqueBatch batch; read_all(fd, &batch.config, sizeof batch.config); const auto &c = batch.config;
    if (!c.faces || c.faces > MAX_MAP_FACES || !c.nodes || c.nodes > MAX_MAP_NODES || !c.models ||
        c.models > MAX_MAP_MODELS || !c.points || c.points > (1u << 24) || header.rows != c.faces || header.entries != c.points)
        throw std::runtime_error("Invalid VHLT opaque geometry dimensions");
    batch.faces.resize(c.faces); batch.nodes.resize(c.nodes); batch.models.resize(c.models);
    batch.points.resize(c.points); batch.edges.resize(c.points);
    auto receive = [&](auto &values) { read_all(fd, values.data(), values.size() * sizeof(values[0])); };
    receive(batch.faces); receive(batch.nodes); receive(batch.models); receive(batch.points);
    unsigned point_cursor = 0;
    for (unsigned i = 0; i < c.faces; ++i) {
        const auto &face = batch.faces[i];
        if (face.source != i || face.first != point_cursor || face.count > 32767 ||
            uint64_t(face.first) + face.count > c.points || face.side > 1 || face.alpha > 1 || face.reserved ||
            !std::isfinite(face.distance)) throw std::runtime_error("Invalid VHLT opaque face");
        for (float v : face.normal) if (!std::isfinite(v)) throw std::runtime_error("Invalid VHLT opaque normal");
        point_cursor += face.count;
    }
    if (point_cursor != c.points) throw std::runtime_error("Invalid VHLT opaque vertex count");
    std::vector<bool> owners(c.faces);
    for (const auto &node : batch.nodes) {
        if (uint64_t(node.first) + node.count > c.faces) throw std::runtime_error("Invalid VHLT opaque node faces");
        unsigned first = node.count ? batch.faces[node.first].first : 0, points = 0;
        for (unsigned i = 0; i < node.count; ++i) {
            if (owners[node.first + i]) throw std::runtime_error("Overlapping VHLT opaque BSP face ranges");
            owners[node.first + i] = true; points += batch.faces[node.first + i].count;
        }
        if (node.point_first != first || node.point_capacity != points) throw std::runtime_error("Invalid VHLT opaque scratch range");
    }
    for (const auto &point : batch.points) for (float v : point)
        if (!std::isfinite(v)) throw std::runtime_error("Invalid VHLT opaque vertex");
    for (const auto &model : batch.models) for (unsigned a = 0; a < 3; ++a)
        if (!std::isfinite(model.mins[a]) || !std::isfinite(model.maxs[a])) throw std::runtime_error("Invalid VHLT opaque model bounds");
    GpuMemoryStage memory_stage("VHLT opaque geometry");
    require_gpu_memory(uint64_t(c.faces) * sizeof(LMVhltOpaqueFace) + uint64_t(c.nodes) * sizeof(LMVhltOpaqueRange) +
        uint64_t(c.models) * sizeof(LMVhltOpaqueBounds) + uint64_t(c.points) * (3 * sizeof(batch.points[0]) + sizeof(batch.edges[0])) + 4);
    const auto start = Clock::now(); DeviceBuffer faces, nodes, models, points, edges, merge_scratch(false), pack_scratch(false), errors;
    auto upload = [&](DeviceBuffer &buffer, const auto &values) { buffer.upload(values.data(), values.size() * sizeof(values[0]), stream, device); };
    upload(faces, batch.faces); upload(nodes, batch.nodes); upload(models, batch.models); upload(points, batch.points);
    edges.initialize(size_t(c.points) * sizeof(batch.edges[0]), stream, 0);
    merge_scratch.reserve(size_t(c.points) * sizeof(batch.points[0])); pack_scratch.reserve(size_t(c.points) * sizeof(batch.points[0]));
    errors.initialize(4, stream, 0);
    unsigned count = c.faces; void *prepare[]{&faces.ptr, &count, &points.ptr};
    cuda_check(lm::gpu_api().cuLaunchKernel(vhlt_opaque_prepare_kernel, (count + 63) / 64, 1, 1, 64, 1, 1, 0, stream, prepare, nullptr));
    count = c.nodes; void *merge[]{&faces.ptr, &nodes.ptr, &count, &points.ptr, &merge_scratch.ptr, &pack_scratch.ptr, &errors.ptr};
    cuda_check(lm::gpu_api().cuLaunchKernel(vhlt_opaque_merge_kernel, (count + 63) / 64, 1, 1, 64, 1, 1, 0, stream, merge, nullptr));
    count = c.faces; void *finish[]{&faces.ptr, &count, &points.ptr, &edges.ptr};
    cuda_check(lm::gpu_api().cuLaunchKernel(vhlt_opaque_edge_kernel, (count + 63) / 64, 1, 1, 64, 1, 1, 0, stream, finish, nullptr));
    count = c.models; void *bounds[]{&models.ptr, &count};
    cuda_check(lm::gpu_api().cuLaunchKernel(vhlt_opaque_bounds_kernel, (count + 63) / 64, 1, 1, 64, 1, 1, 0, stream, bounds, nullptr));
    unsigned error = 0; errors.download(&error, sizeof error, stream);
    if (error) throw std::runtime_error("VHLT CUDA opaque merge exceeded its native geometry allocation");
    faces.download(batch.faces.data(), batch.faces.size() * sizeof(batch.faces[0]), stream);
    nodes.download(batch.nodes.data(), batch.nodes.size() * sizeof(batch.nodes[0]), stream);
    models.download(batch.models.data(), batch.models.size() * sizeof(batch.models[0]), stream);
    points.download(batch.points.data(), batch.points.size() * sizeof(batch.points[0]), stream);
    edges.download(batch.edges.data(), batch.edges.size() * sizeof(batch.edges[0]), stream);
    GpuReply reply; reply.seconds = std::chrono::duration<double>(Clock::now() - start).count(); write_all(fd, &reply, sizeof reply);
    auto send = [&](const auto &values) { write_all(fd, values.data(), values.size() * sizeof(values[0])); };
    send(batch.faces); send(batch.nodes); send(batch.models); send(batch.points); send(batch.edges);
}

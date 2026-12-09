// Included inside GPU. Grids and transforms remain in the position-map buffers;
// only source edge topology and the already CUDA-built transition matrices arrive.
void vhlt_fragment_setup_session(int fd, const GpuHeader &frame) {
    LMVhltFragmentBatch batch; auto &c = batch.config; read_all(fd, &c, sizeof c);
    vhlt_fragment_config = {};
    if (!c.faces || c.faces > MAX_MAP_FACES || c.faces != vhlt_position_maps.size() ||
        c.faces != vhlt_position_grids.size() || !c.max_edges || c.max_edges > 32767 ||
        c.faces != vhlt_position_map_views.size() || c.faces != vhlt_position_grid_views.size() ||
        c.edges > (1u << 24) || c.grids > (1u << 30) || frame.rows != c.faces || frame.entries != c.edges)
        throw std::runtime_error("Invalid VHLT CUDA fragment scene dimensions");
    batch.edge_ranges.resize(size_t(c.faces) * 2); batch.edges.resize(c.edges);
    read_all(fd, batch.edge_ranges.data(), batch.edge_ranges.size() * sizeof(unsigned));
    read_all(fd, batch.edges.data(), batch.edges.size() * sizeof(batch.edges[0]));
    std::vector<CUdeviceptr> maps(c.faces), grids(c.faces); unsigned expected = 0, maximum = 1;
    for (unsigned f = 0; f < c.faces; ++f) {
        unsigned first = batch.edge_ranges[f * 2], count = batch.edge_ranges[f * 2 + 1];
        if (first != expected || count > c.max_edges || uint64_t(first) + count > c.edges ||
            !vhlt_position_map_views[f]) throw std::runtime_error("Invalid VHLT CUDA fragment face ranges");
        expected += count; maximum = std::max(maximum, count); maps[f] = vhlt_position_map_views[f]; grids[f] = vhlt_position_grid_views[f];
    }
    if (expected != c.edges || maximum != c.max_edges) throw std::runtime_error("Invalid VHLT fragment edge capacity");
    for (const auto &edge : batch.edges) {
        if (edge.smooth > 1 || (edge.smooth && (edge.owner >= c.faces || edge.other >= c.faces)))
            throw std::runtime_error("Invalid VHLT fragment adjacency");
        for (float v : edge.start) if (!std::isfinite(v)) throw std::runtime_error("Invalid VHLT fragment start");
        for (float v : edge.end) if (!std::isfinite(v)) throw std::runtime_error("Invalid VHLT fragment end");
        if (edge.smooth) {
            for (const auto &row : edge.forward) for (float v : row) if (!std::isfinite(v)) throw std::runtime_error("Invalid VHLT fragment forward matrix");
            for (const auto &row : edge.backward) for (float v : row) if (!std::isfinite(v)) throw std::runtime_error("Invalid VHLT fragment backward matrix");
        }
    }
    GpuMemoryStage memory_stage("VHLT fragment scene");
    uint64_t bytes = lm::size_add(lm::size_mul(c.faces, sizeof(LMVhltFragmentFace) + 2 * sizeof(CUdeviceptr) + 2 * sizeof(unsigned)),
                                 lm::size_mul(c.edges, sizeof(LMVhltFragmentEdge)));
    require_gpu_memory(bytes); const auto start = Clock::now(); DeviceBuffer map_pointers, grid_pointers, ranges;
    map_pointers.upload(maps.data(), maps.size() * sizeof(maps[0]), stream, device);
    grid_pointers.upload(grids.data(), grids.size() * sizeof(grids[0]), stream, device);
    ranges.upload(batch.edge_ranges.data(), batch.edge_ranges.size() * sizeof(unsigned), stream, device);
    vhlt_fragment_edges.upload(batch.edges.data(), batch.edges.size() * sizeof(batch.edges[0]), stream, device);
    vhlt_fragment_faces.reserve(size_t(c.faces) * sizeof(LMVhltFragmentFace));
    void *args[] = {&map_pointers.ptr, &grid_pointers.ptr, &ranges.ptr, &c.faces, &vhlt_fragment_faces.ptr};
    cuda_check(lm::gpu_api().cuLaunchKernel(vhlt_fragment_pack_kernel, (c.faces + 63) / 64, 1, 1, 64, 1, 1, 0, stream, args, nullptr));
    cuda_check(lm::gpu_api().cuStreamSynchronize(stream)); vhlt_fragment_config = c;
    GpuReply reply; reply.seconds = std::chrono::duration<double>(Clock::now() - start).count(); write_all(fd, &reply, sizeof reply);
}
void vhlt_compute_fragments(const std::vector<LMVhltFragmentQuery> &queries, bool evaluated,
    std::vector<LMVhltFragmentResult> &results, std::vector<LMVhltFragmentEvaluation> &evaluations) {
#ifdef RB_GPU_TESTS
    if (const char *fault = getenv("RB_TEST_GPU_FAULT"); fault && !strcmp(fault, "fragments"))
        throw std::runtime_error("Injected VHLT CUDA fragment placement failure");
#endif
    unsigned rows = unsigned(queries.size());
    if (!vhlt_fragment_config.faces || !rows || rows > (1u << 26))
        throw std::runtime_error("Invalid VHLT CUDA fragment query batch");
    if (evaluated && (!vhlt_normal_face_count || !vhlt_pvs_config.nodes))
        throw std::runtime_error("VHLT CUDA fragment evaluation scene is incomplete");
#ifdef RB_GPU_TESTS
    if (evaluated) if (const char *fault = getenv("RB_TEST_GPU_FAULT")) {
        if (!strcmp(fault, "normals")) throw std::runtime_error("Injected VHLT CUDA lighting normal failure");
        if (!strcmp(fault, "leaf")) throw std::runtime_error("Injected VHLT CUDA BSP leaf classification failure");
    }
#endif
    results.resize(rows); evaluations.resize(evaluated ? rows : 0);
    for (const auto &query : queries) {
        if (query.face >= vhlt_fragment_config.faces || !std::isfinite(query.s) || !std::isfinite(query.t))
            throw std::runtime_error("Invalid VHLT fragment query face or coordinate");
        for (const auto &row : query.square) for (float v : row) if (!std::isfinite(v)) throw std::runtime_error("Invalid VHLT fragment square");
        for (float v : query.texture_origin) if (!std::isfinite(v)) throw std::runtime_error("Invalid VHLT fragment texture origin");
        for (const auto &row : query.texture_to_world) for (float v : row) if (!std::isfinite(v)) throw std::runtime_error("Invalid VHLT fragment texture basis");
    }
    GpuMemoryStage memory_stage("VHLT fragment placement workspace");
    uint64_t work_bytes = lm::size_add(lm::size_mul(100, sizeof(LMVhltFragmentWork)),
        lm::size_add(lm::size_mul(uint64_t(vhlt_fragment_config.max_edges) * 100, sizeof(LMVhltFragmentPriority)),
                     264ull * 3 * 2 * sizeof(float)));
    size_t available = 0, total = 0; cuda_check(lm::gpu_api().cuMemGetInfo(&available, &total));
    uint64_t per_row = lm::size_add(work_bytes, sizeof(LMVhltFragmentQuery) + sizeof(LMVhltFragmentResult) +
        (evaluated ? sizeof(LMVhltFragmentEvaluation) : 0));
    // WDDM can report zero free memory while another CUDA process is busy.
    // A complete one-query allocation still provides the authoritative result.
    // Give independent queries enough blocks to use the device, while retaining
    // every query's complete native fragment workspace within a VRAM budget.
    unsigned tile = available ? unsigned(std::min<uint64_t>(rows, uint64_t(available) / 4 / per_row)) : 1u;
    if (!tile) throw std::runtime_error("Insufficient CUDA memory for one complete VHLT fragment query");
    require_gpu_memory(lm::size_add(lm::size_mul(tile, per_row), sizeof(unsigned)));
    auto &input = vhlt_fragment_input, &output = vhlt_fragment_output, &errors = vhlt_fragment_errors;
    auto &fragments = vhlt_fragment_work, &priorities = vhlt_fragment_priorities, &scratch = vhlt_fragment_scratch;
    fragments.reserve(size_t(tile) * 100 * sizeof(LMVhltFragmentWork));
    priorities.reserve(size_t(tile) * 100 * vhlt_fragment_config.max_edges * sizeof(LMVhltFragmentPriority));
    scratch.reserve(size_t(tile) * 264 * 3 * 2 * sizeof(float)); output.reserve(size_t(tile) * sizeof(LMVhltFragmentResult));
    if (evaluated) vhlt_fragment_evaluation.reserve(size_t(tile) * sizeof(LMVhltFragmentEvaluation));
    for (unsigned first = 0; first < rows;) {
        unsigned count = std::min(tile, rows - first);
        input.upload(queries.data() + first, size_t(count) * sizeof(queries[0]), stream, device); errors.initialize(4, stream, 0);
        void *args[] = {&vhlt_fragment_faces.ptr, &vhlt_fragment_edges.ptr, &vhlt_fragment_config, &input.ptr, &count,
            &fragments.ptr, &priorities.ptr, &scratch.ptr, &output.ptr, &errors.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(vhlt_fragment_place_kernel, (count + 31) / 32, 1, 1, 32, 1, 1, 0, stream, args, nullptr));
        unsigned error = 0;
        if (evaluated) {
            void *complete[] = {&output.ptr, &count, &vhlt_normal_faces.ptr, &vhlt_normal_edges.ptr,
                &vhlt_pvs_nodes.ptr, &vhlt_pvs_config, &vhlt_fragment_evaluation.ptr, &errors.ptr};
            cuda_check(lm::gpu_api().cuLaunchKernel(vhlt_fragment_evaluate_kernel, (count + 127) / 128,
                1, 1, 128, 1, 1, 0, stream, complete, nullptr));
            errors.stage(4, stream); vhlt_fragment_evaluation.stage(size_t(count) * sizeof(evaluations[0]), stream);
            cuda_check(lm::gpu_api().cuStreamSynchronize(stream)); errors.read(&error, 4);
            vhlt_fragment_evaluation.read(evaluations.data() + first, size_t(count) * sizeof(evaluations[0]));
            for (unsigned row = 0; row < count; ++row) results[first + row] = evaluations[first + row].placement;
        } else errors.download(&error, sizeof error, stream);
        if (error) throw std::runtime_error("VHLT CUDA fragment construction failed (" + std::to_string(error) + ")");
        if (!evaluated) output.download(results.data() + first, size_t(count) * sizeof(results[0]), stream);
        first += count;
    }
    for (const auto &result : results)
        if (result.surface >= vhlt_fragment_config.faces || result.nudged > 1 || result.found > 1 || result.fragments > 100)
            throw std::runtime_error("Invalid VHLT CUDA fragment placement output");
}
void vhlt_fragment_query_session(int fd, const GpuHeader &frame) {
    if (!frame.rows || frame.rows > (1u << 26) || frame.entries) throw std::runtime_error("Invalid VHLT CUDA fragment query frame");
    bool evaluated = frame.magic == vhlt_fragment_evaluation_gpu_magic;
    std::vector<LMVhltFragmentQuery> queries(frame.rows); read_all(fd, queries.data(), queries.size() * sizeof(queries[0]));
    std::vector<LMVhltFragmentResult> results; std::vector<LMVhltFragmentEvaluation> evaluations;
    const auto start = Clock::now(); vhlt_compute_fragments(queries, evaluated, results, evaluations);
    GpuReply reply; reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
    write_all(fd, &reply, sizeof reply);
    if (evaluated) write_all(fd, evaluations.data(), evaluations.size() * sizeof(evaluations[0]));
    else write_all(fd, results.data(), results.size() * sizeof(results[0]));
}
std::vector<LMVhltCacheGeometrySample> vhlt_cache_geometry_session(int fd, const GpuHeader &frame,
    unsigned *texture = nullptr, std::vector<LMVhltCacheLightingJob> *jobs = nullptr) {
    if (!frame.rows || frame.rows > (1u << 26) || !frame.entries || frame.entries > (1u << 26) ||
        !vhlt_normal_face_count || !vhlt_pvs_config.nodes)
        throw std::runtime_error("Invalid VHLT CUDA cache geometry dimensions");
#ifdef RB_GPU_TESTS
    if (const char *fault = getenv("RB_TEST_GPU_FAULT")) {
        if (!strcmp(fault, "normals")) throw std::runtime_error("Injected VHLT CUDA lighting normal failure");
        if (!strcmp(fault, "leaf")) throw std::runtime_error("Injected VHLT CUDA BSP leaf classification failure");
    }
#endif
    unsigned width = 0; read_all(fd, &width, sizeof width);
    if (texture) read_all(fd, texture, sizeof *texture);
    if (jobs) {
        unsigned count = 0; read_all(fd, &count, sizeof count);
        if (!count || count > 4096) throw std::runtime_error("Invalid VHLT cache lighting job count");
        jobs->resize(count); read_all(fd, jobs->data(), jobs->size() * sizeof((*jobs)[0]));
        unsigned expected = 0;
        for (const auto &job : *jobs) {
            if (job.first != expected || !job.count || uint64_t(job.first) + job.count > frame.rows)
                throw std::runtime_error("Invalid VHLT cache lighting job extent");
            expected += job.count;
        }
        if (expected != frame.rows) throw std::runtime_error("Incomplete VHLT cache lighting jobs");
    }
    if (!width || width > frame.entries || frame.entries % width) throw std::runtime_error("Invalid VHLT CUDA cache surface width");
    std::vector<LMVhltFragmentQuery> queries(frame.rows); std::vector<LMVhltCacheCoordinate> coordinates(frame.rows);
    std::vector<LMVhltSurfaceSample> surfaces(size_t(frame.entries));
    auto receive = [&](auto &values) { read_all(fd, values.data(), values.size() * sizeof(values[0])); };
    receive(queries); receive(coordinates); receive(surfaces);
    for (const auto &coordinate : coordinates)
        if (coordinate.nearest[0] < 0 || unsigned(coordinate.nearest[0]) >= width || coordinate.nearest[1] < 0 ||
            unsigned(coordinate.nearest[1]) >= frame.entries / width) throw std::runtime_error("Invalid VHLT CUDA cache nearest surface");
    for (const auto &surface : surfaces) {
        if (surface.surface >= vhlt_normal_face_count || surface.flag > 1) throw std::runtime_error("Invalid VHLT CUDA cache surface");
        for (float value : surface.point) if (!std::isfinite(value)) throw std::runtime_error("Invalid VHLT CUDA cache surface point");
        for (float value : surface.position) if (!std::isfinite(value)) throw std::runtime_error("Invalid VHLT CUDA cache surface position");
    }
    const auto start = Clock::now();
    std::vector<LMVhltFragmentResult> placements; std::vector<LMVhltFragmentEvaluation> unused;
    vhlt_compute_fragments(queries, false, placements, unused);
    GpuMemoryStage memory_stage("VHLT cache geometry completion");
    auto &surface_data = vhlt_aux_input[0], &coordinate_data = vhlt_aux_input[1], &placement_data = vhlt_aux_input[2];
    auto &output = vhlt_aux_output[0], &errors = vhlt_aux_output[2];
    surface_data.upload(surfaces.data(), surfaces.size() * sizeof(surfaces[0]), stream, device);
    coordinate_data.upload(coordinates.data(), coordinates.size() * sizeof(coordinates[0]), stream, device);
    placement_data.upload(placements.data(), placements.size() * sizeof(placements[0]), stream, device);
    std::vector<LMVhltCacheGeometrySample> result(frame.rows); output.reserve(result.size() * sizeof(result[0])); errors.initialize(4, stream, 0);
    unsigned count = frame.rows;
    void *args[] = {&placement_data.ptr, &coordinate_data.ptr, &surface_data.ptr, &width, &count,
        &vhlt_normal_faces.ptr, &vhlt_normal_edges.ptr, &vhlt_pvs_nodes.ptr, &vhlt_pvs_config, &output.ptr, &errors.ptr};
    cuda_check(lm::gpu_api().cuLaunchKernel(vhlt_cache_geometry_kernel, (frame.rows + 127) / 128,
        1, 1, 128, 1, 1, 0, stream, args, nullptr));
    errors.stage(4, stream); output.stage(result.size() * sizeof(result[0]), stream);
    cuda_check(lm::gpu_api().cuStreamSynchronize(stream)); unsigned error = 0; errors.read(&error, 4);
    if (error) throw std::runtime_error("VHLT CUDA cache geometry completion failed");
    output.read(result.data(), result.size() * sizeof(result[0]));
    GpuReply reply; reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
    write_all(fd, &reply, sizeof reply); write_all(fd, result.data(), result.size() * sizeof(result[0]));
    return result;
}

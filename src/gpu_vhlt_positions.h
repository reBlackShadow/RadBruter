// Included inside GPU. Position maps share one checked, resident tracing scene.
void vhlt_position_session(int fd, const GpuHeader &frame) {
#ifdef RB_GPU_TESTS
    if (const char *fault = getenv("RB_TEST_GPU_FAULT"); fault && !strcmp(fault, "positions"))
        throw std::runtime_error("Injected VHLT CUDA position map failure");
#endif
    LMVhltPositionConfig c{}; read_all(fd, &c, sizeof c); const auto &t = c.trace;
    if (!c.nodes || c.nodes > MAX_MAP_NODES || c.nodes != t.nodes ||
        !c.leaves || c.leaves > MAX_MAP_LEAFS || !c.faces || c.faces > MAX_MAP_FACES ||
        c.faces != vhlt_normal_face_count || c.fast > 1 || frame.rows != c.faces || frame.entries != c.nodes ||
        t.opaque_nodes > MAX_MAP_NODES || t.faces > MAX_MAP_FACES || t.models > MAX_MAP_FACES ||
        t.edges > (1u << 24) || t.canvas > (1u << 30) || t.sdhlt || t.studio_models ||
        t.studio_facets || t.studio_planes || t.studio_nodes || t.studio_links)
        throw std::runtime_error("Invalid VHLT CUDA position scene");
    vhlt_position_maps.clear(); vhlt_position_grids.clear();
    vhlt_fragment_config = {};
    vhlt_position_maps.resize(c.faces); vhlt_position_grids.resize(c.faces);
    vhlt_position_map_views.assign(c.faces, 0); vhlt_position_grid_views.assign(c.faces, 0);
    LMNativeShadowScene scene; size_native_shadow(scene, t);
    std::vector<LMTraceNode> nodes(c.nodes); std::vector<int> leaf_contents(c.leaves);
    auto receive = [&](auto &values) { read_all(fd, values.data(), values.size() * sizeof(values[0])); };
    lm_shadow_arrays(scene, receive); receive(nodes); receive(leaf_contents);
    for (const auto &node : nodes) {
        if (!std::isfinite(node.dist)) throw std::runtime_error("Invalid VHLT position BSP distance");
        for (float v : node.normal) if (!std::isfinite(v)) throw std::runtime_error("Invalid VHLT position BSP normal");
        for (int child : node.children)
            if ((child >= 0 && unsigned(child) >= c.nodes) || (child < 0 && uint64_t(-int64_t(child) - 1) >= c.leaves))
                throw std::runtime_error("Invalid VHLT position BSP child");
    }
    for (const auto &node : scene.opaque_nodes)
        if (uint64_t(node.first) + node.count > t.faces) throw std::runtime_error("Invalid VHLT position opaque face range");
    for (const auto &face : scene.faces)
        if (uint64_t(face.first) + face.count > t.edges || (face.alpha &&
            (!face.width || !face.height || uint64_t(face.canvas) + uint64_t(face.width) * face.height > t.canvas)))
            throw std::runtime_error("Invalid VHLT position opaque texture");
    for (const auto &model : scene.models)
        if (model.root < 0 || unsigned(model.root) >= t.opaque_nodes || model.solid > 1)
            throw std::runtime_error("Invalid VHLT position opaque root");
    GpuMemoryStage memory_stage("VHLT position maps"); uint64_t scene_bytes = 0;
    auto add_size = [&](const auto &values) { scene_bytes = lm::size_add(scene_bytes, lm::size_mul(values.size(), sizeof(values[0]))); };
    lm_shadow_arrays(scene, add_size); add_size(nodes); add_size(leaf_contents);
    require_gpu_memory(lm::size_add(scene_bytes, sizeof(LMVhltPositionMap) + 4));
    DeviceBuffer bsp, trace, contents, models, opaque_nodes, faces, edges, canvas, raw, errors, tile_read;
    auto upload = [&](DeviceBuffer &buffer, const auto &values) {
        buffer.upload(values.data(), values.size() * sizeof(values[0]), stream, device);
    };
    upload(bsp, nodes); upload(trace, scene.nodes); upload(contents, leaf_contents); upload(models, scene.models);
    upload(opaque_nodes, scene.opaque_nodes); upload(faces, scene.faces); upload(edges, scene.edges); upload(canvas, scene.canvas);
    LMNativeTransferDeviceScene world{}; world.config.geometry.trace = t; world.config.geometry.leaves = c.leaves;
    world.bsp = reinterpret_cast<const LMTraceNode *>(bsp.ptr); world.nodes = reinterpret_cast<const LMTraceNode *>(trace.ptr);
    world.contents = reinterpret_cast<const int *>(contents.ptr); world.models = reinterpret_cast<const LMNativeOpaqueModel *>(models.ptr);
    world.opaque_nodes = reinterpret_cast<const LMNativeOpaqueNode *>(opaque_nodes.ptr);
    world.faces = reinterpret_cast<const LMNativeOpaqueFace *>(faces.ptr); world.edges = reinterpret_cast<const float *>(edges.ptr);
    world.canvas = reinterpret_cast<const unsigned char *>(canvas.ptr);
    GpuReply ready; write_all(fd, &ready, sizeof ready);
    for (;;) {
        GpuHeader request{}; read_all(fd, &request, sizeof request);
        if (request.magic == vhlt_position_end_gpu_magic) {
            if (request.rows || request.entries) throw std::runtime_error("Invalid VHLT position end frame");
            GpuReply done; write_all(fd, &done, sizeof done); return;
        }
        if (request.magic == vhlt_position_batch_gpu_magic) {
            if (request.rows != c.faces || request.entries > (1u << 24))
                throw std::runtime_error("Invalid VHLT CUDA position batch dimensions");
            std::vector<LMVhltSmoothFace> descriptors(c.faces);
            std::vector<float> vertices(size_t(request.entries) * 3);
            receive(descriptors); receive(vertices); unsigned expected = 0;
            for (const auto &face : descriptors) {
                if (face.first != expected || face.count > 32767 || face.special > 1 ||
                    (face.special ? face.count != 0 : face.count < 3) ||
                    uint64_t(face.first) + face.count > request.entries)
                    throw std::runtime_error("Invalid VHLT CUDA position batch winding");
                expected += face.count;
                for (unsigned axis = 0; axis < 3; ++axis)
                    if (!std::isfinite(face.normal[axis]) || !std::isfinite(face.offset[axis]) || !std::isfinite(face.center[axis]))
                        throw std::runtime_error("Invalid VHLT CUDA position batch face");
                if (!std::isfinite(face.distance)) throw std::runtime_error("Invalid VHLT CUDA position batch plane");
                for (const auto &axis : face.texture) for (float v : axis)
                    if (!std::isfinite(v)) throw std::runtime_error("Invalid VHLT CUDA position batch texture");
            }
            if (expected != request.entries) throw std::runtime_error("Incomplete VHLT CUDA position batch winding");
            for (float v : vertices) if (!std::isfinite(v)) throw std::runtime_error("Invalid VHLT CUDA position batch vertex");
            require_gpu_memory(lm::size_add(scene_bytes, vertices.size() * sizeof(float) +
                uint64_t(c.faces) * (sizeof(LMVhltSmoothFace) + sizeof(LMVhltPositionMap) + sizeof(unsigned)) + 4));
            const auto start = Clock::now(); DeviceBuffer descriptor_data, offset_data;
            upload(descriptor_data, descriptors); upload(raw, vertices); errors.initialize(4, stream, 0);
            vhlt_position_bulk_maps.reserve(size_t(c.faces) * sizeof(LMVhltPositionMap));
            void *prepare[] = {&descriptor_data.ptr, &c.faces, &raw.ptr, &c.fast, &vhlt_position_bulk_maps.ptr, &errors.ptr};
            cuda_check(lm::gpu_api().cuLaunchKernel(vhlt_position_prepare_batch_kernel, (c.faces + 31) / 32,
                1, 1, 32, 1, 1, 0, stream, prepare, nullptr));
            unsigned error = 0; std::vector<LMVhltPositionMap> mappings(c.faces);
            errors.stage(4, stream); vhlt_position_bulk_maps.stage(mappings.size() * sizeof(mappings[0]), stream);
            cuda_check(lm::gpu_api().cuStreamSynchronize(stream));
            errors.read(&error, 4); vhlt_position_bulk_maps.read(mappings.data(), mappings.size() * sizeof(mappings[0]));
            if (error) throw std::runtime_error("VHLT CUDA position batch preparation failed (" + std::to_string(error) + ")");
            std::vector<unsigned> offsets(size_t(c.faces) + 1);
            for (unsigned face = 0; face < c.faces; ++face) {
                const auto &map = mappings[face]; uint64_t points = map.valid ? uint64_t(map.width) * map.height : 0;
                if (map.face_id != face || map.valid > 1 || (map.valid && (!map.width || !map.height || points > 99999999)) ||
                    uint64_t(offsets[face]) + points > (1u << 30))
                    throw std::runtime_error("Invalid VHLT CUDA position batch grid dimensions");
                offsets[face + 1] = offsets[face] + unsigned(points);
            }
            unsigned points = offsets.back(), tile = std::min(65536u, points);
            require_gpu_memory(lm::size_add(scene_bytes, uint64_t(points) * sizeof(LMVhltPosition) +
                uint64_t(tile) * sizeof(LMVhltPosition)));
            vhlt_position_bulk_grids.reserve(size_t(points) * sizeof(LMVhltPosition)); upload(offset_data, offsets);
            tile_read.reserve(size_t(tile) * sizeof(LMVhltPosition));
            for (unsigned face = 0; face < c.faces; ++face) {
                vhlt_position_map_views[face] = vhlt_position_bulk_maps.ptr + size_t(face) * sizeof(LMVhltPositionMap);
                vhlt_position_grid_views[face] = offsets[face + 1] > offsets[face] ?
                    vhlt_position_bulk_grids.ptr + size_t(offsets[face]) * sizeof(LMVhltPosition) : 0;
            }
            GpuReply reply; reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
            write_all(fd, &reply, sizeof reply); write_all(fd, mappings.data(), mappings.size() * sizeof(mappings[0]));
            write_all(fd, offsets.data(), offsets.size() * sizeof(offsets[0]));
            std::vector<LMVhltPosition> positions(tile);
            for (unsigned first = 0; first < points;) {
                const auto tile_start = Clock::now(); unsigned rows = std::min(tile, points - first);
                CUdeviceptr destination = vhlt_position_bulk_grids.ptr + size_t(first) * sizeof(LMVhltPosition);
                void *args[] = {&vhlt_position_bulk_maps.ptr, &offset_data.ptr, &c.faces, &world,
                    &vhlt_normal_faces.ptr, &vhlt_normal_edges.ptr, &first, &rows, &destination, &errors.ptr};
                cuda_check(lm::gpu_api().cuLaunchKernel(vhlt_position_grid_batch_kernel, (rows + 63) / 64,
                    1, 1, 64, 1, 1, 0, stream, args, nullptr));
                errors.stage(4, stream); copy_gpu_buffer(destination, tile_read.staging, size_t(rows) * sizeof(positions[0]), stream);
                cuda_check(lm::gpu_api().cuStreamSynchronize(stream)); errors.read(&error, 4);
                if (error) throw std::runtime_error("VHLT CUDA position batch placement failed (" + std::to_string(error) + ")");
                tile_read.read(positions.data(), size_t(rows) * sizeof(positions[0]));
                GpuReply part; part.reserved = rows; part.seconds = std::chrono::duration<double>(Clock::now() - tile_start).count();
                write_all(fd, &part, sizeof part); write_all(fd, positions.data(), size_t(rows) * sizeof(positions[0])); first += rows;
            }
            continue;
        }
        if (request.magic != vhlt_position_face_gpu_magic || request.rows >= c.faces || request.entries > 32767)
            throw std::runtime_error("Invalid VHLT position face frame");
        LMVhltSmoothFace face{}; read_all(fd, &face, sizeof face);
        unsigned count = unsigned(request.entries), face_id = request.rows;
        if (face.special > 1 || (!face.special && count < 3)) throw std::runtime_error("Invalid VHLT position winding count");
        std::vector<float> vertices(size_t(count) * 3); receive(vertices);
        for (float v : vertices) if (!std::isfinite(v)) throw std::runtime_error("Invalid VHLT position vertex");
        for (float v : face.normal) if (!std::isfinite(v)) throw std::runtime_error("Invalid VHLT position normal");
        for (const auto &axis : face.texture) for (float v : axis)
            if (!std::isfinite(v)) throw std::runtime_error("Invalid VHLT position texture vector");
        require_gpu_memory(lm::size_add(scene_bytes, vertices.size() * sizeof(float) + sizeof(LMVhltPositionMap) + 4));
        const auto start = Clock::now(); upload(raw, vertices); errors.initialize(4, stream, 0);
        vhlt_position_maps[face_id] = std::make_unique<DeviceBuffer>();
        auto &mapping = *vhlt_position_maps[face_id]; mapping.reserve(sizeof(LMVhltPositionMap));
        vhlt_position_map_views[face_id] = mapping.ptr;
        void *prepare[] = {&face, &face_id, &raw.ptr, &count, &c.fast, &mapping.ptr, &errors.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(vhlt_position_prepare_kernel, 1, 1, 1, 1, 1, 1, 0, stream, prepare, nullptr));
        unsigned error = 0; errors.download(&error, sizeof error, stream);
        if (error) throw std::runtime_error("VHLT CUDA position map preparation failed (" + std::to_string(error) + ")");
        LMVhltPositionMap result{}; mapping.download(&result, sizeof result, stream);
        uint64_t points = result.valid ? uint64_t(result.width) * result.height : 0;
        if (result.valid > 1 || (result.valid && (!result.width || !result.height || points > 99999999)))
            throw std::runtime_error("Invalid VHLT CUDA position grid size");
        GpuReply reply; reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
        write_all(fd, &reply, sizeof reply); write_all(fd, &result, sizeof result);
        unsigned tile = unsigned(std::min<uint64_t>(4096, points)); std::vector<LMVhltPosition> positions(tile);
        vhlt_position_grids[face_id] = std::make_unique<DeviceBuffer>(false);
        auto &output = *vhlt_position_grids[face_id];
        if (tile) {
            require_gpu_memory(lm::size_add(scene_bytes, vertices.size() * sizeof(float) + sizeof(LMVhltPositionMap) +
                points * sizeof(LMVhltPosition) + 4));
            output.reserve(size_t(points) * sizeof(LMVhltPosition));
            tile_read.reserve(size_t(tile) * sizeof(LMVhltPosition));
        }
        vhlt_position_grid_views[face_id] = output.ptr;
        for (unsigned first = 0; first < points;) {
            const auto tile_start = Clock::now(); unsigned rows = unsigned(std::min<uint64_t>(tile, points - first));
            CUdeviceptr tile_output = output.ptr + size_t(first) * sizeof(LMVhltPosition);
            void *args[] = {&mapping.ptr, &world, &vhlt_normal_faces.ptr, &vhlt_normal_edges.ptr,
                &first, &rows, &tile_output, &errors.ptr};
            cuda_check(lm::gpu_api().cuLaunchKernel(vhlt_position_grid_kernel, (rows + 63) / 64, 1, 1, 64, 1, 1, 0, stream, args, nullptr));
            errors.download(&error, sizeof error, stream);
            if (error) throw std::runtime_error("VHLT CUDA position grid placement failed (" + std::to_string(error) + ")");
            copy_gpu_buffer(tile_output, tile_read.staging, size_t(rows) * sizeof(positions[0]), stream);
            cuda_check(lm::gpu_api().cuStreamSynchronize(stream));
            tile_read.read(positions.data(), size_t(rows) * sizeof(positions[0]));
            GpuReply part; part.reserved = rows; part.seconds = std::chrono::duration<double>(Clock::now() - tile_start).count();
            write_all(fd, &part, sizeof part); write_all(fd, positions.data(), size_t(rows) * sizeof(positions[0])); first += rows;
        }
    }
}

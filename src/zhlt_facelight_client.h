// Included in compiler.cpp after its transport helpers and native light hooks.
static bool lm_complete_zhlt_facelights(LMNativeDirectBatch &direct, void (*reference)(int)) {
    auto stage_start = Clock::now(); double service_start = stats.gpu_seconds;
    const auto &prepared = lm_native_zhlt_sample_data();
    LMZhltFaceLightingBatch batch;
    lm_native_export_zhlt_face_lighting(batch);
    // Raw ZHLT light is component-wise with a fixed casting/layout regime,
    // style zero only, nonnegative light inputs and no circus replacement.
    // Restrict the fitting certificate to at most one bounce as well.
    bool independent = !batch.config.circus && g_numbounce <= 1;
    for (const auto &light : direct.lights) {
        independent &= light.style == 0;
        for (unsigned c = 0; c < 3; ++c)
            independent &= std::isfinite(light.intensity[c]) && light.intensity[c] >= 0 &&
                std::isfinite(light.diffuse[c]) && light.diffuse[c] >= 0;
    }
    for (const auto &patch : batch.patches) {
        independent &= patch.emitstyle == 0;
        for (float value : patch.baselight) independent &= std::isfinite(value) && value >= 0;
    }
    auto gray = [](const float *value) { return value[0] == value[1] && value[1] == value[2]; };
    bool achromatic = gray(batch.config.ambient) && gray(g_softlight_hack);
    for (const auto &light : direct.lights) achromatic &= light.type == 0;
    for (const auto &face : direct.legacy_faces)
        if (face.transparent) achromatic &= gray(face.transparency);
    stats.native_channel_separable = independent ? LM_NATIVE_SEPARABLE | (achromatic ? LM_NATIVE_ACHROMATIC : 0) : 0;
    auto initial_patches = getenv("LM_AUDIT_NATIVE_DIRECT") ? batch.patches : std::vector<LMZhltFaceLightPatch>{};
    direct.config.face_batch = lm_zhlt_batchable_styles(direct.lights) ? 1 : 2;
    direct.config.pvs_rows = prepared.config.leaves;
    direct.config.cache = !native_cache_dir.empty();
    direct.config.query_cache = direct.config.cache && direct.config.face_batch == 1 ? 2 : 0;
    const bool query_cache = direct.config.query_cache != 0;
    direct.pvs = g_visdatasize ? prepared.pvs : Bytes(size_t(prepared.config.leaves) * direct.config.pvs_stride, 255);
    const bool handoff = !getenv("LM_AUDIT_ZHLT_DIRECT_TRANSPORT");
    uint64_t handoff_token = 0;
    uint32_t contributions = 0;
    NativeDirectState connection;
    connection.fd = lm::connect_stream(getenv("LM_GPU_SOCKET"));
    GpuHeader header; header.magic = handoff ? zhlt_direct_handoff_gpu_magic : native_direct_gpu_magic;
    header.rows = g_numfaces;
    write_value(connection.fd, header); write_value(connection.fd, direct.config);
    lm_direct_arrays(direct, [&](const auto &values) {
        size_t bytes = values.size() * sizeof(values[0]); write_all(connection.fd, values.data(), bytes); stats.gpu_bytes += bytes;
    });
    GpuReply reply; read_all(connection.fd, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("ZHLT CUDA direct setup failed");
    ++stats.gpu_scene_uploads; stats.gpu_seconds += reply.seconds;
    unsigned lights = direct.config.lights;
    direct = {};
    unsigned face_limit = std::min(4096u, unsigned(g_numfaces)), query_limit = native_direct_face_query_limit;
    auto limit = [](const char *name, unsigned maximum) {
        const char *value = getenv(name); if (!value) return maximum;
        char *end = nullptr; auto n = strtoul(value, &end, 10);
        if (!n || n > maximum || !end || *end) throw std::invalid_argument("Invalid private CUDA batch limit");
        return unsigned(n);
    };
    face_limit = std::min(face_limit, limit("LM_NATIVE_BATCH_LIMIT", 4096));
    query_limit = limit("LM_NATIVE_QUERY_LIMIT", native_direct_face_query_limit);
    auto &status = lm::worker_status();
    status.value.total_faces = g_numfaces; status.value.capacity = face_limit;
    if (!handoff) batch.offsets.assign(size_t(batch.config.queries) + 1, 0);
    std::vector<LMNativeDirectQuery> queries;
    std::vector<unsigned> ids, query_faces;
    queries.reserve(query_limit); ids.reserve(query_limit); query_faces.reserve(query_limit);
    unsigned faces_in_batch = 0;
    auto submit = [&] {
        faces_in_batch = 0;
        if (ids.empty()) return;
        GpuHeader frame; frame.magic = native_direct_gpu_magic; frame.rows = unsigned(ids.size());
        write_value(connection.fd, frame);
        bool reused = false;
        if (query_cache) {
            // The existing sampling key covers all geometry, smoothing, PVS
            // and grid inputs. Query indices and owning faces identify this
            // exact frame without rebuilding/hashing its 112-byte records.
            if (prepared.query_key.empty()) throw std::runtime_error("Missing ZHLT sampling key");
            Hash hash; hash.add(prepared.query_key.data(), prepared.query_key.size()); hash.add(uint64_t(ids.size()));
            hash.add(ids.data(), ids.size() * sizeof(ids[0]));
            hash.add(query_faces.data(), query_faces.size() * sizeof(query_faces[0]));
            const auto key = hash.finish(); write_all(connection.fd, key.data(), key.size());
            read_all(connection.fd, &reply, sizeof reply);
            if (reply.status > 1) throw std::runtime_error("Invalid ZHLT query cache response");
            reused = reply.status == 0;
        }
        if (!reused) {
            queries.assign(ids.size(), LMNativeDirectQuery{});
            for (size_t i = 0; i < ids.size(); ++i) {
                auto &query = queries[i]; const auto &input = prepared.queries.at(ids[i]);
                query.face = query_faces[i]; query.pvs_row = input.leaf;
                memcpy(query.position, input.position, sizeof query.position); memcpy(query.normal, input.normal, sizeof query.normal);
                memset(query.styles, 255, sizeof query.styles);
            }
            write_all(connection.fd, queries.data(), queries.size() * sizeof(queries[0]));
            stats.gpu_bytes += queries.size() * sizeof(queries[0]);
        }
        read_all(connection.fd, &reply, sizeof reply);
        if (reply.status) throw std::runtime_error("ZHLT CUDA query evaluation failed");
        if (handoff) {
            uint32_t count = 0; read_all(connection.fd, &count, sizeof count);
            if (count > uint64_t(ids.size()) * 64 || uint64_t(contributions) + count > (1u << 28))
                throw std::runtime_error("Invalid retained ZHLT direct contribution count");
            contributions += count; stats.gpu_bytes += sizeof count;
        } else {
            std::vector<unsigned> counts(ids.size());
            read_all(connection.fd, counts.data(), counts.size() * sizeof(unsigned));
            size_t count = 0;
            for (unsigned i = 0; i < counts.size(); ++i) {
                if (counts[i] > 64) throw std::runtime_error("Invalid ZHLT direct style count");
                batch.offsets[ids[i] + 1] = counts[i]; count += counts[i];
            }
            size_t first = batch.styles.size();
            if (first + count > (1u << 28)) throw std::runtime_error("ZHLT CUDA contributions exceed the transport limit");
            batch.styles.resize(first + count); batch.light.resize((first + count) * 3);
            if (count) {
                read_all(connection.fd, batch.styles.data() + first, count);
                read_all(connection.fd, batch.light.data() + first * 3, count * 3 * sizeof(float));
            }
            stats.gpu_bytes += counts.size() * 4 + count * 13;
        }
        ++stats.gpu_direct_calls; stats.gpu_direct_pairs += uint64_t(frame.rows) * lights;
        if (reply.reserved) {
            ++stats.gpu_direct_cache_hits;
            stats.gpu_direct_cached_pairs += uint64_t(frame.rows) * lights;
        }
        stats.gpu_seconds += reply.seconds;
        status.value.queries += frame.rows; ++status.value.batches; status.publish();
        queries.clear(); ids.clear(); query_faces.clear();
    };
    for (unsigned face = 0; face < batch.faces.size(); ++face) {
        const auto &mapping = batch.faces[face];
        for (unsigned j = 0; j < mapping.queries; ++j) {
            unsigned index = mapping.query_first + j; const auto &input = prepared.queries.at(index);
            if (!input.weight) continue;
            if (ids.size() == query_limit) submit();
            ids.push_back(index); query_faces.push_back(face);
        }
        if (++faces_in_batch >= face_limit) submit();
    }
    submit();
    GpuHeader end; end.magic = native_direct_gpu_magic;
    write_value(connection.fd, end); read_all(connection.fd, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("ZHLT CUDA direct completion failed");
    if (handoff) {
        read_all(connection.fd, &handoff_token, sizeof handoff_token);
        if (!handoff_token) throw std::runtime_error("Missing ZHLT direct handoff token");
        stats.gpu_bytes += sizeof handoff_token;
    }
    lm::close_file(connection.fd); connection.fd = -1;
    for (size_t i = 1; i < batch.offsets.size(); ++i) batch.offsets[i] += batch.offsets[i - 1];
    batch.config.contributions = handoff ? contributions : unsigned(batch.styles.size());
    stats.native_seconds[LM_NATIVE_DIRECT] += std::chrono::duration<double>(Clock::now() - stage_start).count();
    stats.native_gpu_seconds[LM_NATIVE_DIRECT] += stats.gpu_seconds - service_start;
    stage_start = Clock::now();
    connection.fd = lm::connect_stream(getenv("LM_GPU_SOCKET"));
    header.magic = handoff ? zhlt_face_handoff_gpu_magic : zhlt_face_lighting_gpu_magic;
    header.rows = g_numfaces; header.entries = batch.config.points;
    write_value(connection.fd, header); write_value(connection.fd, batch.config);
    if (handoff) { write_value(connection.fd, handoff_token); stats.gpu_bytes += sizeof handoff_token; }
    lm_zhlt_face_lighting_inputs(batch, [&](const auto &values) {
        size_t bytes = values.size() * sizeof(values[0]); write_all(connection.fd, values.data(), bytes); stats.gpu_bytes += bytes;
    }, !handoff);
    read_all(connection.fd, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("ZHLT CUDA face accumulation or patch feedback failed");
    batch.results.resize(batch.config.faces); batch.samples.resize(batch.config.points);
    auto receive = [&](auto &values) {
        size_t bytes = values.size() * sizeof(values[0]); read_all(connection.fd, values.data(), bytes); stats.gpu_bytes += bytes;
    };
    receive(batch.results); receive(batch.samples); receive(batch.patches);
    ++stats.gpu_scene_uploads; stats.gpu_seconds += reply.seconds;
    if (getenv("LM_AUDIT_NATIVE_DIRECT")) {
        lm_native_restore_zhlt_patch_lighting(initial_patches);
        native_direct_reference_active = true;
        struct Restore { ~Restore() { native_direct_reference_active = false; } } restore;
        for (int face = 0; face < g_numfaces; ++face) reference(face);
        lm_native_audit_zhlt_face_lighting(batch);
    }
    lm_native_import_zhlt_face_lighting(batch);
    stats.native_seconds[LM_NATIVE_FACES] += std::chrono::duration<double>(Clock::now() - stage_start).count();
    stats.native_gpu_seconds[LM_NATIVE_FACES] += reply.seconds;
    status.value.faces = g_numfaces; status.publish();
    return true;
}

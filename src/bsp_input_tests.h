// Included after the generated room fixture in main.cpp.
Bytes expand_fixture_lump(Bytes bytes, unsigned index, size_t size) {
    auto header = value_at<dheader_t>(bytes, 0);
    auto &lump = header.lumps[index];
    if (size < size_t(lump.filelen)) throw std::invalid_argument("Fixture lump cannot shrink");
    const int end = lump.fileofs + lump.filelen;
    const int added = lm::checked_cast<int>(size - lump.filelen);
    bytes.insert(bytes.begin() + end, added, 0);
    lump.filelen = lm::checked_cast<int>(size);
    for (unsigned i = 0; i < 15; ++i)
        if (i != index && header.lumps[i].fileofs >= end) header.lumps[i].fileofs += added;
    memcpy(bytes.data(), &header, sizeof header);
    return bytes;
}
void bsp_input_self_test(const fs::path &directory) {
    auto require = [](bool value, const char *message) { if (!value) throw std::runtime_error(message); };
    auto reject = [&](const Bytes &bytes) {
        bool failed = false;
        try { BSP invalid(bytes); } catch (const std::exception &) { failed = true; }
        require(failed, "Malformed BSP input was accepted");
    };
    const std::string entities = "{\n\"classname\" \"worldspawn\"\n}\n"
        "{\n\"classname\" \"light\"\n\"origin\" \"0 0 0\"\n\"_light\" \"60\"\n}\n";
    auto ordinary_bytes = room_fixture(entities);
    auto blue_bytes = ordinary_bytes;
    auto blue_header = value_at<dheader_t>(blue_bytes, 0);
    std::swap(blue_header.lumps[LUMP_ENTITIES], blue_header.lumps[LUMP_PLANES]);
    memcpy(blue_bytes.data(), &blue_header, sizeof blue_header);
    BSP ordinary(ordinary_bytes), blue(blue_bytes);
    require(ordinary.layout == lm::BspLayout::goldsrc && blue.layout == lm::BspLayout::blue_shift,
        "BSP layout detection failed");
    require(blue.bytes == blue_bytes && blue.digest == lm::sha256(blue_bytes.data(), blue_bytes.size()),
        "Blue Shift normalization changed source bytes or source hash");
    require(blue.compiler_bytes() == ordinary_bytes && ordinary.compiler_bytes() == ordinary_bytes,
        "Compiler BSP normalization changed payloads");
    require((blue.target - ordinary.target).cwiseAbs().maxCoeff() == 0 && blue.textures == ordinary.textures,
        "Blue Shift lightmaps or textures changed");
    BSP stripped(blue.without_lights());
    require(stripped.layout == lm::BspLayout::goldsrc && stripped.entities.size() == 1 &&
        stripped.entities.front().at("classname") == "worldspawn", "Entityless Blue Shift probe was not normalized");
    auto malformed = blue_bytes;
    auto h = blue_header; --h.lumps[0].filelen; memcpy(malformed.data(), &h, sizeof h); reject(malformed);
    h = blue_header; h.lumps[1].fileofs = -1; memcpy(malformed.data(), &h, sizeof h); reject(malformed);
    h = blue_header; h.lumps[1].filelen = INT32_MAX; memcpy(malformed.data(), &h, sizeof h); reject(malformed);
    h = blue_header; h.lumps[0].fileofs = 4; memcpy(malformed.data(), &h, sizeof h); reject(malformed);
    malformed = blue_bytes; float nan = NAN;
    memcpy(malformed.data() + blue_header.lumps[0].fileofs, &nan, sizeof nan); reject(malformed);
    malformed.resize(12); reject(malformed);
    malformed = blue_bytes; h = blue_header; h.version = 29;
    memcpy(malformed.data(), &h, sizeof h); reject(malformed);

    // Stock DoD has more than 128 KiB of entity text. Also exercise more than
    // 1,024 entities so the parent and the actual QRAD worker have matching limits.
    std::string large_entities = entities;
    for (unsigned i = 0; i < 1100; ++i)
        large_entities += "{\n\"classname\" \"info_target\"\n\"targetname\" \"dummy" + std::to_string(i) +
            "\"\n\"message\" \"" + std::string(110, 'x') + "\"\n}\n";
    require(large_entities.size() > 128 * 1024 && large_entities.size() < MAX_MAP_ENTSTRING,
        "Large entity fixture does not cross the old bound");
    BSP large(room_fixture(large_entities));
    require(large.entities.size() == 1102, "Large entity data was truncated");
    auto too_large = room_fixture(entities + std::string(MAX_MAP_ENTSTRING, ' '));
    reject(too_large);
    const Emissions lights{{"~panel", {80, 50, 20}}};
    BSP large_lumps(expand_fixture_lump(expand_fixture_lump(ordinary_bytes, LUMP_TEXTURES, 40u << 20),
        LUMP_LIGHTING, 7u << 20));
    BSP many_leaves(room_fixture(entities, false, false, "~panel", -1, false, 9000));
    reject(expand_fixture_lump(ordinary_bytes, LUMP_TEXTURES, size_t(LM_BSP_MAX_TEXTURE_BYTES) + 1));
    reject(expand_fixture_lump(ordinary_bytes, LUMP_LIGHTING, size_t(LM_BSP_MAX_LIGHTING_BYTES) + 1));
    auto truncated_large = large_lumps.bytes; truncated_large.pop_back(); reject(truncated_large);
    for (const auto *family : {"qrad", "zhlt", "vhlt", "sdhlt"}) {
        Options options; options.compiler = family; options.backend = "cpu"; options.workers = 1;
        options.cache = false; options.self_test = true;
        auto bake = [&](BSP &bsp, const char *name) {
            auto work = directory / family / name; fs::create_directories(work);
            Profile profile; Engine engine(bsp, options, profile, work);
            return engine.bake(lights);
        };
        auto normal = bake(ordinary, "normal");
        auto shifted = bake(blue, "blue-shift");
        auto expanded = bake(large, "large-entities");
        auto large_data = bake(large_lumps, "large-lumps");
        auto large_leaf_result = std::string_view(family) == "zhlt" ? normal : bake(many_leaves, "many-leaves");
        for (const auto &result : {shifted, expanded, large_data, large_leaf_result}) {
            require(result->complete && result->raw_payload_hash == normal->raw_payload_hash &&
                result->lighting_payload_hash == normal->lighting_payload_hash &&
                result->patch_feedback_hash == normal->patch_feedback_hash,
                "BSP layout/entity compatibility changed native lighting");
        }
        require(blue.bytes == blue_bytes && ordinary.bytes == ordinary_bytes,
            "BSP compatibility bake modified its source");
        if (std::string_view(family) == "zhlt") {
            bool rejected = false;
            try { bake(many_leaves, "unsupported-leaves"); }
            catch (const std::runtime_error &e) { rejected = std::string(e.what()).find("zhlt supports at most 8192 BSP leaves") != std::string::npos; }
            require(rejected, "ZHLT input exceeded its leaf storage capacity");
        }
        std::cout << family << ": Blue Shift, large entities, 40 MiB textures, 7 MiB lighting and compiler leaf limits passed\n";
    }
    std::cout << "BSP compatibility: layouts, entity limits, worker inputs and malformed files passed\n";
}

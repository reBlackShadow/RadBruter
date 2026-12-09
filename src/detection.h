// BSP-only compiler fingerprints. Included after BSP inside main.cpp's namespace.
// This code deliberately has no Engine, worker, CUDA or lighting-fit dependency.
struct Fingerprint {
    std::vector<std::string> preferred, matches, unsupported, evidence, signatures;
    std::string selected = "qrad", confidence = "unknown", reason = "no_signature";
    bool conflicting = false, fallback = true;
};
const std::vector<std::string> supported_compilers{"qrad", "zhlt", "vhlt", "sdhlt"};

std::vector<std::string> compiler_stamp_families(const std::string &value) {
    auto stamp = lower(value);
    std::vector<std::string> words;
    for (size_t i = 0; i < stamp.size();) {
        if (!std::isalnum(static_cast<unsigned char>(stamp[i]))) {
            ++i;
            continue;
        }
        auto first = i++;
        while (i < stamp.size() && std::isalnum(static_cast<unsigned char>(stamp[i])))
            ++i;
        words.push_back(stamp.substr(first, i - first));
    }
    auto has = [&](const char *word) { return std::find(words.begin(), words.end(), word) != words.end(); };
    bool vl = std::any_of(words.begin(), words.end(), [](const auto &word) {
        return word.size() > 2 && word.starts_with("vl") &&
               std::all_of(word.begin() + 2, word.end(), [](unsigned char c) { return std::isdigit(c); });
    });
    bool earlier_vl = std::any_of(words.begin(), words.end(), [](const auto &word) {
        if (!word.starts_with("vl") || word.size() <= 2) return false;
        unsigned version = 0;
        auto [end, error] = std::from_chars(word.data() + 2, word.data() + word.size(), version);
        return error == std::errc{} && end == word.data() + word.size() && version > 0 && version < 34;
    });
    std::vector<std::string> families;
    if (has("sdhlt") || has("sdhlrad") || has("seedee"))
        families = {"sdhlt"};
    else if (has("vhlt") || has("vluzacn"))
        families = {"vhlt"};
    // SDHLT inherits VL34. Earlier explicit VL release stamps identify VHLT;
    // VL34 itself remains shared unless an SDHLT/VHLT name disambiguates it.
    else if (earlier_vl)
        families = {"vhlt"};
    else if (vl || (has("zhlt") && has("vl")))
        families = {"vhlt", "sdhlt"};
    else if (has("zhlt"))
        families = {"zhlt"};
    else if (has("hlrad"))
        families = {"zhlt", "vhlt", "sdhlt"};
    if (has("qrad") || has("valve"))
        families.push_back("qrad");
    if (has("schlt") || has("schltrad") || has("sven"))
        families.push_back("schlt");
    if (has("p2rad") || has("paranoia") || has("paranoia2"))
        families.push_back("p2rad");
    return families;
}

Fingerprint fingerprint(const BSP &bsp) {
    Fingerprint result;
    // RAD metadata, generated output, RAD settings, toolchain stamps, then layout clues.
    // Repeated copies of a setting do not add votes. Scores are evidence ranks,
    // not measured probabilities of authorship.
    std::map<std::string, std::array<int, 5>> scores;
    struct Hint {
        std::vector<std::string> families;
        int priority;
        bool metadata;
    };
    std::vector<Hint> hints;
    auto hint = [&](const std::string &id, const std::vector<std::string> &families, int priority,
                    const std::string &description) {
        if (std::find(result.signatures.begin(), result.signatures.end(), id) != result.signatures.end())
            return;
        result.signatures.push_back(id);
        result.evidence.push_back(description);
        if (families.empty())
            return;
        // Shared layouts and optional authoring keys are not contradictory proof.
        // Conflicting compiler stamps or generated artifacts remain inconclusive.
        bool metadata = id.starts_with("metadata:");
        if (metadata && families.size() > 1 &&
            std::find(families.begin(), families.end(), "qrad") != families.end())
            result.conflicting = true;
        for (const auto &old : hints)
            if (((priority <= 1 && old.priority <= 1) ||
                 (metadata && old.metadata && priority == old.priority)) &&
                std::none_of(families.begin(), families.end(), [&](const auto &name) {
                    return std::find(old.families.begin(), old.families.end(), name) != old.families.end();
                }))
                result.conflicting = true;
        hints.push_back({families, priority, metadata});
        for (const auto &name : families) {
            if (std::find(supported_compilers.begin(), supported_compilers.end(), name) !=
                supported_compilers.end())
                ++scores[name][priority];
            else if (std::find(result.unsupported.begin(), result.unsupported.end(), name) ==
                     result.unsupported.end())
                result.unsupported.push_back(name);
        }
    };
    auto number = [](const std::string &text) {
        int value = 0;
        auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
        return error == std::errc{} && end == text.data() + text.size() ? value : 0;
    };
    for (const auto &original : bsp.entities) {
        Entity entity;
        for (const auto &[key, value] : original)
            entity[lower(key)] = value;
        auto get = [&](const char *key) -> std::string {
            auto it = entity.find(key);
            return it == entity.end() ? "" : it->second;
        };
        auto classname = lower(get("classname"));
        if (classname == "worldspawn")
            for (const auto &[key, value] : entity) {
                bool rad = key == "radcompiler" || key == "rad_compiler" || key == "_radcompiler" ||
                           key == "_rad_compiler";
                if (rad || key == "compiler" || key == "_compiler" || key == "csgcompiler" ||
                    key == "csg_compiler")
                    hint("metadata:" + key + ":" + lower(value), compiler_stamp_families(value), rad ? 0 : 3,
                         std::string(rad ? "RAD metadata" : "Toolchain metadata (RAD may differ)") + ": " +
                             value);
            }
        const auto model = get("model");
        if (model.size() > 1 && model[0] == '*' &&
            std::all_of(model.begin() + 1, model.end(), [](unsigned char c) { return std::isdigit(c); }) &&
            number(get("zhlt_lightflags")) > 0)
            hint("zhlt_brush_flags", {"zhlt", "vhlt", "sdhlt"}, 2, "ZHLT-family brush lighting flags");
        if ((classname == "info_texlights" || classname == "info_compile_parameters") && entity.size() > 1)
            hint("zhlt_rad_entities", {"zhlt", "vhlt", "sdhlt"}, 2, "ZHLT-family RAD configuration entity");
        if (classname == "info_minlights" && entity.size() > 1)
            hint("sdhlt_minlights", {"sdhlt"}, 2, "SDHLT per-texture minimum-light entity");
        if (lower(model).ends_with(".mdl") && number(get("zhlt_studioshadow")) != 0)
            hint("sdhlt_model_shadows", {"sdhlt"}, 2, "Studio-model shadow setting supported by SDHLT");
        if ((classname == "light_surface" && !get("_tex").empty()) ||
            ((classname == "info_smoothvalue" || classname == "info_chopscale" ||
              classname == "info_translucent" || classname == "info_angularfade") &&
             entity.size() > 1))
            hint("vl_rad_entities", {"vhlt", "sdhlt"}, 2, "VHLT-family extended RAD entity");
        if ((classname.starts_with("light") &&
             (!get("_diffuse_light2").empty() || !get("_spread").empty())) ||
            !get("zhlt_copylight").empty())
            hint("vl_light_settings", {"vhlt", "sdhlt"}, 2, "VHLT-family extended light settings");
    }

    const auto &lighting = bsp.header.lumps[LUMP_LIGHTING];
    uint64_t used_end = 0, extended_end = 0;
    size_t empty_faces = 0, removed_base_styles = 0, retained_black_styles = 0, lit_faces = 0;
    std::map<std::pair<int, size_t>, bool> checked_blocks;
    for (const auto &face : bsp.faces) {
        if (face.disk.lightofs < 0)
            continue;
        unsigned styles = 0;
        while (styles < 4 && face.disk.styles[styles] != 255)
            ++styles;
        if (!styles) {
            ++empty_faces;
            continue;
        }
        ++lit_faces;
        removed_base_styles += face.disk.styles[0] != 0;
        const uint64_t bytes = uint64_t(face.width) * face.height * 3;
        used_end = std::max(used_end, uint64_t(face.disk.lightofs) + bytes * styles);
        extended_end = std::max(extended_end, uint64_t(face.disk.lightofs) + 17 * 17 * styles * 3);
        for (unsigned style = 0; style < styles; ++style) {
            uint64_t offset = uint64_t(face.disk.lightofs) + bytes * style;
            if (offset + bytes > uint64_t(lighting.filelen))
                continue;
            auto [entry, inserted] = checked_blocks.try_emplace({int(offset), size_t(bytes)}, false);
            if (inserted) {
                const auto begin = bsp.bytes.begin() + lighting.fileofs + offset;
                entry->second = std::all_of(begin, begin + bytes, [](auto value) { return value == 0; });
                retained_black_styles += entry->second;
            }
        }
    }
    bool padded = extended_end == uint64_t(lighting.filelen) && extended_end > used_end &&
                  std::all_of(bsp.bytes.begin() + lighting.fileofs + used_end,
                              bsp.bytes.begin() + lighting.fileofs + lighting.filelen,
                              [](auto value) { return value == 0; });
    if (padded)
        hint("vl_lightmap_guard", {"vhlt", "sdhlt"}, 1,
             "Exact VHLT-family 17x17 zero-filled lightmap safety buffer");
    if (empty_faces || removed_base_styles)
        hint("vl_reduced_styles", {"vhlt", "sdhlt"}, 1,
             "Removed black light styles / allocated faces without light styles");
    if (retained_black_styles)
        hint("legacy_black_styles", {"qrad", "zhlt"}, 4,
             "Retained entirely black light styles (legacy layout)");
    if (lit_faces && used_end == uint64_t(lighting.filelen) && extended_end > used_end)
        hint("legacy_lightmap_tail", {"qrad", "zhlt"}, 4,
             "Packed lightmap tail without the VHLT-family guard (may be repacked)");
    for (const auto &name : bsp.textures)
        if (name.size() == 15 && (name[0] == '_' || name[0] == '{') && name.substr(1, 4) == "_rad" &&
            std::all_of(name.begin() + 5, name.begin() + 10,
                        [](unsigned char c) { return std::isdigit(c); }) &&
            std::isalpha(static_cast<unsigned char>(name[10])) &&
            std::all_of(name.begin() + 11, name.end(), [](unsigned char c) { return std::isalnum(c); }))
            hint("vl_embedded_texture", {"vhlt", "sdhlt"}, 1,
                 "VHLT-family generated embedded-lightmap texture: " + name);

    for (const auto &name : supported_compilers)
        if (scores.contains(name))
            result.preferred.push_back(name);
    std::stable_sort(result.preferred.begin(), result.preferred.end(),
                     [&](const auto &a, const auto &b) { return scores.at(a) > scores.at(b); });
    if (!result.preferred.empty())
        for (const auto &name : result.preferred)
            if (scores.at(name) == scores.at(result.preferred.front()))
                result.matches.push_back(name);
    if (result.conflicting)
        result.reason = "conflicting_signatures";
    else if (!result.unsupported.empty())
        result.reason = "unsupported_signature";
    else if (result.matches.size() > 1)
        result.reason = "ambiguous_signatures";
    else if (result.matches.size() == 1) {
        result.selected = result.matches.front();
        result.fallback = false;
        result.reason = "bsp_fingerprint";
        const auto &rank = scores.at(result.selected);
        result.confidence = rank[0]                                        ? "high"
                            : rank[1] || (rank[2] && (rank[3] || rank[4])) ? "medium"
                                                                           : "low";
    }
    // Unknown or conflicting files, including indistinguishable sibling compilers,
    // use the user's requested QRAD fallback. No trial bake is ever performed.
    if (result.fallback)
        result.evidence.push_back("No unique supported compiler fingerprint; using QRAD fallback");
    return result;
}

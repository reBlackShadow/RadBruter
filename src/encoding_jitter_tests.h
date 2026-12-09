// Golden draws from unmodified glibc-2.42 stdlib/random_r.c, compiled separately.
// Source SHA256: cb8f6534c258464a7eea578e13bed086b60447f8467d563ce05133e5c9ca85c4.
// This reference contains no reimplementation of the production RNG.
template<class Gpu> void check_glibc_encoding_jitter(Gpu &gpu) {
    struct Golden { unsigned row, draws[4]; };
    constexpr Golden golden[]{
        {0, {1804289383, 846930886, 1681692777, 1714636915}},
        {1, {1957747793, 424238335, 719885386, 1649760492}},
        {2, {596516649, 1189641421, 1025202362, 1350490027}},
        {7, {2145174067, 468703135, 1101513929, 1801979802}},
        {8, {1315634022, 635723058, 1369133069, 1125898167}},
        {15, {511702305, 2084420925, 1937477084, 1827336327}},
        {31, {2114738097, 2007905771, 1469834481, 822890675}},
        {77, {1856669179, 1057418418, 995706887, 1823089412}},
        {78, {1065103348, 625032172, 387451659, 1469262009}},
        {255, {1887665154, 2118801173, 1119399015, 610486506}},
        {256, {386839851, 771476364, 942724790, 1833488263}},
        {4095, {696458320, 1906669942, 1495560961, 1260559764}},
        {4096, {190397991, 1546136024, 764308144, 576245486}},
        {16383, {986609881, 1269606698, 940393268, 1999503533}},
        {16384, {1665633305, 1090449436, 1514782125, 848675542}}
    };
    LMEncodeConfig config{}; config.additive_styles = 1; config.jitter_mode = 2;
    config.preclip = config.postclip = -1;
    for (unsigned c = 0; c < 3; ++c) config.scale[c] = config.gamma[c] = 1;
    const float colour[]{73, 147, 221}, mono[]{91, 17, 133};
    auto expected = [&](const unsigned *draws, unsigned channel, bool coloured, bool monochrome) {
        int value = 128;
        if (coloured) {
            volatile float ratio = float(draws[channel]) / 0x1p31f;
            volatile double noise = double(colour[channel]) * (double(ratio) - .5);
            value = int(double(value) + noise);
        }
        if (monochrome) {
            volatile float ratio = float(draws[3]) / 0x1p31f;
            float noise = float(double(ratio) - .5);
            volatile float product = mono[channel] * noise;
            value = int(float(value) + product);
        }
        return std::clamp(value, 0, 255);
    };
    auto input = [](unsigned count) {
        std::vector<LMEncodeSample> samples(count);
        for (auto &sample : samples) {
            sample.styles = 2;
            for (unsigned c = 0; c < 3; ++c) { sample.light[0][c] = 128; sample.light[1][c] = 64; }
        }
        return samples;
    };
    auto check = [&](const LMEncodeResult &actual, unsigned row, const unsigned *draws, bool coloured, bool monochrome) {
        for (unsigned c = 0; c < 3; ++c)
            if (actual.bytes[0][c] != expected(draws, c, coloured, monochrome) || actual.bytes[1][c] != 64)
                throw std::runtime_error("VHLT glibc CUDA jitter differs from native golden encoding at row " + std::to_string(row));
    };
    auto samples = input(16385); std::vector<LMEncodeResult> result;
    const std::vector<LMEncodeJitterGroup> groups{{0,77}, {77,4020}, {4097,12288}}; config.jitter_groups = unsigned(groups.size());
    memcpy(config.colour_jitter, colour, sizeof colour); memcpy(config.mono_jitter, mono, sizeof mono);
    for (unsigned seed : {0u, 1u}) {
        config.jitter_seed = seed; gpu.encode(samples, config, result, groups);
        for (const auto &value : golden) check(result[value.row], value.row, value.draws, true, true);
    }
    for (bool coloured : {false, true}) {
        memset(config.colour_jitter, 0, sizeof config.colour_jitter); memset(config.mono_jitter, 0, sizeof config.mono_jitter);
        if (coloured) memcpy(config.colour_jitter, colour, sizeof colour); else memcpy(config.mono_jitter, mono, sizeof mono);
        samples = input(coloured ? 4 : 12); config.jitter_groups = 1; config.jitter_seed = 1;
        gpu.encode(samples, config, result, {{0, unsigned(samples.size())}});
        for (unsigned row = 0; row < samples.size(); ++row) {
            unsigned draws[4]{};
            for (unsigned c = 0; c < (coloured ? 3u : 1u); ++c) {
                unsigned ordinal = row * (coloured ? 3u : 1u) + c;
                draws[coloured ? c : 3] = golden[ordinal / 4].draws[ordinal % 4];
            }
            check(result[row], row, draws, coloured, !coloured);
        }
    }
    std::cout << "VHLT glibc CUDA jitter: native golden draws, face boundaries, color/mono/combined noise and unjittered additive styles passed\n";
}

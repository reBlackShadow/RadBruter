// Replay the original fgets chunks, definition order and duplicate diagnostics.
class QradTexlightReader {
    std::vector<std::string> lines;
    std::vector<LMZhltTexlightInput> input;
    std::vector<float> output;
    size_t line = 0, value = 0;
  public:
    explicit QradTexlightReader(FILE *file) {
        char scan[128];
        while (fgets(scan, sizeof scan, file)) {
            lines.emplace_back(scan);
            char name[256]; LMZhltTexlightInput record{};
            int arguments = sscanf(scan, "%s %f %f %f %f", name, &record.value[0], &record.value[1],
                                   &record.value[2], &record.value[3]);
            if (arguments == 2 || arguments == 4 || arguments == 5) {
                record.arguments = unsigned(arguments - 1); input.push_back(record);
            }
        }
        if (ferror(file)) throw std::runtime_error("Cannot read QRAD texlight file");
        if (input.empty()) return;
        if (input.size() > (1u << 24)) throw std::runtime_error("Too many QRAD texlight recipes");
        output.resize(input.size() * 3);
        FD connection{lm::connect_stream(getenv("LM_GPU_SOCKET"))};
        GpuHeader header; header.magic = qrad_texlights_gpu_magic; header.rows = unsigned(input.size());
        write_all(connection.value, &header, sizeof header);
        write_all(connection.value, input.data(), input.size() * sizeof(input[0]));
        GpuReply reply; read_all(connection.value, &reply, sizeof reply);
        if (reply.status) throw std::runtime_error("QRAD CUDA texlight conversion failed");
        read_all(connection.value, output.data(), output.size() * sizeof(float));
        // Recipe conversion does not upload or replace a resident BSP scene.
        stats.gpu_seconds += reply.seconds;
        stats.gpu_bytes += sizeof header + input.size() * sizeof(input[0]) + output.size() * sizeof(float);
    }
    int read(char *scan, unsigned size) {
        if (line == lines.size()) return 0;
        const auto &text = lines[line++];
        if (text.size() >= size) throw std::runtime_error("QRAD texlight line buffer changed");
        memcpy(scan, text.c_str(), text.size() + 1); return 1;
    }
    int next(unsigned arguments, float *r, float *g, float *b, float brightness) {
        if (arguments != 1 && arguments != 3 && arguments != 4) return 0;
        if (value == input.size()) throw std::runtime_error("Unexpected QRAD texlight recipe");
        const auto &record = input[value];
        if (arguments != record.arguments || memcmp(r, record.value, sizeof(float)) ||
            (arguments >= 3 && (memcmp(g, record.value + 1, sizeof(float)) || memcmp(b, record.value + 2, sizeof(float)))) ||
            (arguments == 4 && memcmp(&brightness, record.value + 3, sizeof(float))))
            throw std::runtime_error("QRAD texlight recipe order changed");
        if (getenv("LM_AUDIT_QRAD_LIGHTS")) {
            float expected[3]{*r, arguments == 1 ? *r : *g, arguments == 1 ? *r : *b};
            if (arguments == 4) for (auto &channel : expected) channel *= brightness / 255.0;
            if (memcmp(expected, output.data() + value * 3, sizeof expected))
                throw std::runtime_error("QRAD CUDA texlight arithmetic differs from CPU");
        }
        *r = output[value * 3]; *g = output[value * 3 + 1]; *b = output[value * 3 + 2];
        ++value; return 1;
    }
    void finish() const {
        if (value != input.size()) throw std::runtime_error("Unconsumed QRAD texlight recipes");
    }
};
std::unique_ptr<QradTexlightReader> qrad_texlight_reader;

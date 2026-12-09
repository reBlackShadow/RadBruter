// Included in the pinned ZHLT reader. Parsing, definition order and diagnostics
// stay in the original reader; all accepted numeric recipes are converted in
// one CUDA submission before that reader consumes them.
#include "gpu_types.h"
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

class LMZhltTexlightConversions {
    bool cuda_ = lm_native_cuda_active();
    std::unique_ptr<FILE, int (*)(FILE *)> file_{nullptr, fclose};
    std::vector<std::string> lines_;
    std::vector<LMZhltTexlightInput> input_;
    std::vector<float> output_;
    size_t line_ = 0, value_ = 0;

    void append(const LMZhltTexlightInput &input) {
        if (input.arguments == 1 || input.arguments == 3 || input.arguments == 4)
            input_.push_back(input);
    }
    void convert() {
        if (input_.empty()) return;
        if (input_.size() > (1u << 24)) throw std::runtime_error("Too many ZHLT texlight recipes");
        output_.resize(input_.size() * 3);
        lm_native_convert_zhlt_texlights(input_.data(), unsigned(input_.size()), output_.data());
    }

public:
    explicit LMZhltTexlightConversions(FILE *file) : file_(file, fclose) {
        if (!cuda_) return;
        char scan[MAXTOKEN];
        while (fgets(scan, sizeof scan, file_.get())) {
            // Replay the same fgets chunks, including malformed lines and
            // comments, so the original reader retains its warning order.
            lines_.emplace_back(scan);
            if (char *comment = strstr(scan, "//")) { comment[0] = '\n'; comment[1] = 0; }
            char name[MAXTOKEN]; LMZhltTexlightInput input{};
            int arguments = sscanf(scan, "%s %f %f %f %f", name, &input.value[0],
                &input.value[1], &input.value[2], &input.value[3]);
            if (arguments > 0) { input.arguments = unsigned(arguments - 1); append(input); }
        }
        if (ferror(file_.get())) throw std::runtime_error("Cannot read ZHLT texlight file");
        convert();
    }
    LMZhltTexlightConversions() {
        if (!cuda_) return;
        for (int k = 0; k < g_numentities; ++k) {
            auto *entity = &g_entities[k];
            if (strcmp(ValueForKey(entity, "classname"), "info_texlights")) continue;
            for (auto *ep = entity->epairs; ep; ep = ep->next) {
                if (!strcmp(ep->key, "classname") || !strcmp(ep->key, "origin")) continue;
                LMZhltTexlightInput input{};
                int arguments = sscanf(ep->value, "%f %f %f %f", &input.value[0],
                    &input.value[1], &input.value[2], &input.value[3]);
                if (arguments > 0) { input.arguments = unsigned(arguments); append(input); }
            }
        }
        convert();
    }
    bool read(char *scan, unsigned size) {
        if (!cuda_) return fgets(scan, int(size), file_.get()) != nullptr;
        if (line_ == lines_.size()) return false;
        const auto &text = lines_[line_++];
        if (text.size() >= size) throw std::runtime_error("ZHLT texlight line buffer changed");
        memcpy(scan, text.c_str(), text.size() + 1);
        return true;
    }
    bool next(int arguments, float &r, float &g, float &b, float &brightness) {
        if (!cuda_ || (arguments != 1 && arguments != 3 && arguments != 4)) return false;
        if (value_ >= input_.size()) throw std::runtime_error("Unexpected ZHLT texlight recipe");
        const auto &input = input_[value_];
        if (input.arguments != unsigned(arguments) || memcmp(&r, &input.value[0], sizeof r) ||
            (arguments >= 3 && (memcmp(&g, &input.value[1], sizeof g) || memcmp(&b, &input.value[2], sizeof b))) ||
            (arguments == 4 && memcmp(&brightness, &input.value[3], sizeof brightness)))
            throw std::runtime_error("ZHLT texlight recipe order changed");
        r = output_[value_ * 3]; g = output_[value_ * 3 + 1]; b = output_[value_ * 3 + 2];
        ++value_;
        return true;
    }
    void finish() const {
        if (cuda_ && value_ != input_.size()) throw std::runtime_error("Unconsumed ZHLT texlight recipes");
    }
};

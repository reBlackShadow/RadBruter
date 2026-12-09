// Native material-definition routing is preserved. CUDA converts each accepted
// numerical definition before the original reader stores it.
#include "gpu_scene.h"
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
class LMVhltMaterialConversions {
    unsigned operation_;
    bool cuda_ = lm_native_cuda_active();
    std::vector<LMVhltParameter> input_;
    std::vector<std::array<float,3>> output_;
    size_t cursor_ = 0;
public:
    explicit LMVhltMaterialConversions(unsigned operation) : operation_(operation) {
        if (!cuda_) return;
        const char *kind = operation ? "info_angularfade" : "info_smoothvalue";
        int textures = reinterpret_cast<dmiptexlump_t *>(g_dtexdata)->nummiptex;
        for (int k = 0; k < g_numentities; ++k) {
            auto *entity = &g_entities[k]; if (strcmp(ValueForKey(entity, "classname"), kind)) continue;
            for (int t = 0; t < textures; ++t) {
                auto *header = reinterpret_cast<dmiptexlump_t *>(g_dtexdata);
                const char *name = reinterpret_cast<miptex_t *>(g_dtexdata + header->dataofs[t])->name;
                for (auto *ep = entity->epairs; ep; ep = ep->next) {
                    if (strcasecmp(ep->key, name) || !strcasecmp(ep->key, "origin")) continue;
                    LMVhltParameter value{}; value.operation = operation;
                    if (!operation) value.first = atof(ep->value);
                    else {
                        int count = sscanf(ep->value, "%lf %lf", &value.first, &value.second);
                        if (count == 1) value.second = 1;
                        else if (count != 2) continue;
                        if (value.first < 0 || value.second < 0) continue;
                    }
                    input_.push_back(value);
                }
            }
        }
        lm_native_vhlt_parameters(input_, output_);
    }
    bool smooth(double angle, float &result) {
        if (!cuda_) return false;
        if (operation_ || cursor_ >= input_.size() || input_[cursor_].first != angle)
            throw std::runtime_error("VHLT smoothing definition order changed");
        result = output_[cursor_][0];
        if (getenv("LM_AUDIT_NATIVE_LIGHTS")) {
            float expected = cos(angle * (Q_PI / 180.0));
            if (memcmp(&expected, &result, sizeof result)) throw std::runtime_error("VHLT CUDA smoothing conversion differs from CPU");
        }
        ++cursor_; return true;
    }
    bool cone(double &power, double &scale) {
        if (!cuda_) return false;
        if (operation_ != 1 || cursor_ >= input_.size() || input_[cursor_].first != power || input_[cursor_].second != scale)
            throw std::runtime_error("VHLT angular-fade definition order changed");
        float p = output_[cursor_][0], s = output_[cursor_][1];
        if (getenv("LM_AUDIT_NATIVE_LIGHTS")) {
            float expected_power = float(power);
            float normalization = (1 + expected_power) / 2.0;
            float expected_scale = float(scale * normalization);
            if (memcmp(&p, &expected_power, sizeof p) || memcmp(&s, &expected_scale, sizeof s))
                throw std::runtime_error("VHLT CUDA angular-fade conversion differs from CPU");
        }
        power = p; scale = s; ++cursor_; return true;
    }
    void finish() const { if (cuda_ && cursor_ != input_.size()) throw std::runtime_error("Unconsumed VHLT material definitions"); }
};

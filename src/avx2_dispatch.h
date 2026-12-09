#pragma once
#include "cpu.h"
#include "platform.h"
#include <optional>

// Keep the executable and platform library at the baseline x64 ISA. The complete
// numerical engine is compiled separately for AVX2 and loaded only after the
// CPU/OS capability guard. Executable-relative paths and worker arguments retain
// their normal meaning because the engine runs inside the original process.
#ifdef RB_AVX2_CORE
#ifndef __AVX2__
#error The AVX2 engine must be compiled with AVX2 enabled
#endif
#ifdef _WIN32
#define RB_APPLICATION_MAIN extern "C" __declspec(dllexport) int rb_avx2_main
#else
#define RB_APPLICATION_MAIN extern "C" __attribute__((visibility("default"))) int rb_avx2_main
#endif
#else
#define RB_APPLICATION_MAIN int main
#endif

namespace lm {
inline std::optional<int> dispatch_avx2(const char *engine, int argc, char **argv) {
#ifndef RB_AVX2_CORE
    if (!cpu_avx2_enabled()) return {};
    auto directory = executable_path().parent_path();
    if (std::string(engine) == "radbruter") directory /= "bin";
#ifdef _WIN32
    const char *suffix = ".dll";
#else
    const char *suffix = ".so";
#endif
    SharedLibrary library(directory / (std::string(engine) + "-avx2" + suffix));
    auto entry = reinterpret_cast<int (*)(int, char **)>(library.symbol("rb_avx2_main"));
    return entry(argc, argv);
#else
    return {};
#endif
}
inline constexpr const char *cpu_engine_isa() {
#ifdef RB_AVX2_CORE
    return "avx2";
#else
    return "scalar";
#endif
}
} // namespace lm

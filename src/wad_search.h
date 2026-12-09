#pragma once
#include <algorithm>
#include <cctype>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace lm {
namespace wad_search {
namespace fs = std::filesystem;
inline std::string lower(std::string value) {
    for (auto &c : value) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return value;
}
inline bool directory(const fs::path &path) {
    std::error_code error;
    return fs::is_directory(path, error);
}
inline bool contains_wad(const fs::path &path) {
    std::error_code error;
    fs::directory_iterator it(path, fs::directory_options::skip_permission_denied, error), end;
    for (; !error && it != end; it.increment(error)) {
        std::error_code entry_error;
        if (lower(it->path().extension().string()) == ".wad" && it->is_regular_file(entry_error))
            return true;
    }
    return false;
}
// The shell has already removed quotes. Rejoin split words up to the longest
// existing directory, stopping at an option; leave a following map argument alone.
inline fs::path argument(int argc, char *const *argv, int &index) {
    const int first = index + 1;
    if (first >= argc || !argv[first][0] || argv[first][0] == '-')
        throw std::runtime_error("Missing value after --waddir");
    std::string joined;
    fs::path found;
    int last = index;
    for (int next = first; next < argc && argv[next][0] != '-'; ++next) {
        if (next != first) joined += ' ';
        joined += argv[next];
        if (directory(joined)) {
            found = fs::weakly_canonical(fs::absolute(joined));
            last = next;
        }
    }
    if (found.empty())
        throw std::runtime_error("WAD search directory does not exist: \"" + joined + "\"");
    index = last;
    return found;
}
inline std::vector<fs::path> directories(const std::vector<fs::path> &requested,
                                        const fs::path &map, const fs::path &executable,
                                        const fs::path &working_directory) {
    std::vector<fs::path> result;
    auto add = [&](const fs::path &path) {
        if (path.empty() || !directory(path)) return;
        auto normalized = fs::weakly_canonical(fs::absolute(path));
        for (const auto &existing : result) {
            std::error_code error;
            if (fs::equivalent(existing, normalized, error)) return;
        }
        result.push_back(std::move(normalized));
    };
    // All explicit directories win over discovered copies, in command-line order.
    for (const auto &path : requested) add(path);
    const std::vector<fs::path> local{
        map.empty() ? fs::path{} : fs::absolute(map).parent_path(),
        executable.empty() ? fs::path{} : fs::absolute(executable).parent_path(), working_directory};
    for (const auto &path : local) add(path);
    auto expand = [&](fs::path path, bool explicit_path) {
        if (path.empty() || !directory(path)) return;
        path = fs::weakly_canonical(fs::absolute(path));
        // A BSP in <mod>/maps can use that mod's WADs and the base game's WADs.
        if (lower(path.filename().string()) == "maps") {
            path = path.parent_path();
            add(path);
        }
        add(path / "valve");
        add(path.parent_path() / "valve");
        // A supplied game root may contain any mod name. Search one level only:
        // no drive-wide recursive scan, and no duplicate work per lighting bake.
        if (!explicit_path && !directory(path / "valve")) return;
        std::vector<fs::path> children;
        std::error_code error;
        fs::directory_iterator it(path, fs::directory_options::skip_permission_denied, error), end;
        for (; !error && it != end; it.increment(error)) {
            std::error_code entry_error;
            if (it->is_directory(entry_error) && contains_wad(it->path())) children.push_back(it->path());
        }
        std::sort(children.begin(), children.end());
        for (const auto &child : children) add(child);
    };
    for (const auto &path : requested) expand(path, true);
    for (const auto &path : local) expand(path, false);
    return result;
}
} // namespace wad_search
} // namespace lm

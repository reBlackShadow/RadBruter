// Included after the command-line parser so these checks use the real parser.
void wad_search_self_test() {
    TempDir work;
    auto require = [](bool value, const char *message) {
        if (!value) throw std::runtime_error(message);
    };
    const auto game = work.path / "Half-Life Vanilla";
    const auto mod = game / "cstrike", base = game / "valve";
    const auto map_dir = work.path / "maps", exe_dir = work.path / "compiler";
    const auto cwd = work.path / "working", override_dir = work.path / "override";
    for (const auto &path : {game, mod, base, map_dir, exe_dir, cwd, override_dir,
                            work.path / "Half-Life", game / "another_mod",
                            game / "nested" / "deep", mod / "maps"})
        fs::create_directories(path);
    for (const auto &path : {mod / "cs_cbble.wad", base / "halflife.wad",
                            base / "shared.wad", mod / "shared.wad",
                            override_dir / "shared.wad", map_dir / "local.wad",
                            exe_dir / "executable.wad", cwd / "working.wad",
                            game / "another_mod" / "custom.WAD",
                            game / "nested" / "deep" / "hidden.wad"})
        atomic_write(path, "fixture");
    const auto map = map_dir / "test.bsp";
    atomic_write(map, "fixture");
    auto parse_args = [&](std::vector<std::string> args) {
        args.insert(args.begin(), "radbruter");
        std::vector<char *> pointers;
        for (auto &arg : args) pointers.push_back(arg.data());
        return parse(static_cast<int>(pointers.size()), pointers.data());
    };
    auto split = [](const std::string &text) {
        std::istringstream stream(text);
        std::vector<std::string> result;
        for (std::string word; stream >> word;) result.push_back(word);
        return result;
    };
    for (const auto &path : {game, mod}) for (bool unquoted : {false, true}) {
        std::vector<std::string> args{map.string(), "--waddir"};
        auto words = unquoted ? split(path.string()) : std::vector<std::string>{path.string()};
        args.insert(args.end(), words.begin(), words.end());
        args.insert(args.end(), {"--threads", "3", "-v", "--waddir", override_dir.string()});
        auto options = parse_args(args);
        require(options.wad_dirs.size() == 2 && fs::equivalent(options.wad_dirs[0], path) &&
                fs::equivalent(options.wad_dirs[1], override_dir) && options.workers == 3 && options.verbose,
                "WAD path parsing lost spaces, flags or repeated directories");
    }
    auto before_map = parse_args({"--waddir", game.string(), map.string()});
    require(fs::equivalent(before_map.bsp, map) && before_map.wad_dirs.size() == 1,
            "WAD path consumed the following map argument");
    auto trailing = parse_args({map.string(), "--waddir", mod.string() + static_cast<char>(fs::path::preferred_separator)});
    require(fs::equivalent(trailing.wad_dirs[0], mod), "WAD trailing separator rejected");
    for (const auto &args : {std::vector<std::string>{map.string(), "--waddir"},
                            std::vector<std::string>{map.string(), "--waddir", "--threads", "3"},
                            std::vector<std::string>{map.string(), "--waddir", (game / "missing").string()}}) {
        bool rejected = false;
        try { parse_args(args); } catch (const std::runtime_error &e) {
            rejected = std::string(e.what()).find("WAD search directory does not exist:") == 0 ||
                       std::string(e.what()) == "Missing value after --waddir";
        }
        require(rejected, "Invalid WAD directory accepted or hid the offending path");
    }
    auto resolve = [&](const std::vector<fs::path> &requested, const fs::path &map_path = {}) {
        return lm::wad_search::directories(requested, map_path.empty() ? map : map_path,
                                           exe_dir / "radbruter.exe", cwd);
    };
    auto locate = [](const std::vector<fs::path> &dirs, const std::string &name) {
        for (const auto &dir : dirs) if (fs::is_regular_file(dir / name)) return dir / name;
        return fs::path{};
    };
    for (const auto &requested : {std::vector<fs::path>{game}, std::vector<fs::path>{mod}}) {
        auto dirs = resolve(requested);
        require(fs::equivalent(locate(dirs, "cs_cbble.wad"), mod / "cs_cbble.wad") &&
                fs::equivalent(locate(dirs, "halflife.wad"), base / "halflife.wad"),
                "Game root or mod folder did not find mod and base WADs");
    }
    const auto automatic = resolve({});
    require(fs::equivalent(locate(automatic, "local.wad"), map_dir / "local.wad") &&
            fs::equivalent(locate(automatic, "executable.wad"), exe_dir / "executable.wad") &&
            fs::equivalent(locate(automatic, "working.wad"), cwd / "working.wad"),
            "Automatic map/executable/working-directory WAD discovery failed");
    auto maps = resolve({}, mod / "maps" / "test.bsp");
    require(!locate(maps, "cs_cbble.wad").empty() && !locate(maps, "halflife.wad").empty(),
            "Installed mod/maps path did not discover the mod and base game");
    auto dirs = resolve({game, override_dir, game, mod});
    require(fs::equivalent(locate(dirs, "shared.wad"), override_dir / "shared.wad"),
            "Automatic discovery overrode an explicit directory");
    require(!locate(dirs, "custom.WAD").empty() && locate(dirs, "hidden.wad").empty(),
            "Mod discovery missed a WAD or recursively scanned unrelated directories");
    require(dirs == resolve({game, override_dir, game, mod}), "WAD discovery order is unstable");
    for (size_t i = 0; i < dirs.size(); ++i) for (size_t j = 0; j < i; ++j)
        require(!fs::equivalent(dirs[i], dirs[j]), "Duplicate WAD search directory");
    std::cout << "WAD search: quoted/unquoted paths, game roots, mod/base folders, local discovery, priority and invalid paths passed\n";
}

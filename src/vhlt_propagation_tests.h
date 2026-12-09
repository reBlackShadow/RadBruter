template<class Gpu> void check_vhlt_sample_propagation(Gpu &gpu) {
    std::vector<LMVhltSurfaceSample> grid(15);
    for (auto &value : grid) value.surface = 99;
    grid[0] = {{1,-0.f,3}, {4,5,6}, 11,3}; grid[14] = {{-7,8,-9}, {10,11,12}, 22,3};
    const auto first = grid[0], last = grid[14];
    gpu.propagate_vhlt_sample_grids({{0,15,5,3}}, grid);
    constexpr unsigned expected[]{11,11,11,22,22, 11,11,22,22,22, 11,22,22,22,22};
    for (unsigned i = 0; i < grid.size(); ++i) {
        auto value = expected[i] == 11 ? first : last; value.flag = i == 0 || i == 14 ? 3 : 2;
        if (memcmp(&grid[i], &value, sizeof value)) throw std::runtime_error("VHLT CUDA propagation changed ordered neighbor admission or copied geometry");
    }
    grid.assign(6, {}); const auto unchanged = grid; gpu.propagate_vhlt_sample_grids({{0,6,1,6}}, grid);
    if (memcmp(grid.data(), unchanged.data(), grid.size() * sizeof(grid[0]))) throw std::runtime_error("VHLT CUDA propagation changed an entirely blocked grid");
    constexpr unsigned count = 512 * 1024;
    std::vector<LMVhltSamplePropagationJob> jobs{{0,count,1024,512}, {count,count,1024,512}, {count*2,count,1024,512}};
    grid.assign(count * 3, first);
    for (const auto &job : jobs) grid[job.first] = {};
    gpu.propagate_vhlt_sample_grids(jobs, grid);
    for (unsigned i = 0; i < grid.size(); ++i) {
        auto value = first; if (i % count == 0) value.flag = 2;
        if (memcmp(&grid[i], &value, sizeof value)) throw std::runtime_error("VHLT CUDA propagation tile changed grid data");
    }
    std::cout << "VHLT CUDA propagation: ordered ties, signed-zero geometry, blocked grids and bounded multi-tile transport passed\n";
}

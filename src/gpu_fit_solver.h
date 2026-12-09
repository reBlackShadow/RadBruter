// Included inside GPU. The fitting model and solver vectors stay on the device
// until completion; these loops only launch kernels and transport progress.
void solve_fitting(int fd, FitDeviceModel &model, LMFitConfig config, unsigned blocks, unsigned components,
                   bool single_step_reference) {
    LMFitSolveConfig solve{};
    read_all(fd, &solve, sizeof solve);
    if (solve.dimensions != model.parameters * 3 || !solve.history || solve.history > 30 ||
        !solve.iterations || solve.iterations > 1000000 || !solve.line_searches || solve.line_searches > 1000)
        throw std::runtime_error("Invalid CUDA solver dimensions or limits");
    const size_t bytes = size_t(solve.dimensions) * sizeof(double);
    require_gpu_memory(lm::size_mul(bytes, 8ull + 2ull * solve.history));
    DeviceBuffer lower, upper, state, vectors, corrections, coefficients;
    std::vector<double> input(solve.dimensions);
    auto receive = [&](DeviceBuffer &buffer) {
        read_all(fd, input.data(), bytes); buffer.upload(input.data(), bytes, stream, device);
    };
    receive(model.x); receive(lower); receive(upper);
    state.reserve(sizeof(LMFitSolveState)); vectors.reserve(bytes * 5);
    corrections.reserve(bytes * solve.history * 2); coefficients.reserve(size_t(solve.history) * 2 * sizeof(double));
    model.errors.reserve(sizeof(unsigned));
    CUdeviceptr memo = 0;
    const size_t memo_bytes = lm::size_mul(size_t(config.rows), sizeof(LMFitRowMemo));
    if (!single_step_reference && memo_bytes <= (32ull << 20)) {
        size_t available = 0, total = 0;
        cuda_check(lm::gpu_api().cuMemGetInfo(&available, &total));
        // This optional GPU cache never displaces the required scene/model.
        // Actual allocation failures still abort, rather than substituting CPU work.
        if (model.memo.capacity >= memo_bytes || available >= memo_bytes + (64ull << 20)) {
            model.memo.reserve(memo_bytes); memo = model.memo.ptr;
        }
    }
    if (!single_step_reference && getenv("LM_AUDIT_FIT_MEMO") && !memo)
        throw std::runtime_error("CUDA fitting memo audit requires its bounded device cache");
    CUdeviceptr activity = 0;
    if (!single_step_reference && !config.qrad && !getenv("RB_TEST_FIT_DENSE")) {
        if (!model.activity.ptr) {
            const size_t size = size_t((config.rows + 31) / 32) * ((config.parameters + 31) / 32) * sizeof(unsigned);
            model.activity.initialize(size, stream, 0);
            void *args[] = {&model.matrix[0].ptr, &model.matrix[1].ptr, &model.matrix[2].ptr,
                &config.rows, &config.parameters, &model.activity.ptr};
            cuda_check(lm::gpu_api().cuLaunchKernel(fit_activity_kernel, (config.rows + 127) / 128,
                config.parameters, 1, 128, 1, 1, 0, stream, args, nullptr));
        }
        activity = model.activity.ptr;
    }
    void *initialize[] = {&solve, &state.ptr, &model.x.ptr, &lower.ptr, &upper.ptr};
    cuda_check(lm::gpu_api().cuLaunchKernel(fit_initialize_solver, 1, 1, 1, 1, 1, 1, 0, stream, initialize, nullptr));
    auto enqueue_step = [&] {
        void *evaluate[] = {&model.base.ptr, &model.target.ptr, &model.floor.ptr,
            &model.matrix[0].ptr, &model.matrix[1].ptr, &model.matrix[2].ptr, &model.x.ptr, &config,
            &model.losses.ptr, &model.gradient.ptr, &model.errors.ptr, &state.ptr, &memo, &activity};
        CUfunction row_kernel = single_step_reference ? fit_rows_kernel : fit_specialized_rows[config.qrad * 2 + bool(memo)];
        if (activity) row_kernel = fit_sparse_rows[bool(memo)];
        cuda_check(lm::gpu_api().cuLaunchKernel(row_kernel, (config.rows + 255) / 256, 1, 1, 256, 1, 1, 0, stream, evaluate, nullptr));
        void *reduce[] = {&model.losses.ptr, &model.gradient.ptr, &model.matrix[0].ptr,
            &model.matrix[1].ptr, &model.matrix[2].ptr, &config.rows, &model.partial.ptr, &state.ptr, &activity, &config.parameters};
        cuda_check(lm::gpu_api().cuLaunchKernel(single_step_reference ? fit_reduce_kernel : activity ? fit_reduce_sparse_kernel : fit_reduce_colors_kernel,
            blocks, single_step_reference ? components : config.parameters, 1, 256, 1, 1, 0, stream, reduce, nullptr));
        void *finish[] = {&model.partial.ptr, &blocks, &components, &config.rows, &model.output.ptr, &state.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(fit_finish_kernel, (components + 127) / 128, 1, 1, 128, 1, 1, 0, stream, finish, nullptr));
        void *advance[] = {&solve, &state.ptr, &model.x.ptr, &lower.ptr, &upper.ptr,
            &model.output.ptr, &vectors.ptr, &corrections.ptr, &coefficients.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(fit_advance_solver, 1, 1, 1, 1, 1, 1, 0, stream, advance, nullptr));
    };
    struct SolverGraph {
        CUstream stream;
        CUgraph graph = nullptr;
        CUgraphExec executable = nullptr;
        bool capturing = false;
        ~SolverGraph() {
            if (capturing) lm::gpu_api().cuStreamEndCapture(stream, &graph);
            lm::gpu_api().cuStreamSynchronize(stream);
            if (executable) lm::gpu_api().cuGraphExecDestroy(executable);
            if (graph) lm::gpu_api().cuGraphDestroy(graph);
        }
    } graph{stream};
    const auto setup_start = Clock::now();
    if (!single_step_reference) {
        // Only launches occur during capture; all buffers/functions are ready.
        // Each terminal-state guard is uniform across the entire kernel grid.
        cuda_check(lm::gpu_api().cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
        graph.capturing = true;
        for (unsigned step = 0; step < 16; ++step) enqueue_step();
        CUresult captured = lm::gpu_api().cuStreamEndCapture(stream, &graph.graph);
        graph.capturing = false; cuda_check(captured);
        cuda_check(lm::gpu_api().cuGraphInstantiate(&graph.executable, graph.graph, 0));
    }
    double setup_seconds = std::chrono::duration<double>(Clock::now() - setup_start).count();
    for (;;) {
        const auto start = Clock::now();
        model.errors.initialize(sizeof(unsigned), stream, 0);
        if (single_step_reference) enqueue_step();
        else cuda_check(lm::gpu_api().cuGraphLaunch(graph.executable, stream));
        LMFitSolveState status{};
        // One synchronization covers both status and error transfers.
        state.stage(sizeof status, stream); model.errors.stage(sizeof(unsigned), stream);
        cuda_check(lm::gpu_api().cuStreamSynchronize(stream));
        state.read(&status, sizeof status);
        unsigned errors = 0; model.errors.read(&errors, sizeof errors);
        if (errors || status.status == 6) throw std::runtime_error("Non-finite CUDA solver input, objective or gradient");
        GpuReply reply; reply.status = status.status ? 0 : 2;
        reply.seconds = setup_seconds + std::chrono::duration<double>(Clock::now() - start).count();
        setup_seconds = 0;
        write_all(fd, &reply, sizeof reply); write_all(fd, &status, sizeof status);
        if (status.status) {
            model.x.download(input.data(), bytes, stream);
            write_all(fd, input.data(), bytes);
            return;
        }
    }
}

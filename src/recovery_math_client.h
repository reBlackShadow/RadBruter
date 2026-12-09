// Included once by runtime.cpp; all clients use the same checked wire protocol.
namespace {
class RecoveryConnection {
    FD fd_;
  public:
    RecoveryConnection(const fs::path &socket, const LMRecoveryMathConfig &config) : fd_(lm::connect_stream(socket)) {
        GpuHeader header; header.magic = recovery_math_gpu_magic; header.rows = config.rows; header.entries = config.columns;
        send(&header, sizeof header); send(&config, sizeof config);
    }
    RecoveryConnection(const RecoveryConnection &) = delete;
    void send(const void *data, size_t bytes) {
        if (bytes && !data) throw std::invalid_argument("Missing CUDA recovery input");
        try { write_all(fd_.value, data, bytes); }
        catch (const std::exception &error) {
            throw std::runtime_error("CUDA recovery mathematics failed: " + std::string(error.what()));
        }
    }
    void doubles(const double *data, size_t count) { send(data, lm::size_mul(count, sizeof(double))); }
    void receive(void *data, size_t bytes) {
        try {
            GpuReply reply; read_all(fd_.value, &reply, sizeof reply);
            if (reply.status) throw std::runtime_error("service rejected its numerical request");
            read_all(fd_.value, data, bytes);
        } catch (const std::exception &error) {
            throw std::runtime_error("CUDA recovery mathematics failed: " + std::string(error.what()));
        }
    }
};
}
struct lm::GpuRecoveryConsensus::Impl {
    RecoveryConnection connection;
    unsigned rows, columns;
    bool active = false;
    static LMRecoveryMathConfig config(unsigned rows, unsigned columns) {
        LMRecoveryMathConfig result{}; result.operation = LM_RECOVERY_CONSENSUS;
        result.rows = rows; result.columns = columns; return result;
    }
    Impl(const fs::path &socket, unsigned rows, unsigned columns)
        : connection(socket, config(rows, columns)), rows(rows), columns(columns) {}
    void command(const LMRecoveryConsensusCommand &request, void *result = nullptr, size_t bytes = 0) {
        if (!active) throw std::logic_error("CUDA consensus session is closed");
        connection.send(&request, sizeof request); connection.receive(result, bytes);
    }
};
lm::GpuRecoveryConsensus::GpuRecoveryConsensus(const fs::path &socket, unsigned rows, unsigned columns,
    const double *raw, const double *floor, const double *target, const double *const *matrices,
    const unsigned char *flags, const LMRecoveryEncoder &encoder) {
    if (!rows || rows > (1u << 24) || !columns || columns > (1u << 16) ||
        uint64_t(rows) * columns > (1u << 28) || !matrices)
        throw std::invalid_argument("Invalid CUDA consensus model dimensions");
    impl = std::make_unique<Impl>(socket, rows, columns);
    const size_t rgb = size_t(rows) * 3, count = lm::size_mul(size_t(rows), columns);
    impl->connection.doubles(raw, rgb); impl->connection.doubles(floor, rows); impl->connection.doubles(target, rgb);
    for (unsigned channel = 0; channel < 3; ++channel) impl->connection.doubles(matrices[channel], count);
    impl->connection.send(flags, rows); impl->connection.send(&encoder, sizeof encoder);
    uploaded_bytes = (rgb * 2 + rows + count * 3) * sizeof(double) + rows + sizeof encoder;
    impl->connection.receive(nullptr, 0); impl->active = true;
}
lm::GpuRecoveryConsensus::~GpuRecoveryConsensus() {
    if (impl && impl->active) try {
        LMRecoveryConsensusCommand command{}; command.operation = LM_CONSENSUS_CLOSE;
        impl->command(command); impl->active = false;
    } catch (...) {}
}
LMRecoveryPlateau lm::GpuRecoveryConsensus::plateau(unsigned column, unsigned channel, double lo, double hi) {
    if (column >= impl->columns || channel >= 3 || !std::isfinite(lo) || !std::isfinite(hi))
        throw std::invalid_argument("Invalid CUDA consensus coordinate");
    if (!(hi > lo)) return {0, 0, 0, 0, 0, 1};
    LMRecoveryConsensusCommand command{}; command.operation = LM_CONSENSUS_PLATEAU;
    command.column = column; command.channel = channel; command.lo = lo; command.hi = hi;
    LMRecoveryPlateau result{}; impl->command(command, &result, sizeof result); return result;
}
void lm::GpuRecoveryConsensus::update(unsigned column, unsigned channel, double step) {
    if (column >= impl->columns || channel >= 3 || !std::isfinite(step))
        throw std::invalid_argument("Invalid CUDA consensus update");
    LMRecoveryConsensusCommand command{}; command.operation = LM_CONSENSUS_UPDATE;
    command.column = column; command.channel = channel; command.step = step; impl->command(command);
}
std::vector<double> lm::GpuRecoveryConsensus::read() {
    LMRecoveryConsensusCommand command{}; command.operation = LM_CONSENSUS_READ;
    std::vector<double> result(size_t(impl->rows) * 3);
    impl->command(command, result.data(), result.size() * sizeof(double)); return result;
}
std::vector<double> lm::gpu_recovery_difference(const fs::path &socket, unsigned rows,
    const double *base, const double *plus, const double *minus, const double *positive,
    const double *negative, unsigned flags, unsigned channel) {
    if (!rows || !flags || flags > 3 || channel > 3) throw std::invalid_argument("Invalid CUDA derivative dimensions");
    LMRecoveryMathConfig config{}; config.operation = LM_RECOVERY_DIFFERENCE; config.rows = rows;
    config.flags = flags; config.channel = channel;
    if (flags & 1) std::copy(positive, positive + 3, config.positive);
    if (flags & 2) std::copy(negative, negative + 3, config.negative);
    RecoveryConnection connection(socket, config); const size_t rgb = size_t(rows) * 3;
    connection.doubles(base, rgb); if (flags & 1) connection.doubles(plus, rgb); if (flags & 2) connection.doubles(minus, rgb);
    std::vector<double> result(channel < 3 ? rows : rgb); connection.receive(result.data(), result.size() * sizeof(double)); return result;
}
std::vector<double> lm::gpu_recovery_scale(const fs::path &socket, unsigned rows,
    unsigned columns, const double *matrix, const double *scale) {
    if (!rows || !columns) return {};
    LMRecoveryMathConfig config{}; config.operation = LM_RECOVERY_SCALE; config.rows = rows; config.columns = columns;
    RecoveryConnection connection(socket, config); const size_t count = lm::size_mul(size_t(rows), columns);
    connection.doubles(matrix, count); connection.doubles(scale, columns);
    std::vector<double> result(count); connection.receive(result.data(), count * sizeof(double)); return result;
}
bool lm::gpu_recovery_matches(const fs::path &socket, unsigned rows, unsigned columns,
    const double *base, const double *actual, const double *const *matrices, const double *values, const double *origin) {
    LMRecoveryMathConfig config{}; config.operation = LM_RECOVERY_MATCH; config.rows = rows; config.columns = columns;
    RecoveryConnection connection(socket, config); const size_t rgb = size_t(rows) * 3, count = lm::size_mul(size_t(rows), columns);
    connection.doubles(base, rgb); connection.doubles(actual, rgb);
    for (unsigned c = 0; c < 3; ++c) connection.doubles(matrices[c], count);
    connection.doubles(values, size_t(columns) * 3); connection.doubles(origin, size_t(columns) * 3);
    unsigned result = 0; connection.receive(&result, sizeof result); return !result;
}
LMRecoveryQuality lm::gpu_recovery_quality(const fs::path &socket, unsigned rows,
    const double *bytes, const double *target, const unsigned char *flags, const double *previous) {
    LMRecoveryMathConfig config{}; config.operation = LM_RECOVERY_QUALITY; config.rows = rows; config.flags = previous != nullptr;
    RecoveryConnection connection(socket, config); const size_t rgb = size_t(rows) * 3;
    connection.doubles(bytes, rgb); connection.doubles(target, rgb); connection.send(flags, rows);
    if (previous) connection.doubles(previous, rgb);
    LMRecoveryQuality result{}; connection.receive(&result, sizeof result); return result;
}
LMRecoveryEncoder lm::gpu_recovery_encoder(const fs::path &socket, LMRecoveryEncoding encoding) {
    LMRecoveryMathConfig config{}; config.operation = LM_RECOVERY_ENCODER; config.rows = 1;
    RecoveryConnection connection(socket, config); connection.send(&encoding, sizeof encoding);
    LMRecoveryEncoder result{}; connection.receive(&result, sizeof result); return result;
}
std::vector<LMRecoveryScore> lm::gpu_recovery_recipes(const fs::path &socket, unsigned rows,
    unsigned count, const double *raw, const double *const *derivative, const double *candidates,
    const double *origin, const double *floor, const double *target, const unsigned char *flags, const LMRecoveryEncoder &encoder) {
    if (!count) return {};
    LMRecoveryMathConfig config{}; config.operation = LM_RECOVERY_RECIPES; config.rows = rows; config.columns = count;
    RecoveryConnection connection(socket, config); connection.doubles(raw, size_t(rows) * 3);
    for (unsigned c = 0; c < 3; ++c) connection.doubles(derivative[c], rows);
    connection.doubles(candidates, size_t(count) * 3); connection.doubles(origin, 3); connection.doubles(floor, rows);
    connection.doubles(target, size_t(rows) * 3); connection.send(flags, rows); connection.send(&encoder, sizeof encoder);
    std::vector<LMRecoveryScore> result(count); connection.receive(result.data(), result.size() * sizeof(result[0])); return result;
}
LMRecoveryPlateau lm::gpu_recovery_plateau(const fs::path &socket, unsigned rows,
    const double *raw, const double *floor, const double *target, const double *derivative,
    const unsigned char *flags, const LMRecoveryEncoder &encoder, unsigned channel, double lo, double hi) {
    if (!(hi > lo)) return {0, 0, 0, 0, 0, 1};
    LMRecoveryMathConfig config{}; config.operation = LM_RECOVERY_PLATEAU; config.rows = rows;
    config.channel = channel; config.positive[0] = lo; config.negative[0] = hi;
    RecoveryConnection connection(socket, config); connection.doubles(raw, size_t(rows) * 3); connection.doubles(floor, rows);
    connection.doubles(target, size_t(rows) * 3); connection.doubles(derivative, rows);
    connection.send(flags, rows); connection.send(&encoder, sizeof encoder);
    LMRecoveryPlateau result{}; connection.receive(&result, sizeof result); return result;
}
std::vector<double> lm::gpu_recovery_residual(const fs::path &socket, unsigned rows,
    unsigned columns, const double *base, const double *target, const double *const *matrices,
    const double *values, LMRecoveryEncoding encoding, bool native) {
    LMRecoveryMathConfig config{}; config.operation = LM_RECOVERY_RESIDUAL; config.rows = rows;
    config.columns = columns; config.flags = native;
    RecoveryConnection connection(socket, config); const size_t rgb = size_t(rows) * 3, count = lm::size_mul(size_t(rows), columns);
    connection.doubles(base, rgb); connection.doubles(target, rgb);
    for (unsigned c = 0; c < 3; ++c) connection.doubles(matrices[c], count);
    connection.doubles(values, size_t(columns) * 3); connection.send(&encoding, sizeof encoding);
    std::vector<double> result(rgb); connection.receive(result.data(), rgb * sizeof(double)); return result;
}
std::vector<double> lm::gpu_recovery_update(const fs::path &socket, unsigned rows,
    const double *raw, const double *derivative, unsigned channel, double step) {
    LMRecoveryMathConfig config{}; config.operation = LM_RECOVERY_UPDATE; config.rows = rows;
    config.channel = channel; config.positive[0] = step;
    RecoveryConnection connection(socket, config); connection.doubles(raw, size_t(rows) * 3); connection.doubles(derivative, rows);
    std::vector<double> result(size_t(rows) * 3); connection.receive(result.data(), result.size() * sizeof(double)); return result;
}

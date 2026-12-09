#pragma once
#include <Eigen/Core>
#include <cmath>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <typeinfo>

namespace lm {
// Exact exception types/messages from pinned LBFGSpp v0.3.0 MoreThuente.
inline bool recoverable_line_search(const std::exception &e) {
    std::string message = e.what();
    if (typeid(e) == typeid(std::logic_error))
        return message == "the moving direction does not decrease the objective function value";
    if (typeid(e) != typeid(std::runtime_error)) return false;
    return message == "the line search step became smaller than the minimum value allowed" ||
        message == "the line search step became larger than the maximum value allowed" ||
        message == "the line search routine is unable to sufficiently decrease the function value";
}
struct FiniteSolve { int iterations = 0; double loss = 0; std::string stall; };
template <class Function, class Solver, class Evaluated>
FiniteSolve minimize_finite(Function &function, Solver &solver, Eigen::VectorXd &x,
                            const Eigen::VectorXd &lo, const Eigen::VectorXd &hi, Evaluated evaluated) {
    if (!x.size() || x.size() != lo.size() || x.size() != hi.size() || !x.allFinite() ||
        lo.array().isNaN().any() || hi.array().isNaN().any() || (lo.array() > hi.array()).any())
        throw std::invalid_argument("Invalid optimization bounds or initial point");
    x = x.cwiseMax(lo).cwiseMin(hi);
    if (!x.allFinite()) throw std::invalid_argument("No finite initial optimization point");
    Eigen::VectorXd best = x, gradient;
    double best_loss = std::numeric_limits<double>::infinity();
    std::exception_ptr objective_failure;
    auto objective = [&](const Eigen::VectorXd &point, Eigen::VectorXd &g) {
        try {
            double loss = function(point, g);
            evaluated();
            if (!point.allFinite() || !std::isfinite(loss) || g.size() != point.size() || !g.allFinite())
                throw std::runtime_error("Non-finite optimization objective or invalid gradient");
            if (loss < best_loss && (point.array() >= lo.array()).all() && (point.array() <= hi.array()).all()) {
                best = point; best_loss = loss;
            }
            return loss;
        } catch (...) { objective_failure = std::current_exception(); throw; }
    };
    objective(x, gradient); // Validate the initial evaluation before entering the solver.
    FiniteSolve result;
    try { result.iterations = solver.minimize(objective, x, result.loss, lo, hi); }
    catch (const std::exception &e) {
        if (objective_failure) std::rethrow_exception(objective_failure);
        if (!recoverable_line_search(e)) throw;
        result.stall = e.what(); result.iterations = -1;
    }
    x = best; result.loss = best_loss;
    return result;
}
} // namespace lm

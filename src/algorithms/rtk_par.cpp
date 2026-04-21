#include <libgnss++/algorithms/rtk_par.hpp>

#include <libgnss++/algorithms/lambda.hpp>
#include <libgnss++/algorithms/rtk_ar_helper.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>

namespace libgnss {
namespace rtk_par {

namespace {

// Extract the subset of (float, Q) whose original indices are in `keep`.
// The result is dense and sized (m) × (m) where m = keep.size().
void extractSubset(const Eigen::VectorXd& float_in,
                   const Eigen::MatrixXd& Q_in,
                   const std::vector<int>& keep,
                   Eigen::VectorXd& float_out,
                   Eigen::MatrixXd& Q_out) {
    const int m = static_cast<int>(keep.size());
    float_out.resize(m);
    Q_out.resize(m, m);
    for (int i = 0; i < m; ++i) {
        float_out(i) = float_in(keep[i]);
        for (int j = 0; j < m; ++j) {
            Q_out(i, j) = Q_in(keep[i], keep[j]);
        }
    }
    Q_out = (Q_out + Q_out.transpose()) * 0.5;
}

// Run LAMBDA on the active subset and return the bootstrap success rate
// + ratio + fixed integers. Writes `false` into `ok` if LAMBDA failed on
// this sub-problem (degenerate covariance, etc.).
struct SubProblemOutcome {
    bool ok = false;
    double bootstrap_success = 0.0;
    double ratio = 0.0;
    Eigen::VectorXd fixed;
};

SubProblemOutcome runSubProblem(const Eigen::VectorXd& float_in,
                                const Eigen::MatrixXd& Q_in,
                                const std::vector<int>& active) {
    SubProblemOutcome out;
    Eigen::VectorXd sub_float;
    Eigen::MatrixXd sub_Q;
    extractSubset(float_in, Q_in, active, sub_float, sub_Q);

    Eigen::VectorXd D;
    Eigen::VectorXd fixed;
    double ratio = 0.0;
    if (!lambdaSearch(sub_float, sub_Q, fixed, ratio, &D)) {
        return out;
    }
    out.ok = true;
    out.bootstrap_success = rtk_ar_helper::bootstrapSuccessRate(D);
    out.ratio = ratio;
    out.fixed = std::move(fixed);
    return out;
}

}  // namespace

FfrtParResult solveFfrtPar(const Eigen::VectorXd& float_ambiguities,
                           const Eigen::MatrixXd& Q_ambiguities,
                           const FfrtParConfig& cfg) {
    FfrtParResult result;
    const int n = static_cast<int>(float_ambiguities.size());
    if (n <= 0 || Q_ambiguities.rows() != n || Q_ambiguities.cols() != n) {
        return result;
    }
    if (cfg.min_partial_size < 1 || cfg.max_drops < 0) {
        return result;
    }

    std::vector<int> active(n);
    std::iota(active.begin(), active.end(), 0);

    for (int iteration = 0; iteration <= cfg.max_drops; ++iteration) {
        const int active_size = static_cast<int>(active.size());
        result.last_evaluated_size = active_size;
        if (active_size < cfg.min_partial_size) {
            return result;
        }

        // Evaluate the current subset.
        const auto outcome = runSubProblem(float_ambiguities, Q_ambiguities, active);
        if (!outcome.ok) {
            // Degenerate LAMBDA — no hope on this descent.
            return result;
        }
        result.ratio = outcome.ratio;
        result.bootstrap_success_rate = outcome.bootstrap_success;

        if (rtk_ar_helper::acceptByBootstrapAndRatio(
                outcome.bootstrap_success, cfg.min_bootstrap_success_rate,
                outcome.ratio, cfg.min_ratio)) {
            // Accept partial fix.
            result.fixed = true;
            result.surviving_indices = active;
            result.fixed_ambiguities = std::move(outcome.fixed);
            return result;
        }

        if (iteration == cfg.max_drops) {
            return result;
        }

        // Greedy drop: scan each candidate removal and keep the one that
        // raises the bootstrap success rate the most. Ties on
        // success_rate break by ratio, then by local index (stable).
        int best_local = -1;
        double best_success = -1.0;
        double best_ratio = -1.0;
        for (int drop_local = 0; drop_local < active_size; ++drop_local) {
            std::vector<int> trial = active;
            trial.erase(trial.begin() + drop_local);
            if (static_cast<int>(trial.size()) < cfg.min_partial_size) {
                break;
            }
            const auto candidate =
                runSubProblem(float_ambiguities, Q_ambiguities, trial);
            if (!candidate.ok) continue;
            if (candidate.bootstrap_success > best_success ||
                (candidate.bootstrap_success == best_success &&
                 candidate.ratio > best_ratio)) {
                best_success = candidate.bootstrap_success;
                best_ratio = candidate.ratio;
                best_local = drop_local;
            }
        }
        if (best_local < 0) {
            return result;
        }
        active.erase(active.begin() + best_local);
        result.drops += 1;
    }
    return result;
}

}  // namespace rtk_par
}  // namespace libgnss

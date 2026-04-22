#include <libgnss++/algorithms/rtk_bie.hpp>

#include <libgnss++/algorithms/lambda.hpp>

#include <algorithm>
#include <cmath>

namespace libgnss {
namespace rtk_bie {

namespace {

double weight_for(double chi2, double chi2_min, BieDistribution distribution) {
    const double delta = chi2 - chi2_min;
    if (!std::isfinite(delta) || delta < 0.0) {
        return 0.0;
    }
    switch (distribution) {
        case BieDistribution::Gaussian:
            return std::exp(-0.5 * delta);
        case BieDistribution::Laplacian:
            return std::exp(-std::sqrt(delta));
    }
    return 0.0;
}

}  // namespace

BieResult solveBie(const Eigen::VectorXd& float_ambiguities,
                   const Eigen::MatrixXd& Q_ambiguities,
                   const BieConfig& cfg) {
    BieResult result;
    const int n = static_cast<int>(float_ambiguities.size());
    if (n <= 0 || Q_ambiguities.rows() != n || Q_ambiguities.cols() != n) {
        return result;
    }
    const int pool = std::max(2, cfg.candidate_pool_size);

    LambdaCandidates candidates;
    if (!lambdaSearchCandidates(float_ambiguities, Q_ambiguities, pool, candidates)) {
        return result;
    }
    const int m = candidates.m;
    if (m < 1) return result;

    const double chi2_min = candidates.residuals.minCoeff();

    Eigen::VectorXd weights(m);
    for (int k = 0; k < m; ++k) {
        weights(k) = weight_for(candidates.residuals(k), chi2_min, cfg.distribution);
    }
    const double total = weights.sum();
    if (!std::isfinite(total) || total <= 0.0) {
        // Pathological: only the best candidate carries any weight.
        result.ok = true;
        result.estimate = candidates.integers.col(0);
        result.nearest_integer = candidates.integers.col(0);
        result.posterior_covariance = Eigen::MatrixXd::Zero(n, n);
        result.effective_pool_size = 1.0;
        result.best_candidate_weight = 1.0;
        result.ratio = (candidates.residuals(0) > 0.0 && m >= 2)
                         ? candidates.residuals(1) / candidates.residuals(0)
                         : 0.0;
        return result;
    }
    weights /= total;

    Eigen::VectorXd estimate = Eigen::VectorXd::Zero(n);
    for (int k = 0; k < m; ++k) {
        estimate += weights(k) * candidates.integers.col(k);
    }

    Eigen::MatrixXd posterior = Eigen::MatrixXd::Zero(n, n);
    for (int k = 0; k < m; ++k) {
        Eigen::VectorXd diff = candidates.integers.col(k) - estimate;
        posterior.noalias() += weights(k) * (diff * diff.transpose());
    }

    const double denom = weights.squaredNorm();
    const double effective = denom > 0.0 ? 1.0 / denom : 0.0;

    result.ok = true;
    result.estimate = estimate;
    result.nearest_integer = estimate.array().round();
    result.posterior_covariance = posterior;
    result.effective_pool_size = effective;
    result.best_candidate_weight = weights(0);
    result.ratio = (candidates.residuals(0) > 0.0 && m >= 2)
                     ? candidates.residuals(1) / candidates.residuals(0)
                     : 0.0;
    return result;
}

}  // namespace rtk_bie
}  // namespace libgnss

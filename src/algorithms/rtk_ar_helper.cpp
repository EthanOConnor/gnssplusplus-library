#include <libgnss++/algorithms/rtk_ar_helper.hpp>

#include <cmath>

namespace libgnss {
namespace rtk_ar_helper {

namespace {

inline double standardNormalCdf(double x) {
    // Phi(x) = 0.5 * (1 + erf(x / sqrt(2)))
    return 0.5 * (1.0 + std::erf(x / std::sqrt(2.0)));
}

}  // namespace

double bootstrapSuccessRate(const Eigen::VectorXd& D) {
    const Eigen::Index n = D.size();
    if (n <= 0) {
        return 0.0;
    }
    double log_product = 0.0;
    for (Eigen::Index i = 0; i < n; ++i) {
        const double d_i = D(i);
        if (!std::isfinite(d_i) || d_i < 0.0) {
            return 0.0;
        }
        if (d_i == 0.0) {
            // Zero conditional variance ⇒ the bootstrap on this axis is
            // deterministic. Identity factor.
            continue;
        }
        const double sigma_inv_half = 1.0 / (2.0 * std::sqrt(d_i));
        const double factor = 2.0 * standardNormalCdf(sigma_inv_half) - 1.0;
        if (!std::isfinite(factor) || factor <= 0.0) {
            return 0.0;
        }
        log_product += std::log(factor);
    }
    return std::exp(log_product);
}

bool acceptByBootstrapAndRatio(double success_rate,
                               double min_success,
                               double ratio,
                               double min_ratio) {
    if (!std::isfinite(success_rate) || !std::isfinite(ratio) ||
        !std::isfinite(min_success) || !std::isfinite(min_ratio)) {
        return false;
    }
    return success_rate >= min_success && ratio >= min_ratio;
}

}  // namespace rtk_ar_helper
}  // namespace libgnss

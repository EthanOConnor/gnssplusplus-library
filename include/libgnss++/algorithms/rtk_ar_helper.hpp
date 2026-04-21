#pragma once

#include <Eigen/Dense>

namespace libgnss {
namespace rtk_ar_helper {

/**
 * Integer bootstrap success-rate (Teunissen 1998, J. Geodesy 72(10)).
 *
 * For a decorrelated ambiguity vector with LtDL conditional variances
 * `D = diag(D_1, ..., D_n)`, the closed-form upper bound on the
 * integer least-squares (ILS) success rate is
 *
 *     P_succ = prod_i [ 2 * Phi(1 / (2 * sqrt(D_i))) - 1 ]
 *
 * where `Phi` is the standard-normal CDF. This is the canonical
 * reliability gate for ambiguity resolution — it answers "how often
 * would the ILS pick the correct integer vector given this covariance?"
 *
 * The function is defined for finite non-negative `D_i`. Zero entries
 * contribute a factor of 1. Any non-finite entry or negative variance
 * returns 0.0 to make the gate fail closed.
 *
 * @param D Diagonal of the LtDL conditional-variance matrix produced by
 *          the LAMBDA reduction (cycles^2). Length must be > 0.
 * @returns Closed-form success rate in [0, 1].
 */
double bootstrapSuccessRate(const Eigen::VectorXd& D);

/**
 * Two-sided reliability gate combining bootstrap success rate and the
 * classical LAMBDA ratio test (Verhagen & Teunissen 2013, GPS Solutions
 * 17(4) — Fixed-Failure-rate Ratio Test).
 *
 * A candidate fix is admissible iff BOTH
 *
 *   - P_succ >= P_min, and
 *   - ratio  >= ratio_min.
 *
 * Fails closed on non-finite inputs. The function is deliberately pure
 * and side-effect-free so it can be reused from partial-AR, wide-lane
 * LAMBDA, and continuous-AR code paths without cross-module coupling.
 *
 * @param success_rate  Teunissen bootstrap success rate (see above).
 * @param min_success   Minimum acceptable success rate (e.g. 0.99).
 * @param ratio         Ratio test statistic (s_2 / s_1 from LAMBDA).
 * @param min_ratio     Minimum acceptable ratio (e.g. 3.0).
 */
bool acceptByBootstrapAndRatio(double success_rate,
                               double min_success,
                               double ratio,
                               double min_ratio);

}  // namespace rtk_ar_helper
}  // namespace libgnss

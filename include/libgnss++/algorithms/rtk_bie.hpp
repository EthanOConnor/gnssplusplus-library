#pragma once

#include <Eigen/Dense>

namespace libgnss {
namespace rtk_bie {

/**
 * Best Integer Equivariant (BIE) ambiguity estimator.
 *
 * BIE returns a *real-valued* ambiguity vector that is a probabilistically
 * weighted average over the top-K integer candidates rather than a single
 * committed integer. The weighting is the float-likelihood of each
 * candidate under the assumed error distribution. As the integer least-
 * squares (ILS) success rate climbs, the weights collapse onto the ILS
 * solution and BIE reproduces a hard fix; at low success rates, the
 * weights spread across multiple candidates and BIE smoothly degrades
 * toward the float solution. This is the LAMBDA-4.0 family's recommended
 * middle path between "always float" and "force a fix and pray".
 *
 * References:
 * - Teunissen 2003, "Theory of integer equivariant estimation with
 *   application to GNSS", J. Geodesy 77(7-8) — original BIE definition.
 * - Liu et al. 2024, "An improved GNSS ambiguity best integer equivariant
 *   estimation method with Laplacian distribution for urban low-cost RTK",
 *   Satellite Navigation 5(1) — LBIE (Laplacian) variant for outlier-
 *   heavy urban environments.
 * - Miao, Wu, Wang 2024, "Vectorial integer bootstrapping of best
 *   integer equivariant estimation (VIB-BIE)", J. Geodesy 98(8) — block-
 *   by-block bootstrapping for high-dimensional ambiguity vectors.
 * - Verhagen, Li, Teunissen 2024, "LAMBDA 4.0 — a new release of the
 *   LAMBDA software", GPS Solutions 28(4) — reference implementation
 *   containing the IAB / VIB / BIE variants.
 *
 * Design oracle: `ourtk/src/ambiguity/bie.rs` in the sibling Rust
 * project (same flow, same references).
 */
enum class BieDistribution {
    /// Gaussian weighting: `w_k ∝ exp(−½ * (χ²_k − χ²_min))`. The
    /// canonical Teunissen 2003 choice; collapses fastest onto the ILS
    /// solution when the success rate is high.
    Gaussian,
    /// Laplacian weighting (Liu 2024): `w_k ∝ exp(−sqrt(χ²_k − χ²_min))`.
    /// More robust to outliers; spreads weight over more candidates at
    /// the cost of a less peaky distribution when the success rate is
    /// genuinely high.
    Laplacian,
};

struct BieConfig {
    /// Maximum number of LAMBDA candidates considered in the weighted
    /// average. Miao 2024 recommends 20–50 for typical GNSS problems.
    /// Default 32 is a reasonable balance: enough probability mass for
    /// the tail to dominate the estimator when the filter is
    /// uncertain, small enough that the n*m LAMBDA back-transform
    /// stays cheap.
    int candidate_pool_size = 32;
    BieDistribution distribution = BieDistribution::Gaussian;
};

struct BieResult {
    /// True iff LAMBDA successfully enumerated the candidate pool.
    bool ok = false;
    /// Real-valued BIE estimate of the ambiguity vector (length n).
    /// This is the quantity consumers feed into the position fix; its
    /// integer rounding is available in `nearest_integer` but using it
    /// discards the outlier-robust softness BIE is purchased for.
    Eigen::VectorXd estimate;
    /// Per-coordinate rounding of `estimate`. Provided for debugging
    /// and interoperability with integer-only consumers.
    Eigen::VectorXd nearest_integer;
    /// Posterior covariance of `estimate` (n × n). Collapses toward
    /// zero at high success rates, expands toward the float covariance
    /// at low success rates.
    Eigen::MatrixXd posterior_covariance;
    /// Effective number of candidates contributing to the average:
    /// `1 / sum(w_k²)` (Kish effective sample size). A value near 1
    /// means BIE reproduces the ILS solution; `pool_size` means BIE
    /// is close to the float.
    double effective_pool_size = 0.0;
    /// Probability mass on the single best candidate. Values ≥ 0.8 are
    /// the signal that a hard integer fix is safe and BIE has mostly
    /// collapsed onto the ILS solution.
    double best_candidate_weight = 0.0;
    /// LAMBDA ratio (s_2 / s_1) of the underlying candidate pool.
    double ratio = 0.0;
};

/**
 * Run BIE on a float ambiguity vector.
 *
 * Internally: `lambdaSearchCandidates(float, Q, pool_size)` →
 * weighted-average over the returned candidate cloud using the
 * configured distribution. Pure and side-effect-free; no hidden
 * state.
 */
BieResult solveBie(const Eigen::VectorXd& float_ambiguities,
                   const Eigen::MatrixXd& Q_ambiguities,
                   const BieConfig& cfg);

}  // namespace rtk_bie
}  // namespace libgnss

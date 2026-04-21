#pragma once

#include <Eigen/Dense>

#include <vector>

namespace libgnss {
namespace rtk_par {

/**
 * Partial Ambiguity Resolution configuration.
 *
 * References:
 * - Verhagen & Teunissen 2013, "The ratio test for future GNSS ambiguity
 *   resolution", GPS Solutions 17(4) — FFRT gate on (success, ratio).
 * - Teunissen 1998, "Success probability of integer GPS ambiguity
 *   rounding and bootstrapping", J. Geodesy 72(10) — closed-form
 *   bootstrap success rate from the LtDL conditional variances.
 * - Brack 2014, "On reliable data-driven partial GNSS ambiguity
 *   resolution" — greedy iterative subset selection.
 * - Wang & Feng 2013, "Reliability of partial ambiguity fixing with
 *   multiple GNSS constellations" — per-iteration ratio test.
 *
 * Design oracle: `ourtk/src/ambiguity/par.rs` in the sibling Rust
 * project, which implements the same FFRT-PAR flow.
 */
struct FfrtParConfig {
    /// Minimum bootstrap success rate (Teunissen 1998) the surviving
    /// subset must achieve. Verhagen 2013 recommends 0.999 for
    /// safety-of-life applications and 0.99 for general surveying.
    double min_bootstrap_success_rate = 0.99;
    /// Minimum LAMBDA ratio test (s_2 / s_1) for the surviving subset.
    double min_ratio = 3.0;
    /// Smallest subset size still considered useful. Drops below this
    /// cause PAR to return failure (engine stays on float solution).
    int min_partial_size = 4;
    /// Hard cap on the number of channels PAR is willing to drop per
    /// epoch. Keeps worst-case compute bounded at O(max_drops * n).
    int max_drops = 16;
};

struct FfrtParResult {
    /// True iff PAR converged to a reliable fix.
    bool fixed = false;
    /// Indices into the original `float_ambiguities` / `Q_ambiguities`
    /// inputs that survived the iterative drops. Length = subset size.
    std::vector<int> surviving_indices;
    /// Integer values for the surviving ambiguities, in the same order
    /// as `surviving_indices`.
    Eigen::VectorXd fixed_ambiguities;
    /// Final LAMBDA ratio (s_2 / s_1) for the surviving subset.
    double ratio = 0.0;
    /// Final bootstrap success rate (Teunissen 1998) for the subset.
    double bootstrap_success_rate = 0.0;
    /// Number of channels dropped during PAR iteration.
    int drops = 0;
    /// Diagnostics: at exit, the largest subset size for which LAMBDA
    /// + bootstrap were evaluated. Useful when `fixed == false` to
    /// understand how far the greedy descent reached.
    int last_evaluated_size = 0;
};

/**
 * Resolve an integer ambiguity vector using Fixed-Failure-rate
 * Ratio-Test Partial Ambiguity Resolution (FFRT-PAR):
 *
 * 1. Run LAMBDA on the full (n) set.
 * 2. Compute the Teunissen-1998 bootstrap success rate from the
 *    decorrelated conditional-variance diagonal.
 * 3. Accept iff BOTH success_rate >= cfg.min_bootstrap_success_rate
 *    AND ratio >= cfg.min_ratio.
 * 4. Otherwise, run LAMBDA on each (n-1) subset and keep the channel
 *    whose removal raises the bootstrap success rate the most.
 * 5. Drop that channel, increment the drop counter, loop.
 * 6. Stop when either (a) both criteria pass, (b) subset size < cfg.
 *    min_partial_size, or (c) drops >= cfg.max_drops.
 *
 * Greedy drop is O(n) LAMBDA calls per iteration. For typical n <= 30
 * and max_drops <= 16, total cost is bounded at ~500 LAMBDA invocations
 * per epoch, each under 1 ms on a modern ARM core.
 *
 * @param float_ambiguities Float ambiguity estimates (n).
 * @param Q_ambiguities     Ambiguity covariance matrix (n x n).
 * @param cfg               PAR configuration knobs.
 * @returns A result struct; inspect `fixed` to know whether the engine
 *          should accept the partial fix.
 */
FfrtParResult solveFfrtPar(const Eigen::VectorXd& float_ambiguities,
                           const Eigen::MatrixXd& Q_ambiguities,
                           const FfrtParConfig& cfg);

}  // namespace rtk_par
}  // namespace libgnss

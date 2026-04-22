#pragma once

#include <Eigen/Dense>

namespace libgnss {

using Eigen::VectorXd;
using Eigen::MatrixXd;

/**
 * LAMBDA method for integer least-squares ambiguity resolution.
 *
 * Implements the LAMBDA decorrelation (ref [1]) with modified LAMBDA
 * (mlambda) search (ref [2]), ported from RTKLIB's lambda.c.
 *
 * [1] P.J.G.Teunissen, The least-square ambiguity decorrelation adjustment,
 *     J.Geodesy, Vol.70, 65-82, 1995
 * [2] X.-W.Chang, X.Yang, T.Zhou, MLAMBDA: A modified LAMBDA method for
 *     integer least-squares estimation, J.Geodesy, Vol.79, 552-565, 2005
 *
 * @param float_amb         Float ambiguity estimates (n x 1)
 * @param Q_amb             Ambiguity covariance matrix (n x n, positive definite)
 * @param fixed_amb         Output: best integer solution (n x 1)
 * @param ratio             Output: ratio of 2nd-best to best squared residual
 * @param decorrelated_D    Optional output: post-reduction LtDL diagonal
 *                          (conditional variances of the decorrelated
 *                          ambiguities). Consumers of the Teunissen-1998
 *                          integer-bootstrap success rate need this vector.
 *                          Pass `nullptr` to skip. Resized to length n on success.
 * @return true on success
 */
bool lambdaSearch(const VectorXd& float_amb, const MatrixXd& Q_amb,
                  VectorXd& fixed_amb, double& ratio,
                  VectorXd* decorrelated_D = nullptr);

/**
 * Top-K LAMBDA candidate enumeration.
 *
 * Runs the same LAMBDA reduction + MLAMBDA depth-first search as
 * `lambdaSearch` but returns ALL of the top-K integer candidates and
 * their squared residuals instead of just the best + the ratio. The
 * decorrelated LtDL conditional-variance diagonal is also exposed so
 * consumers can compute the Teunissen-1998 integer-bootstrap success
 * rate without re-running LAMBDA.
 *
 * Primary use case: Best Integer Equivariant (BIE, Teunissen 2003 /
 * LAMBDA 4.0 / Miao 2024 / Liu 2024) estimators, which form a
 * posterior-weighted average of multiple integer candidates instead
 * of hard-fixing to the single ILS solution.
 *
 * `out.integers` is `n × m` (each column is one candidate vector in
 * the original ambiguity space); `out.residuals` is `m` (squared
 * residuals matching the ratio-test convention). Candidates are
 * sorted best-first.
 */
struct LambdaCandidates {
    int n = 0;                          ///< Ambiguity dimension.
    int m = 0;                          ///< Candidates returned.
    Eigen::MatrixXd integers;           ///< n × m, each column = one candidate.
    Eigen::VectorXd residuals;          ///< m squared residuals, sorted ascending.
    Eigen::VectorXd decorrelated_D;     ///< n post-reduction conditional variances.
};

bool lambdaSearchCandidates(const VectorXd& float_amb,
                            const MatrixXd& Q_amb,
                            int max_candidates,
                            LambdaCandidates& out);

} // namespace libgnss

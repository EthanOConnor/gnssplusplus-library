#include <gtest/gtest.h>
#include <libgnss++/algorithms/rtk_par.hpp>

#include <Eigen/Dense>

using libgnss::rtk_par::FfrtParConfig;
using libgnss::rtk_par::FfrtParResult;
using libgnss::rtk_par::solveFfrtPar;

namespace {

// Build an n-channel FFRT-PAR test problem where one channel is
// deliberately poorly conditioned. The decorrelated conditional
// variance on that axis dominates the bootstrap failure mode, so a
// correct PAR implementation must discard it early and accept the
// remaining (n-1) integers.
struct PoorlyConditionedProblem {
    Eigen::VectorXd float_amb;
    Eigen::MatrixXd Q;
    int bad_index;
    Eigen::VectorXd true_integers;  // ground truth (n entries)
};

PoorlyConditionedProblem makeProblemWithOneBadChannel(int n, int bad_idx) {
    Eigen::VectorXd truth(n);
    for (int i = 0; i < n; ++i) {
        truth(i) = static_cast<double>(100 + 3 * i);
    }
    Eigen::VectorXd float_amb(n);
    for (int i = 0; i < n; ++i) {
        // Tiny perturbation so the integer is unambiguously the rounded truth.
        float_amb(i) = truth(i) + (i == bad_idx ? 0.45 : 0.03);
    }
    // Diagonal covariance: tight (1e-4) on all but the bad index. The
    // bad axis receives variance 0.5 so LAMBDA's decorrelated D will
    // have one large conditional-variance entry. A small neighbourhood
    // diagonal bump keeps the matrix well-conditioned without breaking
    // positive-definiteness.
    Eigen::MatrixXd Q = Eigen::MatrixXd::Identity(n, n) * 1e-4;
    Q(bad_idx, bad_idx) = 0.5;
    return {float_amb, Q, bad_idx, truth};
}

}  // namespace

TEST(RtkParTest, AcceptsFullSetWhenCovarianceIsTight) {
    // With all axes at sigma = 0.01 cycles, bootstrap success is
    // essentially 1 and the full-set LAMBDA fix is accepted on the
    // first iteration — no drops expected.
    const int n = 5;
    Eigen::VectorXd truth(n);
    truth << 100, 103, 106, 109, 112;
    Eigen::VectorXd float_amb(n);
    for (int i = 0; i < n; ++i) float_amb(i) = truth(i) + 0.02;
    Eigen::MatrixXd Q = Eigen::MatrixXd::Identity(n, n) * 1e-4;

    FfrtParConfig cfg;
    const FfrtParResult result = solveFfrtPar(float_amb, Q, cfg);

    ASSERT_TRUE(result.fixed);
    EXPECT_EQ(result.drops, 0);
    ASSERT_EQ(static_cast<int>(result.surviving_indices.size()), n);
    for (int i = 0; i < n; ++i) {
        EXPECT_EQ(result.surviving_indices[i], i);
        EXPECT_EQ(static_cast<int>(result.fixed_ambiguities(i)),
                  static_cast<int>(truth(i)));
    }
    EXPECT_GT(result.bootstrap_success_rate, 0.999);
    EXPECT_GE(result.ratio, cfg.min_ratio);
}

TEST(RtkParTest, DropsPoorlyConditionedChannelToSecureFix) {
    // 8 channels, index 3 is poorly conditioned. PAR must remove it and
    // return a reliable 7-channel subset.
    const int bad = 3;
    const int n = 8;
    const auto problem = makeProblemWithOneBadChannel(n, bad);

    FfrtParConfig cfg;
    cfg.max_drops = 4;
    const FfrtParResult result = solveFfrtPar(problem.float_amb, problem.Q, cfg);

    ASSERT_TRUE(result.fixed)
        << "drops=" << result.drops
        << " last_evaluated_size=" << result.last_evaluated_size
        << " bootstrap=" << result.bootstrap_success_rate
        << " ratio=" << result.ratio;
    EXPECT_GE(result.drops, 1);
    ASSERT_EQ(static_cast<int>(result.surviving_indices.size()), n - result.drops);
    // Bad channel must have been dropped.
    EXPECT_EQ(std::count(result.surviving_indices.begin(),
                         result.surviving_indices.end(), bad),
              0);
    EXPECT_GT(result.bootstrap_success_rate, cfg.min_bootstrap_success_rate);
    EXPECT_GE(result.ratio, cfg.min_ratio);

    // Fixed integers on the surviving channels must match ground truth.
    for (int i = 0; i < static_cast<int>(result.surviving_indices.size()); ++i) {
        const int orig = result.surviving_indices[i];
        EXPECT_EQ(static_cast<int>(result.fixed_ambiguities(i)),
                  static_cast<int>(problem.true_integers(orig)));
    }
}

TEST(RtkParTest, ReturnsFailureWhenAllChannelsAreBad) {
    // All axes have huge conditional variance ⇒ bootstrap stays well
    // below 99% no matter how many channels we drop. PAR must report
    // failure and leave fixed=false.
    const int n = 6;
    Eigen::VectorXd float_amb(n);
    for (int i = 0; i < n; ++i) float_amb(i) = 100.0 + 0.5;  // ambiguous
    Eigen::MatrixXd Q = Eigen::MatrixXd::Identity(n, n) * 1.0;

    FfrtParConfig cfg;
    cfg.max_drops = 2;
    const FfrtParResult result = solveFfrtPar(float_amb, Q, cfg);

    EXPECT_FALSE(result.fixed);
    EXPECT_LE(result.bootstrap_success_rate, cfg.min_bootstrap_success_rate);
}

TEST(RtkParTest, RespectsMaxDropsAndMinSize) {
    // Force PAR to give up when max_drops is exhausted even if it could
    // have kept dropping.
    const auto problem = makeProblemWithOneBadChannel(10, 4);
    FfrtParConfig cfg;
    cfg.max_drops = 0;
    const FfrtParResult no_drops = solveFfrtPar(problem.float_amb, problem.Q, cfg);
    EXPECT_EQ(no_drops.drops, 0);
    // With max_drops == 0, PAR has no room to work around the bad channel
    // and must surface failure (or accept only if the bootstrap happens
    // to already pass on the full set, which it should not here).
    EXPECT_FALSE(no_drops.fixed);

    cfg.max_drops = 5;
    cfg.min_partial_size = 15;  // impossible; only 10 channels
    const FfrtParResult bad_cfg = solveFfrtPar(problem.float_amb, problem.Q, cfg);
    EXPECT_FALSE(bad_cfg.fixed);
}

TEST(RtkParTest, FailsGracefullyOnEmptyInput) {
    Eigen::VectorXd empty(0);
    Eigen::MatrixXd empty_q(0, 0);
    const FfrtParResult result = solveFfrtPar(empty, empty_q, FfrtParConfig{});
    EXPECT_FALSE(result.fixed);
}

TEST(RtkParTest, FailsGracefullyOnDimensionMismatch) {
    Eigen::VectorXd f(4);
    f << 100, 103, 106, 109;
    Eigen::MatrixXd q = Eigen::MatrixXd::Identity(5, 5);  // mismatched
    const FfrtParResult result = solveFfrtPar(f, q, FfrtParConfig{});
    EXPECT_FALSE(result.fixed);
}

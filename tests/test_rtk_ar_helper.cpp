#include <gtest/gtest.h>
#include <libgnss++/algorithms/rtk_ar_helper.hpp>

#include <Eigen/Dense>

#include <cmath>

using libgnss::rtk_ar_helper::acceptByBootstrapAndRatio;
using libgnss::rtk_ar_helper::bootstrapSuccessRate;

namespace {

// Teunissen 1998 closed form for a single axis:
//   P(single) = 2 * Phi(1 / (2 * sqrt(D))) - 1
// For D = 0.01 cycles^2 (sigma = 0.1 cycles), 1/(2*sigma) = 5.0,
// and 2*Phi(5.0) - 1 ≈ 0.99999942669.
constexpr double kReferencePSingleD001 = 0.9999994266968562;

}  // namespace

TEST(RtkArHelperTest, BootstrapRateMatchesTeunissenClosedFormSingleAxis) {
    Eigen::VectorXd D(1);
    D << 0.01;
    EXPECT_NEAR(bootstrapSuccessRate(D), kReferencePSingleD001, 1e-12);
}

TEST(RtkArHelperTest, BootstrapRateFactorsAcrossIndependentAxes) {
    // Two independent axes with identical conditional variance should
    // yield P_single^2. This validates the product-over-axes structure
    // and the numerically-stable log-sum-exp implementation.
    Eigen::VectorXd D(2);
    D << 0.01, 0.01;
    const double expected = kReferencePSingleD001 * kReferencePSingleD001;
    EXPECT_NEAR(bootstrapSuccessRate(D), expected, 1e-12);
}

TEST(RtkArHelperTest, BootstrapRateShrinksMonotonicallyWithVariance) {
    // Higher conditional variance ⇒ lower success rate. D=1.0 cycles^2
    // (sigma=1 cycle) is the "useless" regime where ILS has almost no
    // chance on any axis; product across three axes collapses to <10%.
    Eigen::VectorXd tight(3);
    tight << 0.001, 0.001, 0.001;
    Eigen::VectorXd loose(3);
    loose << 1.0, 1.0, 1.0;
    const double p_tight = bootstrapSuccessRate(tight);
    const double p_loose = bootstrapSuccessRate(loose);
    EXPECT_GT(p_tight, p_loose);
    EXPECT_GT(p_tight, 0.99);
    EXPECT_LT(p_loose, 0.1);
}

TEST(RtkArHelperTest, BootstrapRateIsZeroOnNegativeOrNonFiniteVariance) {
    Eigen::VectorXd bad(2);
    bad << 0.01, -0.01;
    EXPECT_EQ(bootstrapSuccessRate(bad), 0.0);

    Eigen::VectorXd nan(2);
    nan << 0.01, std::nan("");
    EXPECT_EQ(bootstrapSuccessRate(nan), 0.0);
}

TEST(RtkArHelperTest, BootstrapRateHandlesZeroVarianceAsIdentityFactor) {
    // A zero-variance axis is deterministic; it contributes 1.
    Eigen::VectorXd D(2);
    D << 0.01, 0.0;
    EXPECT_NEAR(bootstrapSuccessRate(D), kReferencePSingleD001, 1e-12);
}

TEST(RtkArHelperTest, AcceptByBootstrapAndRatioRequiresBothPasses) {
    // Classical FFRT gate: P_succ AND ratio must both clear thresholds.
    EXPECT_TRUE(acceptByBootstrapAndRatio(0.995, 0.99, 3.5, 3.0));
    EXPECT_FALSE(acceptByBootstrapAndRatio(0.98, 0.99, 3.5, 3.0));
    EXPECT_FALSE(acceptByBootstrapAndRatio(0.995, 0.99, 2.9, 3.0));
    EXPECT_FALSE(acceptByBootstrapAndRatio(0.98, 0.99, 2.9, 3.0));
}

TEST(RtkArHelperTest, AcceptByBootstrapAndRatioFailsClosedOnNaN) {
    EXPECT_FALSE(acceptByBootstrapAndRatio(std::nan(""), 0.99, 3.5, 3.0));
    EXPECT_FALSE(acceptByBootstrapAndRatio(0.995, 0.99, std::nan(""), 3.0));
    EXPECT_FALSE(acceptByBootstrapAndRatio(std::numeric_limits<double>::infinity(),
                                           0.99, 3.5, 3.0));
}

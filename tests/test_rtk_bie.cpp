#include <gtest/gtest.h>
#include <libgnss++/algorithms/rtk_bie.hpp>

#include <Eigen/Dense>

#include <cmath>

using libgnss::rtk_bie::BieConfig;
using libgnss::rtk_bie::BieDistribution;
using libgnss::rtk_bie::BieResult;
using libgnss::rtk_bie::solveBie;

namespace {

// Build a tight, low-variance float ambiguity problem that should
// cause BIE to collapse onto the ILS integer solution.
BieResult tightBie() {
    const int n = 5;
    Eigen::VectorXd truth(n);
    truth << 100, 103, 106, 109, 112;
    Eigen::VectorXd float_amb(n);
    for (int i = 0; i < n; ++i) float_amb(i) = truth(i) + 0.02;
    Eigen::MatrixXd Q = Eigen::MatrixXd::Identity(n, n) * 1e-4;
    return solveBie(float_amb, Q, BieConfig{});
}

}  // namespace

TEST(RtkBieTest, CollapsesToIlsWhenVarianceIsTight) {
    const auto r = tightBie();
    ASSERT_TRUE(r.ok);
    // Near-integer estimate, peak weight on best candidate.
    for (int i = 0; i < r.estimate.size(); ++i) {
        EXPECT_NEAR(r.estimate(i), r.nearest_integer(i), 1e-6);
    }
    EXPECT_GT(r.best_candidate_weight, 0.99);
    EXPECT_LT(r.effective_pool_size, 1.05);
}

TEST(RtkBieTest, SpreadsWeightWhenVarianceIsLoose) {
    // Sigma of 0.5 cycles per axis pushes the integer rounding into
    // genuine ambiguity territory; BIE should spread weight over
    // multiple candidates and the effective pool size should be > 2.
    const int n = 4;
    Eigen::VectorXd float_amb(n);
    float_amb << 100.5, 100.5, 100.5, 100.5;
    Eigen::MatrixXd Q = Eigen::MatrixXd::Identity(n, n) * 0.25;
    const auto r = solveBie(float_amb, Q, BieConfig{});
    ASSERT_TRUE(r.ok);
    EXPECT_GT(r.effective_pool_size, 2.0);
    EXPECT_LT(r.best_candidate_weight, 0.7);
}

TEST(RtkBieTest, EstimateIsRealValuedWeightedAverage) {
    // Symmetric 1D problem at exactly 0.5: the two nearest integers
    // carry equal weight, BIE estimate lands between them.
    const int n = 1;
    Eigen::VectorXd float_amb(n);
    float_amb << 0.5;
    Eigen::MatrixXd Q = Eigen::MatrixXd::Identity(n, n) * 0.1;
    const auto r = solveBie(float_amb, Q, BieConfig{});
    ASSERT_TRUE(r.ok);
    // Not exactly integer (that's the whole point of BIE).
    EXPECT_NEAR(r.estimate(0), 0.5, 0.1);
    EXPECT_FALSE(std::abs(r.estimate(0) - std::round(r.estimate(0))) < 1e-9);
}

TEST(RtkBieTest, PosteriorCovarianceShrinksAsWeightsConcentrate) {
    const auto tight = tightBie();
    const int n = 5;
    Eigen::VectorXd float_amb(n);
    float_amb << 100.5, 103.5, 106.5, 109.5, 112.5;
    Eigen::MatrixXd Q = Eigen::MatrixXd::Identity(n, n) * 0.25;
    const auto loose = solveBie(float_amb, Q, BieConfig{});
    ASSERT_TRUE(tight.ok);
    ASSERT_TRUE(loose.ok);
    EXPECT_LT(tight.posterior_covariance.diagonal().sum(),
              loose.posterior_covariance.diagonal().sum());
}

TEST(RtkBieTest, LaplacianDistributionSpreadsMoreThanGaussian) {
    // Same ambiguous problem, compare distributions. Laplacian
    // weighting decays slower in the tail, so effective pool size
    // should be larger.
    const int n = 4;
    Eigen::VectorXd float_amb(n);
    float_amb << 100.4, 100.4, 100.4, 100.4;
    Eigen::MatrixXd Q = Eigen::MatrixXd::Identity(n, n) * 0.15;
    BieConfig g;
    g.distribution = BieDistribution::Gaussian;
    BieConfig l;
    l.distribution = BieDistribution::Laplacian;
    const auto gr = solveBie(float_amb, Q, g);
    const auto lr = solveBie(float_amb, Q, l);
    ASSERT_TRUE(gr.ok);
    ASSERT_TRUE(lr.ok);
    EXPECT_GT(lr.effective_pool_size, gr.effective_pool_size);
}

TEST(RtkBieTest, FailsGracefullyOnEmptyOrMismatchedInput) {
    Eigen::VectorXd empty(0);
    Eigen::MatrixXd emptyQ(0, 0);
    EXPECT_FALSE(solveBie(empty, emptyQ, BieConfig{}).ok);

    Eigen::VectorXd f(3);
    f << 1, 2, 3;
    Eigen::MatrixXd q = Eigen::MatrixXd::Identity(4, 4);
    EXPECT_FALSE(solveBie(f, q, BieConfig{}).ok);
}

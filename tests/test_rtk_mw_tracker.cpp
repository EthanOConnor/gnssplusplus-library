#include <gtest/gtest.h>
#include <libgnss++/algorithms/rtk_mw_tracker.hpp>

#include <cmath>
#include <random>

using libgnss::rtk_mw_tracker::MWTrackerState;
using libgnss::rtk_mw_tracker::MWVceConfig;
using libgnss::rtk_mw_tracker::mw_sample_weight;
using libgnss::rtk_mw_tracker::update_mw;

namespace {

constexpr double kDeg2Rad = 3.14159265358979323846 / 180.0;

MWTrackerState drive_samples(const MWTrackerState& start,
                             double target_mean,
                             double target_stddev,
                             int n,
                             double cn0,
                             double el_deg,
                             unsigned seed = 12345) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> dist(target_mean, target_stddev);
    MWTrackerState state = start;
    MWVceConfig cfg;
    for (int i = 0; i < n; ++i) {
        state = update_mw(state, dist(rng), cn0, el_deg * kDeg2Rad, cfg);
    }
    return state;
}

}  // namespace

TEST(RtkMwTrackerTest, SampleWeightHitsUnityAtReferenceConditions) {
    // A sample taken at zenith with the reference C/N0 must receive
    // weight 1.0 by construction (that's what "reference" means).
    MWVceConfig cfg;
    const double weight = mw_sample_weight(cfg.cn0_ref_dbhz, 90.0 * kDeg2Rad, cfg);
    EXPECT_NEAR(weight, 1.0, 1e-12);
}

TEST(RtkMwTrackerTest, SampleWeightMonotonicInElevationAndCn0) {
    MWVceConfig cfg;
    const double low_el = mw_sample_weight(cfg.cn0_ref_dbhz, 20.0 * kDeg2Rad, cfg);
    const double high_el = mw_sample_weight(cfg.cn0_ref_dbhz, 70.0 * kDeg2Rad, cfg);
    EXPECT_GT(high_el, low_el);

    const double weak_cn0 = mw_sample_weight(cfg.cn0_ref_dbhz - 12.0, 45.0 * kDeg2Rad, cfg);
    const double strong_cn0 = mw_sample_weight(cfg.cn0_ref_dbhz + 6.0, 45.0 * kDeg2Rad, cfg);
    EXPECT_GT(strong_cn0, weak_cn0);
    // 12 dB below reference with cn0_scale_db=6 gives a 4× weight reduction.
    EXPECT_NEAR(mw_sample_weight(cfg.cn0_ref_dbhz - 12.0, 90.0 * kDeg2Rad, cfg),
                0.25, 1e-9);
}

TEST(RtkMwTrackerTest, SampleWeightFloorsLowElevation) {
    MWVceConfig cfg;
    cfg.elevation_floor_rad = 10.0 * kDeg2Rad;
    const double below_floor = mw_sample_weight(cfg.cn0_ref_dbhz, 1.0 * kDeg2Rad, cfg);
    const double at_floor = mw_sample_weight(cfg.cn0_ref_dbhz, 10.0 * kDeg2Rad, cfg);
    EXPECT_NEAR(below_floor, at_floor, 1e-12);
}

TEST(RtkMwTrackerTest, RunningMeanConvergesToInputMean) {
    // Feed 200 samples drawn from N(5.0, 0.3^2) at reference conditions
    // and check that the running mean lands within a small multiple of
    // the theoretical standard error of the mean.
    const MWTrackerState start;
    const int n = 200;
    const double target_mean = 5.0;
    const double target_sigma = 0.3;
    const double expected_se = target_sigma / std::sqrt(static_cast<double>(n));
    const auto end = drive_samples(start, target_mean, target_sigma, n,
                                   MWVceConfig{}.cn0_ref_dbhz, 90.0);

    EXPECT_EQ(end.count, n);
    EXPECT_NEAR(end.mean, target_mean, 4.0 * expected_se);
}

TEST(RtkMwTrackerTest, WelfordVarianceMatchesInputVarianceWithinTwoX) {
    // Plan acceptance criterion: σ² converges within 2× after 30 samples.
    const MWTrackerState start;
    const double target_sigma = 0.2;
    const auto after30 = drive_samples(start, 0.0, target_sigma, 30,
                                       MWVceConfig{}.cn0_ref_dbhz, 90.0, /*seed=*/1234);
    const double observed_sigma = after30.stddev();
    EXPECT_GT(observed_sigma, 0.5 * target_sigma);
    EXPECT_LT(observed_sigma, 2.0 * target_sigma);

    // With more samples the estimate tightens further.
    const auto after300 = drive_samples(start, 0.0, target_sigma, 300,
                                        MWVceConfig{}.cn0_ref_dbhz, 90.0, /*seed=*/5678);
    EXPECT_NEAR(after300.stddev(), target_sigma, 0.05);
}

TEST(RtkMwTrackerTest, StandardErrorOfMeanShrinksWithSqrtN) {
    // Feed N samples, compare SE to sigma/sqrt(N). Ratio should stay
    // close to 1.0 even across different N.
    const double target_sigma = 0.15;
    const int n1 = 50;
    const int n2 = 500;
    const auto s1 = drive_samples(MWTrackerState{}, 0.0, target_sigma, n1,
                                  MWVceConfig{}.cn0_ref_dbhz, 90.0, 10);
    const auto s2 = drive_samples(MWTrackerState{}, 0.0, target_sigma, n2,
                                  MWVceConfig{}.cn0_ref_dbhz, 90.0, 20);
    const double se_predicted_1 = target_sigma / std::sqrt(static_cast<double>(n1));
    const double se_predicted_2 = target_sigma / std::sqrt(static_cast<double>(n2));
    EXPECT_LT(std::abs(s1.standard_error() / se_predicted_1 - 1.0), 0.5);
    EXPECT_LT(std::abs(s2.standard_error() / se_predicted_2 - 1.0), 0.3);
}

TEST(RtkMwTrackerTest, NonFiniteOrZeroWeightSampleIsIgnored) {
    MWVceConfig cfg;
    MWTrackerState start;
    start.count = 10;
    start.mean = 3.0;
    start.weight_sum = 10.0;
    start.m2 = 0.5;

    const MWTrackerState after_nan = update_mw(start, std::nan(""),
                                               cfg.cn0_ref_dbhz, 45.0 * kDeg2Rad, cfg);
    EXPECT_EQ(after_nan.count, start.count);
    EXPECT_DOUBLE_EQ(after_nan.mean, start.mean);
    EXPECT_DOUBLE_EQ(after_nan.m2, start.m2);

    // Negative elevation (below -90 degrees) pushes sin(el)^2 still
    // positive — but a totally-below-floor case with pathological
    // inputs should still leave state intact. Use an explicit 0-cnr
    // sample with a far-below-floor elevation; sample_weight clamps
    // elevation but cn0 could produce underflow. Confirm we don't
    // silently scramble the tracker.
    const MWTrackerState after_weak = update_mw(start, 3.1,
                                                -200.0, -90.0 * kDeg2Rad, cfg);
    // Depending on the cn0 factor, an extreme weak signal may give a
    // tiny but still-positive weight. Accept either "unchanged" or
    // "slightly updated" so long as count/mean did not wrap.
    EXPECT_GE(after_weak.count, start.count);
    EXPECT_TRUE(std::isfinite(after_weak.mean));
}

TEST(RtkMwTrackerTest, ResetAppliedByCallerPassingEmptyState) {
    // Simulate a cycle slip by passing zero-initialised state as the
    // new baseline; the arc should start fresh from the next sample.
    const auto pre_slip = drive_samples(MWTrackerState{}, 5.0, 0.1, 50,
                                        MWVceConfig{}.cn0_ref_dbhz, 60.0);
    EXPECT_GT(pre_slip.count, 0);
    const auto post_slip = drive_samples(MWTrackerState{}, 7.0, 0.1, 50,
                                         MWVceConfig{}.cn0_ref_dbhz, 60.0);
    // After reset-then-drive-with-different-mean, the tracker locks
    // onto the post-slip mean; it does not remember the pre-slip one.
    EXPECT_NEAR(post_slip.mean, 7.0, 0.05);
    EXPECT_FALSE(std::abs(post_slip.mean - pre_slip.mean) < 1e-6);
}

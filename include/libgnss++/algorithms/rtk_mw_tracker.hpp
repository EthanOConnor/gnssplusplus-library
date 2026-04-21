#pragma once

#include <cstdint>

namespace libgnss {
namespace rtk_mw_tracker {

/**
 * Per-satellite-arc Melbourne-Wübbena (MW) observable tracking with a
 * variance-component-estimation (VCE) stochastic model.
 *
 * The classical MW observable for a dual-frequency GPS-style
 * constellation is
 *
 *     MW = (f1·phi1 − f2·phi2) / (f1 − f2)
 *          − (f1·P1 + f2·P2) / (f1 + f2)  (in cycles of the wide-lane
 *                                          wavelength).
 *
 * On a clean arc with no multipath or ionosphere activity, MW is a
 * time-invariant integer plus small zero-mean noise; averaging across
 * the arc reveals the wide-lane ambiguity. In practice the noise is
 * dominated by code multipath whose amplitude varies strongly with
 * elevation and received C/N0. A fixed MW σ is therefore too loose on
 * low-elevation / low-C/N0 observations and too tight on high-quality
 * ones, making a single universal threshold suboptimal regardless of
 * which value you pick.
 *
 * This module exposes a pure, stateless update step that any caller
 * can drive: it takes the prior tracker state for one arc, a new MW
 * sample plus its C/N0 and elevation, and emits the new state. A
 * companion helper converts (C/N0, elevation) to the per-sample
 * inverse-variance weight used in Welford's online algorithm.
 *
 * References:
 * - Blewitt 1990, "An automatic editing algorithm for GPS data",
 *   GRL 17(3) — canonical smoothed MW with running mean and variance.
 * - Remote Sensing 2025, "Adaptive stochastic modeling via variance
 *   component estimation for GNSS precise positioning" — adaptive
 *   C/N0 + elevation weighting applied to the Kalman measurement
 *   variance, the same form we use here for MW noise.
 * - Li, Teunissen et al., the triple-freq EWL / WL / NL cascade
 *   lineage — MW smoothing is one step of that cascade and feeds the
 *   LAMBDA-on-WL-subspace gate in `rtk_par.cpp`.
 *
 * The tracker intentionally does NOT live inside RTKProcessor: it's a
 * header-only stateless surface so the soon-to-land WL-LAMBDA path
 * can consume it, unit tests can exercise it without instantiating a
 * solver, and alternative callers (e.g. offline MW smoothers, triple-
 * frequency EWL stages) can reuse the same math.
 */
struct MWVceConfig {
    /// Reference C/N0 at which the nominal MW σ applies. Typical
    /// low-cost-receiver experience puts this around 45 dB-Hz.
    double cn0_ref_dbhz = 45.0;
    /// Nominal MW σ at reference C/N0 and zenith (cycles of the
    /// wide-lane wavelength). 0.25 wl-cycles matches demo5-class
    /// empirical MW noise estimates.
    double nominal_sigma_cycles = 0.25;
    /// Elevation below which the weighting function clamps, so low-
    /// elevation observations do not drive per-sample weight to zero
    /// (which would destabilise the running variance).
    double elevation_floor_rad = 10.0 * 3.14159265358979323846 / 180.0;
    /// How many dB below `cn0_ref_dbhz` doubles the per-sample
    /// variance. 6 dB is the natural thermal-noise scaling; raising
    /// this makes the weighting more aggressive.
    double cn0_scale_db = 6.0;
};

struct MWTrackerState {
    /// Weighted running mean of the MW observable (cycles).
    double mean = 0.0;
    /// Welford's M2 statistic (accumulated weighted squared deviation).
    /// Variance = M2 / weight_sum; standard_error = sqrt(var / count).
    double m2 = 0.0;
    /// Total sample weight accumulated (dimensionless). For the
    /// reference sample this equals `count`; in general it's smaller
    /// than `count` because low-quality samples contribute less.
    double weight_sum = 0.0;
    /// Integer sample count — always increments by 1 per update.
    int count = 0;

    /// Weighted variance of the MW samples. Returns 0.0 for count<2.
    double variance() const;

    /// Standard deviation (sqrt of variance).
    double stddev() const;

    /// Standard error of the running mean: stddev / sqrt(count).
    /// The usual "am I allowed to round mean to an integer yet?"
    /// question is answered by comparing |mean − round(mean)| against
    /// a multiple of this quantity.
    double standard_error() const;
};

/**
 * Per-sample weight for Welford's online mean / variance update.
 *
 * The weight is `1 / (σ(el, cn0)^2 / σ_nom^2)` where σ_nom is the
 * nominal MW σ at reference conditions; i.e. a reference-conditions
 * sample gets weight 1.0. A zenith / high-C/N0 sample gets weight > 1;
 * a low-elevation / low-C/N0 sample gets weight < 1.
 *
 * @param cn0_dbhz      Received signal strength in dB-Hz.
 * @param elevation_rad Satellite elevation in radians.
 */
double mw_sample_weight(double cn0_dbhz,
                        double elevation_rad,
                        const MWVceConfig& cfg);

/**
 * Pure functional update step for the running MW tracker.
 *
 * Walks Welford's weighted online algorithm by exactly one sample.
 * Returns a new `MWTrackerState`; the input state is not mutated so
 * the update can be rolled back or speculatively applied as needed.
 *
 * Slip detection and arc-boundary reset are the caller's
 * responsibility: if the caller observes a cycle slip or decides to
 * start a fresh arc, it passes `MWTrackerState{}` as `prev`.
 *
 * @param prev        Prior state for this arc (zero-init on first).
 * @param mw_cycles   New MW sample in wide-lane cycles.
 * @param cn0_dbhz    Signal strength at this sample.
 * @param el_rad      Satellite elevation at this sample.
 * @param cfg         VCE weighting configuration.
 */
MWTrackerState update_mw(const MWTrackerState& prev,
                         double mw_cycles,
                         double cn0_dbhz,
                         double el_rad,
                         const MWVceConfig& cfg);

}  // namespace rtk_mw_tracker
}  // namespace libgnss

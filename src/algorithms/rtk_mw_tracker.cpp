#include <libgnss++/algorithms/rtk_mw_tracker.hpp>

#include <algorithm>
#include <cmath>

namespace libgnss {
namespace rtk_mw_tracker {

double MWTrackerState::variance() const {
    if (count < 2 || weight_sum <= 0.0 || !std::isfinite(m2)) {
        return 0.0;
    }
    return m2 / weight_sum;
}

double MWTrackerState::stddev() const {
    const double v = variance();
    return v > 0.0 ? std::sqrt(v) : 0.0;
}

double MWTrackerState::standard_error() const {
    if (count < 2) return 0.0;
    return stddev() / std::sqrt(static_cast<double>(count));
}

double mw_sample_weight(double cn0_dbhz,
                        double elevation_rad,
                        const MWVceConfig& cfg) {
    // Floor elevation so the sin^-2 term stays bounded. Low-elevation
    // multipath dominates the variance budget anyway — further
    // penalising it below the floor adds instability without useful
    // information.
    const double el = std::max(elevation_rad, cfg.elevation_floor_rad);
    const double sin_el = std::sin(el);
    const double sin_el2 = sin_el * sin_el;
    if (sin_el2 <= 0.0 || !std::isfinite(sin_el2)) {
        return 0.0;
    }
    // Reference variance is the nominal sigma^2 at (el=90deg, cn0=ref).
    // Per-sample variance scales as (nominal_sigma^2 / sin^2(el)) times
    // a C/N0-driven factor of 2^((cn0_ref - cn0) / cn0_scale_db).
    // Weight is the inverse ratio so a reference sample yields 1.0.
    const double cn0_delta_db = cfg.cn0_ref_dbhz - cn0_dbhz;
    const double scale = std::max(cfg.cn0_scale_db, 1e-6);
    const double cn0_factor = std::pow(2.0, -cn0_delta_db / scale);
    const double weight = sin_el2 * cn0_factor;
    if (!std::isfinite(weight) || weight <= 0.0) {
        return 0.0;
    }
    return weight;
}

MWTrackerState update_mw(const MWTrackerState& prev,
                         double mw_cycles,
                         double cn0_dbhz,
                         double el_rad,
                         const MWVceConfig& cfg) {
    MWTrackerState next = prev;
    if (!std::isfinite(mw_cycles)) {
        return next;
    }
    const double w = mw_sample_weight(cn0_dbhz, el_rad, cfg);
    if (w <= 0.0) {
        return next;
    }
    // Welford's weighted online algorithm. See D. West, "Updating mean
    // and variance estimates: an improved method", Commun. ACM 22 (9),
    // 1979 — the weighted extension of the classical unweighted form.
    const double new_weight_sum = prev.weight_sum + w;
    if (new_weight_sum <= 0.0 || !std::isfinite(new_weight_sum)) {
        return next;
    }
    const double delta = mw_cycles - prev.mean;
    const double new_mean = prev.mean + (w / new_weight_sum) * delta;
    const double delta2 = mw_cycles - new_mean;
    const double new_m2 = prev.m2 + w * delta * delta2;
    next.mean = new_mean;
    next.m2 = new_m2;
    next.weight_sum = new_weight_sum;
    next.count = prev.count + 1;
    return next;
}

}  // namespace rtk_mw_tracker
}  // namespace libgnss

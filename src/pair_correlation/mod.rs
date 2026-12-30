mod analysis;
mod types;

pub(crate) use analysis::configuration_digest;
pub use analysis::homogeneous_pair_correlation;
pub use types::{
    HomogeneousPairCorrelationConfig, HomogeneousPairCorrelationError,
    HomogeneousPairCorrelationInference, HomogeneousPairCorrelationResult, PairCorrelationKernel,
    PairCorrelationPoint, PairCorrelationPointStatus,
};

/// Bound on the rounding error of any kernel weight, from distances between coordinates of at
/// most `largest_coordinate_um`.
pub(crate) fn epanechnikov_error(
    largest_radius_um: f64,
    largest_coordinate_um: f64,
    bandwidth_um: f64,
) -> f64 {
    let length_error =
        4.0 * f64::EPSILON * (largest_coordinate_um + largest_radius_um + bandwidth_um);
    // The kernel falls by at most 1.5 per bandwidth, over the bandwidth that normalizes it.
    1.5 * (length_error / bandwidth_um + 2.0 * f64::EPSILON) / bandwidth_um
}

pub(crate) fn epanechnikov_weight(
    radius_um: f64,
    distance_um: f64,
    bandwidth_um: f64,
) -> Option<f64> {
    let scaled = (radius_um - distance_um) / bandwidth_um;
    (scaled.abs() < 1.0).then(|| 0.75 * (1.0 - scaled * scaled) / bandwidth_um)
}

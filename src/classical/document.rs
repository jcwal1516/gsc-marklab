use crate::edge_corrected::document::{valid_digest, valid_window, DocumentTexts, StoredAnalysis};
use crate::result_vocabulary::{
    BoundaryDistanceOwner, DuplicatePointPolicy, PairTraversal, SpatialExecutionMode,
};
use crate::workflow_codec::unit_interval;

use crate::{
    errors::{MarklabError, Result},
    spatial::{ClassicalSpatialResult, ClassicalSpatialStatus, KlPointStatus},
};

use super::analysis::classical_configuration_digest;

pub const CLASSICAL_SPATIAL_FORMAT: &str = "marklab.classical_spatial";
pub const CLASSICAL_SPATIAL_FORMAT_VERSION: &str = "1";

impl StoredAnalysis for ClassicalSpatialResult {
    const FORMAT: &'static str = CLASSICAL_SPATIAL_FORMAT;
    const FORMAT_VERSION: &'static str = CLASSICAL_SPATIAL_FORMAT_VERSION;
    const TEXTS: DocumentTexts = DocumentTexts {
        decoded: "classical spatial result",
        encoded: "classical result",
        normalized: None,
        format_error: "classical result format is not marklab.classical_spatial",
        workflow_error: "classical workflow identity is invalid",
    };

    fn validate_document(&self) -> Result<()> {
        validate_analysis(self)
    }
}

fn validate_analysis(analysis: &ClassicalSpatialResult) -> Result<()> {
    if !valid_window(&analysis.window, true) {
        return schema("classical result has an invalid observation-window summary");
    }
    let geometry = &analysis.geometry;
    if geometry.point_count != analysis.null_design.conditioned_point_count
        || !geometry.maximum_radius_um.is_finite()
        || geometry.maximum_radius_um <= 0.0
        || geometry.total_pair_visits < geometry.observed_pair_visits
        || !valid_digest(&geometry.logical_digest)
        || geometry.execution_mode != SpatialExecutionMode::Exact
        || geometry.duplicate_policy != DuplicatePointPolicy::Reject
        || geometry.boundary_distance_owner != BoundaryDistanceOwner::ObservationWindow2d
        || geometry.pair_traversal != PairTraversal::ExactStreamingOrderedPairs
    {
        return schema("classical result has an invalid geometry summary");
    }
    let configuration = &analysis.configuration;
    if configuration.radius_count != analysis.curve.len()
        || !valid_digest(&configuration.logical_digest)
        || [
            configuration.limits.maximum_points,
            configuration.limits.maximum_radii,
            configuration.limits.maximum_pair_visits,
            configuration.limits.maximum_csr_draws,
            configuration.limits.maximum_retained_bytes,
        ]
        .contains(&0)
        || configuration.limits.maximum_points < geometry.point_count
        || configuration.limits.maximum_radii < analysis.curve.len()
    {
        return schema("classical result has an invalid configuration summary");
    }
    let null = &analysis.null_design;
    if null.simulations == 0
        || !null.alpha.is_finite()
        || null.alpha <= 0.0
        || null.alpha >= 1.0
        || (null.simulations.saturating_add(1) as f64) * null.alpha < 1.0
    {
        return schema("classical result has an invalid null design");
    }
    if analysis.curve.is_empty() {
        return schema("classical result curve must not be empty");
    }

    let mut previous_radius = 0.0;
    let mut inference_eligible_count = 0_usize;
    for point in &analysis.curve {
        if !point.radius_um.is_finite()
            || point.radius_um <= previous_radius
            || !point.theoretical_k.is_finite()
            || !same_calculated_float(
                point.theoretical_k,
                std::f64::consts::PI * point.radius_um * point.radius_um,
            )
            || point.theoretical_l != point.radius_um
        {
            return schema("classical result curve has invalid radius or theoretical values");
        }
        previous_radius = point.radius_um;
        match point.status {
            KlPointStatus::Available => {
                let (Some(k), Some(l)) = (point.k, point.l) else {
                    return schema("available classical curve points require K and L");
                };
                let expected_denominator = geometry
                    .point_count
                    .checked_mul(point.eligible_centers)
                    .ok_or_else(|| {
                        MarklabError::Schema("classical result count overflow".into())
                    })?;
                let expected_k = analysis.window.area_um2 * point.ordered_pairs as f64
                    / expected_denominator as f64;
                let maximum_pairs = point
                    .eligible_centers
                    .checked_mul(geometry.point_count.saturating_sub(1))
                    .ok_or_else(|| {
                        MarklabError::Schema("classical result count overflow".into())
                    })?;
                if point.eligible_centers == 0
                    || point.eligible_centers > geometry.point_count
                    || point.ordered_pairs > maximum_pairs
                    || !k.is_finite()
                    || k < 0.0
                    || !l.is_finite()
                    || l < 0.0
                    || !same_calculated_float(k, expected_k)
                    || !same_calculated_float(l, (k / std::f64::consts::PI).sqrt())
                {
                    return schema(
                        "available classical curve point violates the border K/L identity",
                    );
                }
            }
            KlPointStatus::NoEligibleCenters => {
                if point.eligible_centers != 0
                    || point.ordered_pairs != 0
                    || point.k.is_some()
                    || point.l.is_some()
                {
                    return schema("unavailable classical curve point contains a value");
                }
            }
        }
        if point.inference_eligible {
            inference_eligible_count += 1;
            if point.status != KlPointStatus::Available
                || !finite_nonnegative(point.lower_l)
                || !finite_nonnegative(point.upper_l)
                || point.lower_l > point.upper_l
            {
                return schema("inference-eligible classical curve point has invalid envelopes");
            }
        } else if point.lower_l.is_some() || point.upper_l.is_some() {
            return schema("inference-ineligible classical curve point contains envelopes");
        }
    }
    if geometry.maximum_radius_um != previous_radius {
        return schema("geometry maximum radius does not match the result curve");
    }
    let radii = analysis
        .curve
        .iter()
        .map(|point| point.radius_um)
        .collect::<Vec<_>>();
    let expected_configuration_digest = classical_configuration_digest(
        &radii,
        null.simulations,
        null.seed,
        null.alpha,
        configuration.limits,
    );
    if configuration.logical_digest != expected_configuration_digest.to_string() {
        return schema("classical configuration digest does not match its result fields");
    }

    match analysis.status {
        ClassicalSpatialStatus::Available => {
            let Some(inference) = &analysis.inference else {
                return schema("available classical result requires global inference");
            };
            if inference.simulations != null.simulations
                || inference.eligible_radius_count != inference_eligible_count
                || inference_eligible_count == 0
                || !unit_interval(inference.p_global)
                || inference.p_global < 1.0 / (null.simulations + 1) as f64
                || !unit_interval(inference.erl_depth)
                || !unit_interval(inference.critical_depth)
            {
                return schema("classical global inference summary is inconsistent");
            }
        }
        ClassicalSpatialStatus::InsufficientPoints => {
            if geometry.point_count >= 2
                || analysis.inference.is_some()
                || inference_eligible_count != 0
                || analysis.csr_candidate_draws != 0
            {
                return schema("insufficient-points classical result is inconsistent");
            }
        }
        ClassicalSpatialStatus::InsufficientInferenceSupport => {
            if geometry.point_count < 2
                || analysis.inference.is_some()
                || inference_eligible_count != 0
            {
                return schema("insufficient-inference classical result is inconsistent");
            }
        }
    }
    if geometry.point_count >= 2 {
        let minimum_draws = geometry
            .point_count
            .checked_mul(null.simulations)
            .ok_or_else(|| MarklabError::Schema("classical result count overflow".into()))?;
        if analysis.csr_candidate_draws < minimum_draws {
            return schema("classical result CSR draw count is inconsistent");
        }
    }
    Ok(())
}

fn finite_nonnegative(value: Option<f64>) -> bool {
    value.is_some_and(|value| value.is_finite() && value >= 0.0)
}

fn same_calculated_float(actual: f64, expected: f64) -> bool {
    if actual == expected {
        return true;
    }
    if !actual.is_finite() || !expected.is_finite() || expected == 0.0 {
        return false;
    }
    (actual - expected).abs() <= 16.0 * f64::EPSILON * actual.abs().max(expected.abs())
}

fn schema<T>(message: &str) -> Result<T> {
    Err(MarklabError::Schema(message.into()))
}

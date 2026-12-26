use crate::edge_corrected::document::{valid_digest, DocumentTexts, StoredAnalysis};
use crate::result_vocabulary::{EdgeCorrection, NearestNeighborOwner, ProbeSamplingMethod};
use crate::workflow_codec::{nearly_equal, unit_interval};

use crate::{errors::MarklabError, Result};

use super::{analysis::configuration_digest, types::*};

pub const NEAREST_SPACE_FORMAT: &str = "marklab.nearest_space";
pub const NEAREST_SPACE_FORMAT_VERSION: &str = "1";

impl StoredAnalysis for NearestSpaceResult {
    const FORMAT: &'static str = NEAREST_SPACE_FORMAT;
    const FORMAT_VERSION: &'static str = NEAREST_SPACE_FORMAT_VERSION;
    const TEXTS: DocumentTexts = DocumentTexts {
        decoded: "nearest-space result",
        encoded: "nearest-space result",
        normalized: None,
        format_error: "nearest-space result format is invalid",
        workflow_error: "nearest-space workflow identity is invalid",
    };

    fn validate_document(&self) -> Result<()> {
        validate_analysis(self)
    }
}

fn validate_analysis(result: &NearestSpaceResult) -> Result<()> {
    if result.curve.is_empty()
        || result.configuration.radius_count != result.curve.len()
        || !valid_digest(&result.configuration.logical_digest)
        || !valid_digest(&result.geometry.logical_digest)
        || !valid_digest(&result.probes.logical_digest)
        || result.geometry.point_count != result.null_design.conditioned_point_count
        || result.geometry.nearest_query_count > result.configuration.limits.maximum_nearest_queries
        || result.geometry.estimated_storage_bytes
            > result.configuration.limits.maximum_retained_bytes
        || result.geometry.nearest_neighbor_owner != NearestNeighborOwner::SpatialIndex2d
        || result.geometry.edge_correction != EdgeCorrection::StandardBorderReducedSample
        || result.probes.method != ProbeSamplingMethod::FixedCellCentredRectangularGrid
        || result.probes.requested_grid.contains(&0)
        || result.probes.retained_probe_count == 0
        || result.probes.retained_probe_count > result.configuration.limits.maximum_probes
        || result
            .probes
            .spacing_um
            .iter()
            .any(|value| !finite_positive(*value))
        || !finite_positive(result.probes.maximum_location_error_um)
    {
        return schema("nearest-space result has invalid identity or resource metadata");
    }
    let radii = result
        .curve
        .iter()
        .map(|point| point.radius_um)
        .collect::<Vec<_>>();
    let config = NearestSpaceConfig::new(
        radii,
        result.probes.requested_grid,
        result.null_design.simulations,
        result.null_design.seed,
        result.null_design.alpha,
        result.configuration.j_denominator_epsilon,
        result.configuration.limits,
    )
    .map_err(|error| MarklabError::Schema(error.to_string()))?;
    if configuration_digest(&config).to_string() != result.configuration.logical_digest
        || result.geometry.maximum_radius_um != *config.radii_um().last().expect("radii")
    {
        return schema("nearest-space configuration digest is inconsistent");
    }
    let mut f_eligible = 0_usize;
    let mut g_eligible = 0_usize;
    let mut j_eligible = 0_usize;
    for point in &result.curve {
        validate_distribution(
            point.f_status,
            point.eligible_probes,
            point.probes_with_event_within_radius,
            point.f,
        )?;
        validate_distribution(
            point.g_status,
            point.eligible_event_centers,
            point.events_with_neighbor_within_radius,
            point.g,
        )?;
        match point.j_status {
            JPointStatus::Available => {
                let (Some(f), Some(g), Some(j)) = (point.f, point.g, point.j) else {
                    return schema("available J requires finite F, G, and J");
                };
                if 1.0 - f <= result.configuration.j_denominator_epsilon
                    || !nearly_equal(j, (1.0 - g) / (1.0 - f))
                {
                    return schema("nearest-space J identity is invalid");
                }
            }
            JPointStatus::DenominatorTooSmall => {
                if point.f.is_none()
                    || point.g.is_none()
                    || point.j.is_some()
                    || 1.0 - point.f.expect("checked F")
                        > result.configuration.j_denominator_epsilon
                {
                    return schema("nearest-space J denominator status is inconsistent");
                }
            }
            JPointStatus::MissingComponent => {
                if point.j.is_some() || (point.f.is_some() && point.g.is_some()) {
                    return schema("nearest-space missing-component J is inconsistent");
                }
            }
        }
        f_eligible += validate_envelope(
            point.f_inference_eligible,
            point.lower_f,
            point.upper_f,
            point.f,
        )?;
        g_eligible += validate_envelope(
            point.g_inference_eligible,
            point.lower_g,
            point.upper_g,
            point.g,
        )?;
        j_eligible += validate_envelope(
            point.j_inference_eligible,
            point.lower_j,
            point.upper_j,
            point.j,
        )?;
    }
    validate_inference(result.inference.f.as_ref(), f_eligible, result)?;
    validate_inference(result.inference.g.as_ref(), g_eligible, result)?;
    validate_inference(result.inference.j.as_ref(), j_eligible, result)?;
    match result.status {
        NearestSpaceStatus::Available => {
            if result.geometry.point_count < 2
                || (result.inference.f.is_none()
                    && result.inference.g.is_none()
                    && result.inference.j.is_none())
            {
                return schema("available nearest-space result lacks inference support");
            }
        }
        NearestSpaceStatus::InsufficientEvents => {
            if result.geometry.point_count >= 2 {
                return schema("insufficient-events nearest-space status is inconsistent");
            }
        }
        NearestSpaceStatus::InsufficientInferenceSupport => {
            if result.geometry.point_count < 2
                || result.inference.f.is_some()
                || result.inference.g.is_some()
                || result.inference.j.is_some()
            {
                return schema("nearest-space inference-support status is inconsistent");
            }
        }
    }
    Ok(())
}

fn validate_distribution(
    status: DistributionPointStatus,
    denominator: usize,
    numerator: usize,
    value: Option<f64>,
) -> Result<()> {
    if numerator > denominator {
        return schema("nearest-space distribution count is invalid");
    }
    match status {
        DistributionPointStatus::Available => {
            let Some(value) = value else {
                return schema("available nearest-space distribution lacks a value");
            };
            if denominator == 0
                || !unit_interval(value)
                || !nearly_equal(value, numerator as f64 / denominator as f64)
            {
                return schema("nearest-space distribution identity is invalid");
            }
        }
        DistributionPointStatus::NoEligibleCenters => {
            if denominator != 0 || numerator != 0 || value.is_some() {
                return schema("no-eligible-centers distribution is inconsistent");
            }
        }
        DistributionPointStatus::InsufficientEvents => {
            if value.is_some() || numerator != 0 {
                return schema("insufficient-events G distribution is inconsistent");
            }
        }
    }
    Ok(())
}

fn validate_envelope(
    eligible: bool,
    lower: Option<f64>,
    upper: Option<f64>,
    observed: Option<f64>,
) -> Result<usize> {
    if eligible {
        if observed.is_none()
            || !lower.is_some_and(f64::is_finite)
            || !upper.is_some_and(f64::is_finite)
            || lower > upper
        {
            return schema("nearest-space eligible envelope is invalid");
        }
        Ok(1)
    } else if lower.is_some() || upper.is_some() {
        schema("nearest-space ineligible radius contains an envelope")
    } else {
        Ok(0)
    }
}

fn validate_inference(
    inference: Option<&NearestSpaceComponentInference>,
    eligible_count: usize,
    result: &NearestSpaceResult,
) -> Result<()> {
    match inference {
        Some(inference)
            if inference.eligible_radius_count == eligible_count
                && eligible_count > 0
                && unit_interval(inference.p_global)
                && inference.p_global >= 1.0 / (result.null_design.simulations + 1) as f64
                && unit_interval(inference.erl_depth)
                && unit_interval(inference.critical_depth) =>
        {
            Ok(())
        }
        None if eligible_count == 0 => Ok(()),
        _ => schema("nearest-space component inference is inconsistent"),
    }
}

fn finite_positive(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

fn schema<T>(message: &str) -> Result<T> {
    Err(MarklabError::Schema(message.into()))
}

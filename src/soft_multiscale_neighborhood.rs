use marklab_project::ContentDigest;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::{
    classical::SpatialGeometryPlan2D,
    mark_pair_plan::PairPlanLimits,
    marks::{DeclaredScalarPatternInput, ScalarMarkId, SoftNeighborhoodCompositionRow},
    soft_neighborhood_composition::{
        composition_rows, CompositionRows, SoftNeighborhoodCompositionError,
    },
    ObservationWindow2D,
};

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SoftMultiscaleNeighborhoodLimits {
    pub maximum_points: usize,
    pub maximum_classes: usize,
    pub maximum_radii: usize,
    pub maximum_values: usize,
    /// Maximum directed neighbor visits summed across all radii.
    pub maximum_pair_visits: usize,
    pub maximum_retained_bytes: usize,
}

crate::spatial_config::impl_spatial_limits!(
    SoftMultiscaleNeighborhoodLimits,
    SoftMultiscaleNeighborhoodError,
    maximum_points,
    maximum_classes,
    maximum_radii,
    maximum_values,
    maximum_pair_visits,
    maximum_retained_bytes,
);

#[derive(Clone, Debug, PartialEq)]
pub struct SoftMultiscaleNeighborhoodConfig {
    radii_um: Box<[f64]>,
    limits: SoftMultiscaleNeighborhoodLimits,
}

impl SoftMultiscaleNeighborhoodConfig {
    pub fn new(
        radii_um: Vec<f64>,
        limits: SoftMultiscaleNeighborhoodLimits,
    ) -> Result<Self, SoftMultiscaleNeighborhoodError> {
        if radii_um.is_empty()
            || radii_um.len() > limits.maximum_radii
            || radii_um.iter().any(|radius| {
                !radius.is_finite() || *radius <= 0.0 || !(radius * radius).is_finite()
            })
            || radii_um.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(SoftMultiscaleNeighborhoodError::InvalidConfig);
        }
        Ok(Self {
            radii_um: radii_um.into_boxed_slice(),
            limits,
        })
    }

    pub fn radii_um(&self) -> &[f64] {
        &self.radii_um
    }

    pub fn limits(&self) -> SoftMultiscaleNeighborhoodLimits {
        self.limits
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SoftMultiscaleNeighborhoodScale {
    pub radius_um: f64,
    pub directed_pair_visits: usize,
    pub zero_neighbor_cell_count: usize,
    /// Directed-incidence-weighted target class mass, or `None` for an empty graph.
    pub mean_neighbor_class_mass: Option<Vec<f64>>,
    pub rows: Vec<SoftNeighborhoodCompositionRow>,
    pub graph_digest: String,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SoftMultiscaleNeighborhoodResult {
    pub case_id: String,
    pub timepoint: String,
    pub mark_id: String,
    #[serde(with = "crate::measurement_status_wire")]
    pub measurement_status: marklab_data::MeasurementStatus,
    pub coordinate_frame_id: String,
    pub window_digest: String,
    pub class_ids: Vec<String>,
    pub configuration_digest: String,
    /// Directed neighbor incidences summed across all scales.
    pub total_directed_pair_visits: usize,
    /// One result per caller-supplied radius, in the same order.
    pub scales: Vec<SoftMultiscaleNeighborhoodScale>,
    /// Total-variation distance between adjacent available aggregate vectors.
    ///
    /// An entry is `None` when either adjacent radius has no neighbor incidences.
    pub adjacent_scale_total_variation_distance: Vec<Option<f64>>,
    pub estimated_storage_bytes: usize,
    pub limits: SoftMultiscaleNeighborhoodLimits,
}

/// Compute complete-simplex neighborhood composition over prespecified physical radii.
///
/// The input MarkTable and observation window must share the same physical coordinate frame. The
/// function builds one deterministic geometry plan, performs no scale selection, and returns an
/// explicit unavailable state for scales without neighbor incidences.
pub fn soft_multiscale_neighborhood_composition(
    input: &DeclaredScalarPatternInput<'_>,
    window: &ObservationWindow2D,
    mark_id: &ScalarMarkId,
    config: &SoftMultiscaleNeighborhoodConfig,
) -> Result<SoftMultiscaleNeighborhoodResult, SoftMultiscaleNeighborhoodError> {
    if window.coordinate_frame_id() != Some(input.coordinate_frame_id()) {
        return Err(SoftMultiscaleNeighborhoodError::CoordinateFrameMismatch);
    }
    let table = input
        .mark_table()
        .ok_or(SoftMultiscaleNeighborhoodError::MissingProbabilitySimplex)?;
    let values = table
        .probability_simplex_values(mark_id)
        .ok_or(SoftMultiscaleNeighborhoodError::MissingProbabilitySimplex)?;
    let levels = table
        .probability_simplex_levels(mark_id)
        .ok_or(SoftMultiscaleNeighborhoodError::MissingProbabilitySimplex)?;
    let status = table
        .measurement_status(mark_id)
        .ok_or(SoftMultiscaleNeighborhoodError::MissingProbabilitySimplex)?;
    let points = input.pattern().len();
    let classes = levels.len();
    if points == 0 {
        return Err(SoftMultiscaleNeighborhoodError::EmptyInput);
    }
    if points > config.limits.maximum_points {
        return Err(SoftMultiscaleNeighborhoodError::PointLimitExceeded);
    }
    if classes > config.limits.maximum_classes {
        return Err(SoftMultiscaleNeighborhoodError::ClassLimitExceeded);
    }
    let expected_values = points
        .checked_mul(classes)
        .ok_or(SoftMultiscaleNeighborhoodError::SizeOverflow)?;
    if values.len() != expected_values || values.len() > config.limits.maximum_values {
        return Err(SoftMultiscaleNeighborhoodError::ValueLimitExceeded);
    }
    let plan = PairPlanLimits::from(config.limits)
        .geometry(input.pattern(), window)
        .map_err(geometry)?;
    let scale_values = config
        .radii_um
        .len()
        .checked_mul(points)
        .and_then(|value| value.checked_mul(classes))
        .and_then(|value| value.checked_mul(std::mem::size_of::<f64>()))
        .ok_or(SoftMultiscaleNeighborhoodError::SizeOverflow)?;
    let row_storage = config
        .radii_um
        .len()
        .checked_mul(points)
        .and_then(|value| value.checked_mul(std::mem::size_of::<SoftNeighborhoodCompositionRow>()))
        .ok_or(SoftMultiscaleNeighborhoodError::SizeOverflow)?;
    let aggregate_storage = config
        .radii_um
        .len()
        .checked_mul(classes)
        .and_then(|value| value.checked_mul(std::mem::size_of::<f64>()))
        .ok_or(SoftMultiscaleNeighborhoodError::SizeOverflow)?;
    let scale_storage = config
        .radii_um
        .len()
        .checked_mul(std::mem::size_of::<SoftMultiscaleNeighborhoodScale>())
        .ok_or(SoftMultiscaleNeighborhoodError::SizeOverflow)?;
    let adjacent_storage = config
        .radii_um
        .len()
        .saturating_sub(1)
        .checked_mul(std::mem::size_of::<Option<f64>>())
        .ok_or(SoftMultiscaleNeighborhoodError::SizeOverflow)?;
    let scratch = points
        .checked_mul(std::mem::size_of::<crate::geom::spatial_index::Neighbor>())
        .ok_or(SoftMultiscaleNeighborhoodError::SizeOverflow)?;
    let cell_text = input
        .cell_ids()
        .iter()
        .try_fold(0_usize, |total, cell| {
            total.checked_add(cell.as_str().len())
        })
        .and_then(|value| value.checked_mul(config.radii_um.len()))
        .ok_or(SoftMultiscaleNeighborhoodError::SizeOverflow)?;
    let class_text = levels
        .iter()
        .try_fold(0_usize, |total, level| total.checked_add(level.len()))
        .ok_or(SoftMultiscaleNeighborhoodError::SizeOverflow)?;
    let estimated_storage_bytes = plan
        .estimated_storage_bytes()
        .checked_add(scale_values)
        .and_then(|value| value.checked_add(row_storage))
        .and_then(|value| value.checked_add(aggregate_storage))
        .and_then(|value| value.checked_add(scale_storage))
        .and_then(|value| value.checked_add(adjacent_storage))
        .and_then(|value| value.checked_add(scratch))
        .and_then(|value| value.checked_add(cell_text))
        .and_then(|value| value.checked_add(class_text))
        .ok_or(SoftMultiscaleNeighborhoodError::SizeOverflow)?;
    if estimated_storage_bytes > config.limits.maximum_retained_bytes {
        return Err(SoftMultiscaleNeighborhoodError::RetainedByteLimitExceeded {
            required: estimated_storage_bytes,
            maximum: config.limits.maximum_retained_bytes,
        });
    }
    let declared_digest = input.declared_artifact_digest().map_err(|error| {
        SoftMultiscaleNeighborhoodError::InvalidDeclaredInput {
            reason: error.to_string(),
        }
    })?;
    let configuration_digest = configuration_digest(declared_digest, window, mark_id, config);
    let mut scales = Vec::new();
    scales
        .try_reserve_exact(config.radii_um.len())
        .map_err(|_| SoftMultiscaleNeighborhoodError::AllocationFailed)?;
    let mut total_visits = 0_usize;
    for radius in &config.radii_um {
        let scale = evaluate_scale(
            input,
            values,
            classes,
            &plan,
            *radius,
            configuration_digest,
            &mut total_visits,
            config.limits.maximum_pair_visits,
        )?;
        scales.push(scale);
    }
    let adjacent_scale_total_variation_distance = scales
        .windows(2)
        .map(|pair| {
            match (
                pair[0].mean_neighbor_class_mass.as_deref(),
                pair[1].mean_neighbor_class_mass.as_deref(),
            ) {
                (Some(left), Some(right)) => Some(
                    0.5 * left
                        .iter()
                        .zip(right)
                        .map(|(left, right)| (left - right).abs())
                        .sum::<f64>(),
                ),
                _ => None,
            }
        })
        .collect();
    Ok(SoftMultiscaleNeighborhoodResult {
        case_id: input.pattern().meta.case_id.clone(),
        timepoint: input.pattern().meta.timepoint.clone(),
        mark_id: mark_id.as_str().into(),
        measurement_status: status,
        coordinate_frame_id: input.coordinate_frame_id().as_str().into(),
        window_digest: window.descriptor().logical_digest.to_string(),
        class_ids: levels.to_vec(),
        configuration_digest: configuration_digest.to_string(),
        total_directed_pair_visits: total_visits,
        scales,
        adjacent_scale_total_variation_distance,
        estimated_storage_bytes,
        limits: config.limits,
    })
}

#[allow(clippy::too_many_arguments)]
fn evaluate_scale(
    input: &DeclaredScalarPatternInput<'_>,
    values: &[f32],
    classes: usize,
    plan: &SpatialGeometryPlan2D,
    radius: f64,
    configuration_digest: ContentDigest,
    total_visits: &mut usize,
    maximum_visits: usize,
) -> Result<SoftMultiscaleNeighborhoodScale, SoftMultiscaleNeighborhoodError> {
    let previous_visits = *total_visits;
    let CompositionRows {
        rows,
        mean_neighbor_class_mass,
        directed_pair_visits,
        zero_neighbor_cell_count,
    } = composition_rows(
        plan.index(),
        input.cell_ids(),
        values,
        classes,
        radius,
        maximum_visits - previous_visits,
    )
    .map_err(|error| match error {
        // The visit ceiling covers all scales, so report the cumulative count.
        SoftNeighborhoodCompositionError::PairVisitLimitExceeded { observed, .. } => {
            match previous_visits.checked_add(observed) {
                Some(observed) => SoftMultiscaleNeighborhoodError::PairVisitLimitExceeded {
                    observed,
                    maximum: maximum_visits,
                },
                None => SoftMultiscaleNeighborhoodError::SizeOverflow,
            }
        }
        SoftNeighborhoodCompositionError::Geometry { reason } => {
            SoftMultiscaleNeighborhoodError::Geometry { reason }
        }
        SoftNeighborhoodCompositionError::AllocationFailed => {
            SoftMultiscaleNeighborhoodError::AllocationFailed
        }
        // `composition_rows` returns no other variant than size overflow.
        _ => SoftMultiscaleNeighborhoodError::SizeOverflow,
    })?;
    *total_visits = previous_visits + directed_pair_visits;
    let graph_digest = ContentDigest::from_framed([
        b"marklab-soft-multiscale-radius-graph-v1".as_slice(),
        plan.logical_digest().as_bytes(),
        &radius.to_bits().to_be_bytes(),
        configuration_digest.as_bytes(),
    ]);
    Ok(SoftMultiscaleNeighborhoodScale {
        radius_um: radius,
        directed_pair_visits,
        zero_neighbor_cell_count,
        mean_neighbor_class_mass,
        rows,
        graph_digest: graph_digest.to_string(),
    })
}

pub(crate) fn configuration_digest(
    declared_digest: ContentDigest,
    window: &ObservationWindow2D,
    mark_id: &ScalarMarkId,
    config: &SoftMultiscaleNeighborhoodConfig,
) -> ContentDigest {
    let mut fields = vec![
        b"marklab-soft-multiscale-neighborhood-v1".to_vec(),
        declared_digest.as_bytes().to_vec(),
        window.descriptor().logical_digest.as_bytes().to_vec(),
        mark_id.as_str().as_bytes().to_vec(),
    ];
    for radius in &config.radii_um {
        fields.push(radius.to_bits().to_be_bytes().to_vec());
    }
    fields.extend([
        (config.limits.maximum_points as u128)
            .to_be_bytes()
            .to_vec(),
        (config.limits.maximum_classes as u128)
            .to_be_bytes()
            .to_vec(),
        (config.limits.maximum_radii as u128).to_be_bytes().to_vec(),
        (config.limits.maximum_values as u128)
            .to_be_bytes()
            .to_vec(),
        (config.limits.maximum_pair_visits as u128)
            .to_be_bytes()
            .to_vec(),
        (config.limits.maximum_retained_bytes as u128)
            .to_be_bytes()
            .to_vec(),
    ]);
    ContentDigest::from_framed(fields.iter().map(Vec::as_slice))
}

fn geometry(error: impl std::fmt::Display) -> SoftMultiscaleNeighborhoodError {
    SoftMultiscaleNeighborhoodError::Geometry {
        reason: error.to_string(),
    }
}

#[derive(Clone, Debug, Error, PartialEq)]
pub enum SoftMultiscaleNeighborhoodError {
    #[error("soft multiscale neighborhood resource limits must be positive")]
    InvalidResourceLimit,
    #[error("soft multiscale radii must be nonempty, bounded, finite, positive, and increasing")]
    InvalidConfig,
    #[error("typed probability-simplex column is missing")]
    MissingProbabilitySimplex,
    #[error("soft multiscale neighborhood requires at least one row")]
    EmptyInput,
    #[error("soft multiscale input and window frames differ")]
    CoordinateFrameMismatch,
    #[error("soft multiscale point limit exceeded")]
    PointLimitExceeded,
    #[error("soft multiscale class limit exceeded")]
    ClassLimitExceeded,
    /// The contiguous simplex-value ceiling or expected shape was violated.
    #[error("soft multiscale value limit exceeded")]
    ValueLimitExceeded,
    #[error("soft multiscale pair visits exceeded {maximum} at {observed}")]
    PairVisitLimitExceeded { observed: usize, maximum: usize },
    #[error("soft multiscale requires {required} bytes; maximum is {maximum}")]
    RetainedByteLimitExceeded { required: usize, maximum: usize },
    #[error("soft multiscale declared input is invalid: {reason}")]
    InvalidDeclaredInput { reason: String },
    #[error("soft multiscale geometry failed: {reason}")]
    Geometry { reason: String },
    #[error("soft multiscale size arithmetic overflow")]
    SizeOverflow,
    #[error("soft multiscale allocation failed")]
    AllocationFailed,
}

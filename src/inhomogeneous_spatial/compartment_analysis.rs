use crate::result_vocabulary::{
    CompartmentInterfaceEventPolicy, EdgeCorrection, InhomogeneousNullModel,
    IntensityBoundaryCorrection, IntensityCrossFit, IntensityEstimator, SpatialRandomizationUnit,
};
use crate::{
    classical::{sample_conditional_csr, window_summary, SpatialGeometryPlan2D},
    common::seeds::{derive_seed, SeedEndpoint},
    compartments::BinaryCompartmentPartition2D,
    spatial::ClassicalSpatialError,
    Pattern,
};

use super::{
    analysis::{
        check_pattern, check_retained_bytes, dependency, null_envelope, Counters, EnvelopePoint,
        Evaluation, TestedCurve,
    },
    compartment_identity::{
        piecewise_configuration_digest, piecewise_intensity_digest, retained_bytes,
    },
    compartment_types::{
        PiecewiseCompartmentIntensityLevel, PiecewiseCompartmentIntensityPoint,
        PiecewiseCompartmentIntensitySummary, PiecewiseCompartmentRole,
        PiecewiseCompartmentSpatialConfig, PiecewiseCompartmentSpatialResult,
    },
    pair::{evaluate_curve, geometry_limits},
    InhomogeneousSpatialError, InhomogeneousSpatialInference,
};

struct FittedPiecewiseIntensity {
    intensities: Vec<f64>,
    negative_count: usize,
    positive_count: usize,
    negative_intensity: f64,
    positive_intensity: f64,
    point_values: Vec<PiecewiseCompartmentIntensityPoint>,
}

struct SampledPiecewisePattern {
    x: Vec<f64>,
    y: Vec<f64>,
    intensities: Vec<f64>,
}

/// The location null fixes the observed count in each exact compartment and
/// samples uniformly inside the corresponding polygonal window. Observed
/// events on the shared interface and compartments with fewer than two events
/// are rejected because weighting requires an unambiguous, positive leave-one-out intensity.
pub fn analyze_piecewise_compartment_spatial_pattern(
    pattern: &Pattern,
    partition: &BinaryCompartmentPartition2D,
    config: &PiecewiseCompartmentSpatialConfig,
) -> Result<PiecewiseCompartmentSpatialResult, InhomogeneousSpatialError> {
    analyze_piecewise_compartment_spatial_pattern_capturing(pattern, partition, config, None)
}

pub(crate) fn analyze_piecewise_compartment_spatial_pattern_capturing(
    pattern: &Pattern,
    partition: &BinaryCompartmentPartition2D,
    config: &PiecewiseCompartmentSpatialConfig,
    capture: Option<&mut super::NullCurveCapture>,
) -> Result<PiecewiseCompartmentSpatialResult, InhomogeneousSpatialError> {
    check_pattern(pattern, config.limits.maximum_points)?;
    let required_bytes = retained_bytes(pattern.len(), partition, config)?;
    check_retained_bytes(required_bytes, config.limits.maximum_retained_bytes)?;
    let mut counters = Counters::default();
    let tested = test_piecewise_curve(
        pattern,
        partition,
        config,
        &mut counters,
        capture,
        |plan, intensities, counters| {
            evaluate_curve(
                plan,
                intensities,
                &config.radii_um,
                config.limits.maximum_pair_visits,
                counters,
            )
        },
    )?;
    Ok(PiecewiseCompartmentSpatialResult {
        case_id: pattern.meta.case_id.clone(),
        timepoint: pattern.meta.timepoint.clone(),
        window: window_summary(partition.observation_window().descriptor()),
        intensity: tested.intensity,
        edge_correction: EdgeCorrection::StandardBorderInverseIntensityRatio,
        configuration_digest: piecewise_configuration_digest(config).to_string(),
        compartment_queries: pattern.len(),
        observed_pair_visits: tested.observed_pair_visits,
        total_pair_visits: counters.pair_visits,
        estimated_storage_bytes: required_bytes,
        limits: config.limits,
        curve: tested.curve,
        inference: tested.inference,
    })
}

pub(super) fn test_piecewise_curve<P: EnvelopePoint>(
    pattern: &Pattern,
    partition: &BinaryCompartmentPartition2D,
    config: &PiecewiseCompartmentSpatialConfig,
    counters: &mut Counters,
    capture: Option<&mut super::NullCurveCapture>,
    evaluate: impl Fn(
        &SpatialGeometryPlan2D,
        &[f64],
        &mut Counters,
    ) -> Result<Evaluation<P>, InhomogeneousSpatialError>,
) -> Result<TestedCurve<P, PiecewiseCompartmentIntensitySummary>, InhomogeneousSpatialError> {
    let fitted = fit_piecewise_intensity(pattern, partition, config, counters)?;
    let geometry_limits = geometry_limits(config.limits)?;
    let plan = |x: &[f64], y: &[f64]| {
        SpatialGeometryPlan2D::new(x, y, partition.observation_window(), geometry_limits)
            .map_err(dependency)
    };
    let mut observed = evaluate(
        &plan(&pattern.x_um, &pattern.y_um)?,
        &fitted.intensities,
        counters,
    )?;
    let envelope = null_envelope(
        &mut observed,
        config.simulations,
        config.alpha,
        None,
        capture,
        |simulation, _| {
            let sampled = sample_piecewise_null_pattern(
                pattern.len(),
                partition,
                &fitted,
                config,
                simulation,
                counters,
            )?;
            evaluate(
                &plan(&sampled.x, &sampled.y)?,
                &sampled.intensities,
                counters,
            )
        },
    )?;
    Ok(TestedCurve {
        intensity: into_piecewise_intensity_summary(pattern, partition, fitted),
        curve: observed.points,
        observed_pair_visits: observed.pair_visits,
        inference: InhomogeneousSpatialInference {
            null_model:
                InhomogeneousNullModel::FixedBinaryCompartmentCountsUniformWithinExactPartition,
            randomization_unit:
                SpatialRandomizationUnit::WholeLocationPatternConditionedOnBinaryCompartmentCounts,
            p_global: envelope.p_global,
            erl_depth: envelope.erl_depth,
            critical_depth: envelope.critical_depth,
            eligible_radius_count: envelope.eligible_radius_count,
            simulations_completed: config.simulations,
            seed: config.seed,
            alpha: config.alpha,
            null_draws: counters.null_draws,
            support_redraws: envelope.support_redraws,
        },
    })
}

fn into_piecewise_intensity_summary(
    pattern: &Pattern,
    partition: &BinaryCompartmentPartition2D,
    fitted: FittedPiecewiseIntensity,
) -> PiecewiseCompartmentIntensitySummary {
    let descriptor = partition.descriptor();
    let artifact_digest = piecewise_intensity_digest(
        pattern,
        partition,
        fitted.negative_count,
        fitted.positive_count,
        fitted.negative_intensity,
        fitted.positive_intensity,
        &fitted.point_values,
    );
    PiecewiseCompartmentIntensitySummary {
        estimator: IntensityEstimator::PiecewiseConstantBinaryCompartment,
        cross_fit: IntensityCrossFit::LeaveOneOutWithinCompartment,
        boundary_correction: IntensityBoundaryCorrection::ExactCompartmentArea,
        interface_event_policy: CompartmentInterfaceEventPolicy::Reject,
        partition_digest: descriptor.logical_digest.to_string(),
        artifact_digest: artifact_digest.to_string(),
        negative: PiecewiseCompartmentIntensityLevel {
            role: PiecewiseCompartmentRole::Negative,
            compartment_id: descriptor.negative_compartment_id.clone(),
            area_um2: descriptor.negative_area_um2,
            event_count: fitted.negative_count,
            leave_one_out_training_count: fitted.negative_count - 1,
            intensity_per_um2: fitted.negative_intensity,
        },
        positive: PiecewiseCompartmentIntensityLevel {
            role: PiecewiseCompartmentRole::Positive,
            compartment_id: descriptor.positive_compartment_id.clone(),
            area_um2: descriptor.positive_area_um2,
            event_count: fitted.positive_count,
            leave_one_out_training_count: fitted.positive_count - 1,
            intensity_per_um2: fitted.positive_intensity,
        },
        point_values: fitted.point_values,
    }
}

fn fit_piecewise_intensity(
    pattern: &Pattern,
    partition: &BinaryCompartmentPartition2D,
    config: &PiecewiseCompartmentSpatialConfig,
    counters: &mut Counters,
) -> Result<FittedPiecewiseIntensity, InhomogeneousSpatialError> {
    let mut roles = Vec::new();
    roles
        .try_reserve_exact(pattern.len())
        .map_err(|_| InhomogeneousSpatialError::AllocationFailed)?;
    let mut negative_count = 0_usize;
    let mut positive_count = 0_usize;
    for row in 0..pattern.len() {
        counters.intensity_evaluations = counters
            .intensity_evaluations
            .checked_add(1)
            .ok_or(InhomogeneousSpatialError::SizeOverflow)?;
        if counters.intensity_evaluations > config.limits.maximum_compartment_queries {
            return Err(InhomogeneousSpatialError::CompartmentQueryLimitExceeded {
                maximum: config.limits.maximum_compartment_queries,
            });
        }
        let signed = partition
            .signed_interface_distance_um(pattern.x_um[row], pattern.y_um[row])
            .map_err(dependency)?;
        let role = if signed < 0.0 {
            negative_count = negative_count
                .checked_add(1)
                .ok_or(InhomogeneousSpatialError::SizeOverflow)?;
            PiecewiseCompartmentRole::Negative
        } else if signed > 0.0 {
            positive_count = positive_count
                .checked_add(1)
                .ok_or(InhomogeneousSpatialError::SizeOverflow)?;
            PiecewiseCompartmentRole::Positive
        } else {
            return Err(InhomogeneousSpatialError::PointOnCompartmentInterface { row });
        };
        roles.push(role);
    }
    let descriptor = partition.descriptor();
    require_two(&descriptor.negative_compartment_id, negative_count)?;
    require_two(&descriptor.positive_compartment_id, positive_count)?;
    let negative_intensity = (negative_count - 1) as f64 / descriptor.negative_area_um2;
    let positive_intensity = (positive_count - 1) as f64 / descriptor.positive_area_um2;
    if !negative_intensity.is_finite()
        || negative_intensity <= 0.0
        || !positive_intensity.is_finite()
        || positive_intensity <= 0.0
    {
        return Err(InhomogeneousSpatialError::Dependency(
            "piecewise compartment intensity is not finite and positive".into(),
        ));
    }
    let mut intensities = Vec::new();
    let mut point_values = Vec::new();
    intensities
        .try_reserve_exact(pattern.len())
        .and_then(|()| point_values.try_reserve_exact(pattern.len()))
        .map_err(|_| InhomogeneousSpatialError::AllocationFailed)?;
    for (row, role) in roles.iter().copied().enumerate() {
        let (compartment_id, observed_count, intensity) = match role {
            PiecewiseCompartmentRole::Negative => (
                descriptor.negative_compartment_id.clone(),
                negative_count,
                negative_intensity,
            ),
            PiecewiseCompartmentRole::Positive => (
                descriptor.positive_compartment_id.clone(),
                positive_count,
                positive_intensity,
            ),
        };
        intensities.push(intensity);
        point_values.push(PiecewiseCompartmentIntensityPoint {
            row,
            role,
            compartment_id,
            observed_compartment_count: observed_count,
            training_point_count: observed_count - 1,
            intensity_per_um2: intensity,
        });
    }
    Ok(FittedPiecewiseIntensity {
        intensities,
        negative_count,
        positive_count,
        negative_intensity,
        positive_intensity,
        point_values,
    })
}

fn require_two(compartment_id: &str, observed: usize) -> Result<(), InhomogeneousSpatialError> {
    if observed < 2 {
        return Err(InhomogeneousSpatialError::SparseCompartment {
            compartment_id: compartment_id.into(),
            observed,
        });
    }
    Ok(())
}

fn sample_compartment(
    window: &crate::ObservationWindow2D,
    point_count: usize,
    seed: u64,
    draws: &mut usize,
    maximum_draws: usize,
) -> Result<(Vec<f64>, Vec<f64>), InhomogeneousSpatialError> {
    match sample_conditional_csr(window, point_count, seed, draws, maximum_draws) {
        Ok(points) => Ok(points),
        Err(ClassicalSpatialError::CsrDrawLimitExceeded { maximum }) => {
            Err(InhomogeneousSpatialError::NullDrawLimitExceeded { maximum })
        }
        Err(error) => Err(dependency(error)),
    }
}

fn sample_piecewise_null_pattern(
    point_count: usize,
    partition: &BinaryCompartmentPartition2D,
    fitted: &FittedPiecewiseIntensity,
    config: &PiecewiseCompartmentSpatialConfig,
    simulation: usize,
    counters: &mut Counters,
) -> Result<SampledPiecewisePattern, InhomogeneousSpatialError> {
    let seed_index = simulation
        .checked_mul(2)
        .ok_or(InhomogeneousSpatialError::SizeOverflow)?;
    let negative_seed = derive_seed(
        config.seed,
        SeedEndpoint::PiecewiseCompartmentSpatialNull,
        seed_index,
    );
    let positive_seed = derive_seed(
        config.seed,
        SeedEndpoint::PiecewiseCompartmentSpatialNull,
        seed_index
            .checked_add(1)
            .ok_or(InhomogeneousSpatialError::SizeOverflow)?,
    );
    let (negative_x, negative_y) = sample_compartment(
        partition.negative_window(),
        fitted.negative_count,
        negative_seed,
        &mut counters.null_draws,
        config.limits.maximum_null_draws,
    )?;
    let (positive_x, positive_y) = sample_compartment(
        partition.positive_window(),
        fitted.positive_count,
        positive_seed,
        &mut counters.null_draws,
        config.limits.maximum_null_draws,
    )?;
    let mut x = Vec::new();
    let mut y = Vec::new();
    let mut intensities = Vec::new();
    x.try_reserve_exact(point_count)
        .and_then(|()| y.try_reserve_exact(point_count))
        .and_then(|()| intensities.try_reserve_exact(point_count))
        .map_err(|_| InhomogeneousSpatialError::AllocationFailed)?;
    x.extend(negative_x);
    x.extend(positive_x);
    y.extend(negative_y);
    y.extend(positive_y);
    intensities.resize(fitted.negative_count, fitted.negative_intensity);
    intensities.resize(point_count, fitted.positive_intensity);
    Ok(SampledPiecewisePattern { x, y, intensities })
}

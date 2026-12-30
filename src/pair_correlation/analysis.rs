use crate::result_vocabulary::EdgeCorrection;
use marklab_project::ContentDigest;

use crate::common::{digest::DigestFields, finite::canonical_zero};

use crate::{
    classical::{has_complete_rows, window_summary, ClassicalNullDesign, SpatialGeometryPlan2D},
    common::seeds::SeedEndpoint,
    edge_corrected::inference::{conditional_csr_envelope, CsrError, CsrResult, CurveEvaluation},
    mark_pair_plan::erl_workspace_bytes,
    ObservationWindow2D, Pattern,
};

use super::epanechnikov_weight;
use super::types::*;

pub fn homogeneous_pair_correlation(
    pattern: &Pattern,
    window: &ObservationWindow2D,
    config: &HomogeneousPairCorrelationConfig,
) -> Result<HomogeneousPairCorrelationResult, HomogeneousPairCorrelationError> {
    if !has_complete_rows(pattern) {
        return Err(HomogeneousPairCorrelationError::PatternShapeMismatch);
    }
    let required_bytes = retained_bytes(pattern.len(), config)?;
    if required_bytes > config.limits.maximum_retained_bytes {
        return Err(HomogeneousPairCorrelationError::RetainedByteLimitExceeded {
            required: required_bytes,
            maximum: config.limits.maximum_retained_bytes,
        });
    }
    let observed_plan =
        SpatialGeometryPlan2D::new(&pattern.x_um, &pattern.y_um, window, config.limits)
            .map_err(dependency)?;
    let mut used_pair_visits = 0_usize;
    let observed = evaluate(
        &observed_plan,
        pattern.len(),
        window.area_um2(),
        config,
        &mut used_pair_visits,
    )?;
    let observed_pair_visits = used_pair_visits;
    let null = ClassicalNullDesign::conditional_csr(
        pattern,
        config.simulations,
        config.seed,
        config.alpha,
    );
    let CsrResult {
        curve,
        inference,
        candidate_draws: csr_candidate_draws,
    } = conditional_csr_envelope(
        window,
        &null,
        config.limits,
        SeedEndpoint::PairCorrelationCsr,
        observed,
        |x, y| {
            let plan =
                SpatialGeometryPlan2D::new(x, y, window, config.limits).map_err(dependency)?;
            evaluate(
                &plan,
                pattern.len(),
                window.area_um2(),
                config,
                &mut used_pair_visits,
            )
        },
        |point, lower, upper| {
            point.inference_eligible = true;
            point.lower_g = Some(lower);
            point.upper_g = Some(upper);
        },
    )
    .map_err(|error| match error {
        CsrError::Allocation => HomogeneousPairCorrelationError::AllocationFailed,
        CsrError::Simulation(error) => dependency(error),
        CsrError::Evaluation(error) => error,
        CsrError::Inference(reason) => HomogeneousPairCorrelationError::Dependency(reason),
    })?;
    Ok(HomogeneousPairCorrelationResult {
        case_id: pattern.meta.case_id.clone(),
        timepoint: pattern.meta.timepoint.clone(),
        window: window_summary(window.descriptor()),
        kernel: PairCorrelationKernel::Epanechnikov,
        bandwidth_um: config.bandwidth_um,
        edge_correction: EdgeCorrection::StandardBorderRadiusPlusBandwidth,
        null_model: crate::spatial::ClassicalNullModel::HomogeneousCsrConditionalOnCount,
        randomization_unit: crate::spatial::ClassicalRandomizationUnit::WholeLocationPattern,
        geometry_digest: observed_plan.logical_digest().to_string(),
        observed_pair_visits,
        total_pair_visits: used_pair_visits,
        estimated_storage_bytes: required_bytes,
        configuration_digest: configuration_digest(config).to_string(),
        limits: config.limits,
        simulations: config.simulations,
        seed: config.seed,
        alpha: config.alpha,
        csr_candidate_draws,
        curve,
        inference: inference.map(|summary| HomogeneousPairCorrelationInference {
            p_global: summary.p_global,
            erl_depth: summary.erl_depth,
            critical_depth: summary.critical_depth,
            eligible_radius_count: summary.eligible_radius_count,
        }),
    })
}

fn evaluate(
    plan: &SpatialGeometryPlan2D,
    point_count: usize,
    area_um2: f64,
    config: &HomogeneousPairCorrelationConfig,
    used_pair_visits: &mut usize,
) -> Result<CurveEvaluation<PairCorrelationPoint>, HomogeneousPairCorrelationError> {
    let radii = &config.radii_um;
    let mut eligible_centers = vec![0_usize; radii.len()];
    let mut support_pairs = vec![0_usize; radii.len()];
    let mut weight_sums = vec![0.0_f64; radii.len()];
    let maximum_query = radii[radii.len() - 1] + config.bandwidth_um;
    for (source, boundary) in plan.boundary_distances().iter().copied().enumerate() {
        let eligible_end =
            radii.partition_point(|radius| *radius + config.bandwidth_um <= boundary);
        for eligible in &mut eligible_centers[..eligible_end] {
            *eligible = eligible
                .checked_add(1)
                .ok_or(HomogeneousPairCorrelationError::SizeOverflow)?;
        }
        if eligible_end == 0 {
            continue;
        }
        let query_radius = maximum_query.min(boundary);
        let mut visitor_error = None;
        plan.index()
            .visit_within_radius(source, query_radius, |neighbor| {
                if visitor_error.is_some() {
                    return;
                }
                *used_pair_visits = match used_pair_visits.checked_add(1) {
                    Some(value) => value,
                    None => {
                        visitor_error = Some(HomogeneousPairCorrelationError::SizeOverflow);
                        return;
                    }
                };
                if *used_pair_visits > config.limits.maximum_pair_visits {
                    visitor_error = Some(HomogeneousPairCorrelationError::PairVisitLimitExceeded {
                        maximum: config.limits.maximum_pair_visits,
                    });
                    return;
                }
                let lower = neighbor.distance_um - config.bandwidth_um;
                let upper = neighbor.distance_um + config.bandwidth_um;
                let start = radii.partition_point(|radius| *radius <= lower);
                let end = radii
                    .partition_point(|radius| *radius < upper)
                    .min(eligible_end);
                for index in start..end {
                    let weight = epanechnikov_weight(
                        radii[index],
                        neighbor.distance_um,
                        config.bandwidth_um,
                    )
                    .expect("partitioned compact support");
                    if weight < 0.0 || !weight.is_finite() {
                        visitor_error = Some(HomogeneousPairCorrelationError::Dependency(
                            "kernel produced an invalid weight".into(),
                        ));
                        return;
                    }
                    support_pairs[index] = match support_pairs[index].checked_add(1) {
                        Some(value) => value,
                        None => {
                            visitor_error = Some(HomogeneousPairCorrelationError::SizeOverflow);
                            return;
                        }
                    };
                    weight_sums[index] += weight;
                }
            })
            .map_err(dependency)?;
        if let Some(error) = visitor_error {
            return Err(error);
        }
    }
    let mut curve = CurveEvaluation::try_with_capacity(radii.len())
        .map_err(|_| HomogeneousPairCorrelationError::AllocationFailed)?;
    for index in 0..radii.len() {
        let status = if eligible_centers[index] == 0 {
            PairCorrelationPointStatus::NoEligibleCenters
        } else if support_pairs[index] == 0 {
            PairCorrelationPointStatus::NoPairsInKernelSupport
        } else {
            PairCorrelationPointStatus::Available
        };
        let estimable = point_count >= 2 && eligible_centers[index] > 0;
        let g = estimable
            .then(|| {
                let denominator = 2.0
                    * std::f64::consts::PI
                    * radii[index]
                    * point_count as f64
                    * eligible_centers[index] as f64;
                area_um2 * weight_sums[index] / denominator
            })
            .filter(|value| value.is_finite())
            .map(canonical_zero);
        if estimable && g.is_none() {
            return Err(HomogeneousPairCorrelationError::Dependency(
                "pair-correlation normalization produced a non-finite value".into(),
            ));
        }
        curve.values.push(g.unwrap_or(0.0));
        curve.eligible.push(g.is_some());
        curve.points.push(PairCorrelationPoint {
            radius_um: radii[index],
            status,
            eligible_centers: eligible_centers[index],
            directed_pairs_in_support: support_pairs[index],
            kernel_weight_sum: canonical_zero(weight_sums[index]),
            g,
            theoretical_g: 1.0,
            inference_eligible: false,
            lower_g: None,
            upper_g: None,
        });
    }
    Ok(curve)
}

fn retained_bytes(
    point_count: usize,
    config: &HomogeneousPairCorrelationConfig,
) -> Result<usize, HomogeneousPairCorrelationError> {
    let plan = SpatialGeometryPlan2D::storage_bytes_for_len(point_count)
        .ok_or(HomogeneousPairCorrelationError::SizeOverflow)?;
    let generated = point_count
        .checked_mul(2 * std::mem::size_of::<f64>())
        .ok_or(HomogeneousPairCorrelationError::SizeOverflow)?;
    let matrices = config
        .simulations
        .checked_mul(config.radii_um.len())
        .and_then(|value| value.checked_mul(std::mem::size_of::<f64>()))
        .ok_or(HomogeneousPairCorrelationError::SizeOverflow)?;
    let curve = config
        .radii_um
        .len()
        .checked_mul(
            2 * std::mem::size_of::<PairCorrelationPoint>()
                + 3 * std::mem::size_of::<usize>()
                + 3 * std::mem::size_of::<f64>()
                + std::mem::size_of::<bool>(),
        )
        .ok_or(HomogeneousPairCorrelationError::SizeOverflow)?;
    let erl = erl_workspace_bytes(config.simulations, config.radii_um.len())
        .ok_or(HomogeneousPairCorrelationError::SizeOverflow)?;
    plan.checked_mul(2)
        .and_then(|value| value.checked_add(generated))
        .and_then(|value| value.checked_add(matrices))
        .and_then(|value| value.checked_add(curve))
        .and_then(|value| value.checked_add(erl))
        .ok_or(HomogeneousPairCorrelationError::SizeOverflow)
}

pub(crate) fn configuration_digest(config: &HomogeneousPairCorrelationConfig) -> ContentDigest {
    DigestFields::new(b"marklab-homogeneous-pair-correlation-config-v1")
        .floats(&config.radii_um)
        .float(config.bandwidth_um)
        .count(config.simulations)
        .seed(config.seed)
        .float(config.alpha)
        .counts([
            config.limits.maximum_points,
            config.limits.maximum_radii,
            config.limits.maximum_pair_visits,
            config.limits.maximum_csr_draws,
            config.limits.maximum_retained_bytes,
        ])
        .finish()
}

fn dependency(error: impl std::fmt::Display) -> HomogeneousPairCorrelationError {
    HomogeneousPairCorrelationError::Dependency(error.to_string())
}

use crate::result_vocabulary::{
    BoundaryDistanceOwner, DuplicatePointPolicy, PairTraversal, SpatialExecutionMode,
    WindowCoordinateFrame, WindowCoordinateUnit, WindowMembershipPolicy,
};
use std::collections::BTreeSet;

use marklab_project::ContentDigest;

use crate::{
    common::{
        digest::DigestFields,
        finite::{canonical_zero, coordinate_key},
        seeds::{splitmix64, unit_interval, SeedEndpoint},
    },
    data::Pattern,
    edge_corrected::inference::{conditional_csr_envelope, CurveEvaluation},
    geom::window::{ObservationWindow2D, ObservationWindowDescriptor},
    mark_pair_plan::erl_workspace_bytes,
};

use super::{
    geometry::{has_complete_rows, BorderCounts, PairVisitBudget, SpatialGeometryPlan2D},
    types::*,
};

pub fn analyze_classical_spatial_pattern(
    pattern: &Pattern,
    window: &ObservationWindow2D,
    config: &ClassicalSpatialConfig,
) -> Result<ClassicalSpatialResult, ClassicalSpatialError> {
    if !has_complete_rows(pattern) {
        return Err(ClassicalSpatialError::PatternShapeMismatch);
    }
    let retained_estimate = retained_byte_estimate(pattern.len(), window, config)?;
    if retained_estimate > config.limits.maximum_retained_bytes {
        return Err(ClassicalSpatialError::RetainedByteLimitExceeded {
            required: retained_estimate,
            maximum: config.limits.maximum_retained_bytes,
        });
    }
    let observed_plan =
        SpatialGeometryPlan2D::new(&pattern.x_um, &pattern.y_um, window, config.limits)?;
    let null_design = ClassicalNullDesign::conditional_csr(
        pattern,
        config.simulations,
        config.seed,
        config.alpha,
    );
    let configuration = ClassicalConfigurationSummary {
        radius_count: config.radii_um.len(),
        logical_digest: classical_configuration_digest(
            &config.radii_um,
            config.simulations,
            config.seed,
            config.alpha,
            config.limits,
        )
        .to_string(),
        limits: config.limits,
    };
    let mut pair_budget = PairVisitBudget::new(config.limits.maximum_pair_visits);
    let (status, observed_pair_visits, curve, inference, csr_candidate_draws) = if pattern.len() < 2
    {
        (
            ClassicalSpatialStatus::InsufficientPoints,
            0,
            unavailable_curve(&config.radii_um),
            None,
            0,
        )
    } else {
        let evaluate = |plan: &SpatialGeometryPlan2D, pair_budget: &mut PairVisitBudget| {
            let counts = plan.border_counts(&config.radii_um, pair_budget)?;
            make_curve(window.area_um2(), pattern.len(), &config.radii_um, &counts)
        };
        let observed = evaluate(&observed_plan, &mut pair_budget)?;
        let observed_pair_visits = pair_budget.used();
        let result = conditional_csr_envelope(
            window,
            &null_design,
            config.limits,
            SeedEndpoint::ClassicalCsr,
            observed,
            |x, y| {
                let plan = SpatialGeometryPlan2D::new(x, y, window, config.limits)?;
                evaluate(&plan, &mut pair_budget)
            },
            |point, lower, upper| {
                point.inference_eligible = true;
                point.lower_l = Some(lower);
                point.upper_l = Some(upper);
            },
        )?;
        let status = if result.inference.is_some() {
            ClassicalSpatialStatus::Available
        } else {
            ClassicalSpatialStatus::InsufficientInferenceSupport
        };
        (
            status,
            observed_pair_visits,
            result.curve,
            result.inference,
            result.candidate_draws,
        )
    };
    Ok(ClassicalSpatialResult {
        case_id: pattern.meta.case_id.clone(),
        timepoint: pattern.meta.timepoint.clone(),
        status,
        window: window_summary(window.descriptor()),
        geometry: ClassicalGeometrySummary {
            point_count: pattern.len(),
            maximum_radius_um: *config.radii_um.last().expect("validated radii"),
            observed_pair_visits,
            total_pair_visits: pair_budget.used(),
            estimated_storage_bytes: observed_plan.estimated_storage_bytes(),
            logical_digest: observed_plan.logical_digest().to_string(),
            execution_mode: SpatialExecutionMode::Exact,
            duplicate_policy: DuplicatePointPolicy::Reject,
            boundary_distance_owner: BoundaryDistanceOwner::ObservationWindow2d,
            pair_traversal: PairTraversal::ExactStreamingOrderedPairs,
        },
        configuration,
        null_design,
        curve,
        inference,
        csr_candidate_draws,
    })
}

fn make_curve(
    area_um2: f64,
    point_count: usize,
    radii_um: &[f64],
    counts: &BorderCounts,
) -> Result<CurveEvaluation<HomogeneousKlPoint>, ClassicalSpatialError> {
    let mut curve = CurveEvaluation::try_with_capacity(radii_um.len())
        .map_err(|_| ClassicalSpatialError::AllocationFailed)?;
    for (index, radius_um) in radii_um.iter().copied().enumerate() {
        let eligible_centers = counts.eligible_centers[index];
        let ordered_pairs = counts.ordered_pairs[index];
        let mut point = HomogeneousKlPoint {
            eligible_centers,
            ordered_pairs,
            ..unavailable_point(radius_um)
        };
        if eligible_centers > 0 {
            let denominator = point_count
                .checked_mul(eligible_centers)
                .ok_or(ClassicalSpatialError::SizeOverflow)?;
            let k = area_um2 * ordered_pairs as f64 / denominator as f64;
            let l = (k / std::f64::consts::PI).sqrt();
            if !k.is_finite() || !l.is_finite() {
                return Err(ClassicalSpatialError::Geometry {
                    reason: "border K/L produced a non-finite value".into(),
                });
            }
            point.status = KlPointStatus::Available;
            point.k = Some(canonical_zero(k));
            point.l = Some(canonical_zero(l));
        }
        curve.values.push(point.l.unwrap_or(0.0));
        curve.eligible.push(point.l.is_some());
        curve.points.push(point);
    }
    Ok(curve)
}

fn unavailable_curve(radii_um: &[f64]) -> Vec<HomogeneousKlPoint> {
    radii_um.iter().copied().map(unavailable_point).collect()
}

fn unavailable_point(radius_um: f64) -> HomogeneousKlPoint {
    HomogeneousKlPoint {
        radius_um,
        status: KlPointStatus::NoEligibleCenters,
        eligible_centers: 0,
        ordered_pairs: 0,
        k: None,
        l: None,
        theoretical_k: std::f64::consts::PI * radius_um * radius_um,
        theoretical_l: radius_um,
        inference_eligible: false,
        lower_l: None,
        upper_l: None,
    }
}

pub(crate) fn sample_conditional_csr(
    window: &ObservationWindow2D,
    point_count: usize,
    seed: u64,
    draws: &mut usize,
    maximum_draws: usize,
) -> Result<(Vec<f64>, Vec<f64>), ClassicalSpatialError> {
    let [min_x, min_y, max_x, max_y] = window.bounds_um();
    let width = max_x - min_x;
    let height = max_y - min_y;
    if !width.is_finite() || !height.is_finite() || width <= 0.0 || height <= 0.0 {
        return Err(ClassicalSpatialError::Geometry {
            reason: "window bounding box must have positive finite area".into(),
        });
    }
    let mut state = seed;
    let mut x = Vec::new();
    let mut y = Vec::new();
    x.try_reserve_exact(point_count)
        .and_then(|()| y.try_reserve_exact(point_count))
        .map_err(|_| ClassicalSpatialError::AllocationFailed)?;
    let mut unique = BTreeSet::new();
    while x.len() < point_count {
        *draws = draws
            .checked_add(1)
            .ok_or(ClassicalSpatialError::SizeOverflow)?;
        if *draws > maximum_draws {
            return Err(ClassicalSpatialError::CsrDrawLimitExceeded {
                maximum: maximum_draws,
            });
        }
        state = splitmix64(state);
        let x_um = min_x + unit_interval(state) * width;
        state = splitmix64(state);
        let y_um = min_y + unit_interval(state) * height;
        if window.contains(x_um, y_um) && unique.insert(coordinate_key(x_um, y_um)) {
            x.push(x_um);
            y.push(y_um);
        }
    }
    Ok((x, y))
}

fn retained_byte_estimate(
    point_count: usize,
    window: &ObservationWindow2D,
    config: &ClassicalSpatialConfig,
) -> Result<usize, ClassicalSpatialError> {
    let plan = SpatialGeometryPlan2D::storage_bytes_for_len(point_count)
        .ok_or(ClassicalSpatialError::SizeOverflow)?;
    let generated = point_count
        .checked_mul(2)
        .and_then(|value| value.checked_mul(std::mem::size_of::<f64>()))
        .ok_or(ClassicalSpatialError::SizeOverflow)?;
    let coordinate_set_work = point_count
        .checked_mul(std::mem::size_of::<((u64, u64), usize)>())
        .and_then(|value| value.checked_mul(4))
        .ok_or(ClassicalSpatialError::SizeOverflow)?;
    let matrix = config
        .simulations
        .checked_mul(config.radii_um.len())
        .and_then(|value| value.checked_mul(std::mem::size_of::<f64>()))
        .ok_or(ClassicalSpatialError::SizeOverflow)?;
    let curve_work = config
        .radii_um
        .len()
        .checked_mul(12)
        .and_then(|value| value.checked_mul(std::mem::size_of::<usize>()))
        .ok_or(ClassicalSpatialError::SizeOverflow)?;
    let envelope = erl_workspace_bytes(config.simulations, config.radii_um.len())
        .ok_or(ClassicalSpatialError::SizeOverflow)?;
    plan.checked_mul(2)
        .and_then(|value| value.checked_add(window.boundary_storage_bytes()))
        .and_then(|value| value.checked_add(generated))
        .and_then(|value| value.checked_add(coordinate_set_work))
        .and_then(|value| value.checked_add(matrix))
        .and_then(|value| value.checked_add(envelope))
        .and_then(|value| value.checked_add(curve_work))
        .ok_or(ClassicalSpatialError::SizeOverflow)
}

pub(crate) fn window_summary(descriptor: &ObservationWindowDescriptor) -> ClassicalWindowSummary {
    ClassicalWindowSummary {
        coordinate_unit: WindowCoordinateUnit::Micrometre,
        coordinate_frame: WindowCoordinateFrame::ExistingPatternPhysicalXy,
        membership_policy: WindowMembershipPolicy::ClosedWindow,
        area_um2: descriptor.area_um2,
        perimeter_um: descriptor.perimeter_um,
        bounds_um: descriptor.bounds_um,
        component_count: descriptor.component_count,
        hole_count: descriptor.hole_count,
        ring_count: descriptor.ring_count,
        vertex_count: descriptor.vertex_count,
        logical_digest: descriptor.logical_digest.to_string(),
    }
}

pub(super) fn classical_configuration_digest(
    radii_um: &[f64],
    simulations: usize,
    seed: u64,
    alpha: f64,
    limits: ClassicalSpatialLimits,
) -> ContentDigest {
    DigestFields::new(b"marklab-classical-spatial-configuration-v1")
        .count(radii_um.len())
        .floats(radii_um)
        .count(simulations)
        .seed(seed)
        .float(alpha)
        .counts([
            limits.maximum_points,
            limits.maximum_radii,
            limits.maximum_pair_visits,
            limits.maximum_csr_draws,
            limits.maximum_retained_bytes,
        ])
        .finish()
}

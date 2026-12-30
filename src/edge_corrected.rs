//! Callers own seed domains. Preserve summation order and work budgets.

pub(crate) mod document;
pub(crate) mod inference;

use std::collections::BTreeMap;

use inference::{CsrError, CurveEvaluation};

use crate::{
    classical::{has_complete_rows, ClassicalSpatialLimits, SpatialGeometryPlan2D},
    common::finite::canonical_zero,
    cross_pair_correlation::{
        CategoricalCrossPairCorrelationConfig, CategoricalCrossPairCorrelationError,
    },
    isotropic_spatial::edge::IsotropicArcBudget,
    mark_pair_plan::{erl_workspace_bytes, MarkPairPlan},
    marks::DeclaredScalarPatternInput,
    pair_correlation::epanechnikov_weight,
    spatial::{
        IsotropicSpatialError, IsotropicSpatialLimits, TranslationSpatialError,
        TranslationSpatialLimits,
    },
    spatial_config::GeometryLimits,
    translation_spatial::edge::{preflight_overlap_complexity, TranslationOverlapBudget},
    ObservationWindow2D, Pattern,
};

pub(crate) struct PairGeometry {
    left: usize,
    right: usize,
    left_xy: [f64; 2],
    right_xy: [f64; 2],
    distance: f64,
}

pub(crate) trait EdgeWeighting {
    type Error: std::fmt::Display;
    type Limits: GeometryLimits;
    fn check_window(window: &ObservationWindow2D, limits: Self::Limits) -> Result<(), Self::Error>;
    fn point_limit(observed: usize, maximum: usize) -> Self::Error;
    fn storage_limit(required: usize, maximum: usize) -> Self::Error;
    const NAME: &'static str;
    const EVALUATIONS_PER_PAIR: usize;
    const NON_FINITE_KL: &'static str;
    /// Coordinate arrays alive at once, counted by the storage estimate.
    const COORDINATE_COPIES: usize;
    fn scratch_bytes(window: &ObservationWindow2D, limits: Self::Limits) -> Option<usize>;
    fn charge_pair(&mut self) -> Result<(), Self::Error>;
    fn pair(
        &mut self,
        window: &ObservationWindow2D,
        pair: &PairGeometry,
    ) -> Result<[f64; 2], Self::Error>;
    fn measure(values: [f64; 2]) -> f64;
    fn ordered_weight(values: [f64; 2], area: f64) -> f64;
    fn directed_weight(value: f64, area: f64, kernel: f64) -> f64;
    fn overflow() -> Self::Error;
    fn allocation_failed() -> Self::Error;
    fn invalid(reason: String) -> Self::Error;
}

impl EdgeWeighting for IsotropicArcBudget {
    type Error = IsotropicSpatialError;
    type Limits = IsotropicSpatialLimits;
    fn check_window(_: &ObservationWindow2D, _: Self::Limits) -> Result<(), Self::Error> {
        Ok(())
    }
    fn point_limit(observed: usize, maximum: usize) -> Self::Error {
        IsotropicSpatialError::PointLimitExceeded { observed, maximum }
    }
    fn storage_limit(required: usize, maximum: usize) -> Self::Error {
        IsotropicSpatialError::RetainedByteLimitExceeded { required, maximum }
    }
    const NAME: &'static str = "isotropic";
    const EVALUATIONS_PER_PAIR: usize = 2;
    const NON_FINITE_KL: &'static str = "isotropic K/L is non-finite";
    const COORDINATE_COPIES: usize = 7;
    fn scratch_bytes(window: &ObservationWindow2D, _: Self::Limits) -> Option<usize> {
        window
            .translation_segment_count()
            .checked_mul(2)?
            .checked_mul(size_of::<f64>())
    }
    fn charge_pair(&mut self) -> Result<(), Self::Error> {
        self.charge_pair()
    }
    fn pair(
        &mut self,
        window: &ObservationWindow2D,
        pair: &PairGeometry,
    ) -> Result<[f64; 2], Self::Error> {
        Ok([
            self.visible_fraction(
                window,
                pair.left_xy[0],
                pair.left_xy[1],
                pair.distance,
                pair.left,
                pair.right,
            )?,
            self.visible_fraction(
                window,
                pair.right_xy[0],
                pair.right_xy[1],
                pair.distance,
                pair.right,
                pair.left,
            )?,
        ])
    }
    fn measure(values: [f64; 2]) -> f64 {
        values[0] + values[1]
    }
    fn ordered_weight(values: [f64; 2], _area: f64) -> f64 {
        1.0 / values[0] + 1.0 / values[1]
    }
    fn directed_weight(value: f64, _area: f64, kernel: f64) -> f64 {
        kernel / value
    }
    fn overflow() -> Self::Error {
        IsotropicSpatialError::SizeOverflow
    }
    fn allocation_failed() -> Self::Error {
        IsotropicSpatialError::AllocationFailed
    }
    fn invalid(reason: String) -> Self::Error {
        IsotropicSpatialError::InvalidPattern { reason }
    }
}

impl From<CsrError<IsotropicSpatialError>> for IsotropicSpatialError {
    fn from(error: CsrError<Self>) -> Self {
        match error {
            CsrError::Allocation => Self::AllocationFailed,
            CsrError::Simulation(error) => Self::Csr {
                reason: error.to_string(),
            },
            CsrError::Evaluation(error) => error,
            CsrError::Inference(reason) => Self::Inference { reason },
        }
    }
}

impl EdgeWeighting for TranslationOverlapBudget {
    type Error = TranslationSpatialError;
    type Limits = TranslationSpatialLimits;
    fn check_window(window: &ObservationWindow2D, limits: Self::Limits) -> Result<(), Self::Error> {
        preflight_overlap_complexity(window, limits)
    }
    fn point_limit(observed: usize, maximum: usize) -> Self::Error {
        TranslationSpatialError::PointLimitExceeded { observed, maximum }
    }
    fn storage_limit(required: usize, maximum: usize) -> Self::Error {
        TranslationSpatialError::RetainedByteLimitExceeded { required, maximum }
    }
    const NAME: &'static str = "translation";
    const EVALUATIONS_PER_PAIR: usize = 1;
    const NON_FINITE_KL: &'static str = "translation-corrected K/L is non-finite";
    const COORDINATE_COPIES: usize = 5;
    fn scratch_bytes(_: &ObservationWindow2D, limits: Self::Limits) -> Option<usize> {
        limits
            .maximum_overlap_output_vertices
            .checked_mul(size_of::<[f64; 2]>())?
            .checked_mul(3)
    }
    fn charge_pair(&mut self) -> Result<(), Self::Error> {
        self.charge_pair()
    }
    fn pair(
        &mut self,
        window: &ObservationWindow2D,
        pair: &PairGeometry,
    ) -> Result<[f64; 2], Self::Error> {
        Ok([
            self.overlap(
                window,
                pair.right_xy[0] - pair.left_xy[0],
                pair.right_xy[1] - pair.left_xy[1],
                pair.left,
                pair.right,
            )?,
            0.0,
        ])
    }
    fn measure(values: [f64; 2]) -> f64 {
        values[0]
    }
    fn ordered_weight(values: [f64; 2], area: f64) -> f64 {
        2.0 * area / values[0]
    }
    fn directed_weight(value: f64, area: f64, kernel: f64) -> f64 {
        kernel * area / value
    }
    fn overflow() -> Self::Error {
        TranslationSpatialError::SizeOverflow
    }
    fn allocation_failed() -> Self::Error {
        TranslationSpatialError::AllocationFailed
    }
    fn invalid(reason: String) -> Self::Error {
        TranslationSpatialError::InvalidPattern { reason }
    }
}

impl From<CsrError<TranslationSpatialError>> for TranslationSpatialError {
    fn from(error: CsrError<Self>) -> Self {
        match error {
            CsrError::Allocation => Self::AllocationFailed,
            CsrError::Simulation(error) => Self::Csr {
                reason: error.to_string(),
            },
            CsrError::Evaluation(error) => error,
            CsrError::Inference(reason) => Self::Inference { reason },
        }
    }
}

pub(crate) struct PreparedGeometry {
    pub(crate) limits: ClassicalSpatialLimits,
    pub(crate) estimated_storage_bytes: usize,
    pub(crate) logical_digest: String,
}

/// `P` is the curve point type that the storage estimate counts. Translation must bound polygon
/// overlap work before the estimator budgets storage.
pub(crate) fn prepare_geometry<C: EdgeWeighting, P>(
    pattern: &Pattern,
    window: &ObservationWindow2D,
    limits: C::Limits,
    radii: usize,
    simulations: usize,
) -> Result<PreparedGeometry, C::Error> {
    let points = pattern.len();
    if !has_complete_rows(pattern) {
        return Err(C::invalid(
            "coordinate and validity arrays must match complete rows".into(),
        ));
    }
    let classical = limits.geometry_limits();
    if points > classical.maximum_points {
        return Err(C::point_limit(points, classical.maximum_points));
    }
    C::check_window(window, limits)?;
    let estimated_storage_bytes =
        retained_bytes::<C, P>(points, window, limits, radii, simulations)
            .ok_or_else(C::overflow)?;
    if estimated_storage_bytes > classical.maximum_retained_bytes {
        return Err(C::storage_limit(
            estimated_storage_bytes,
            classical.maximum_retained_bytes,
        ));
    }
    let limits = classical
        .checked()
        .map_err(|error| C::invalid(error.to_string()))?;
    let plan = SpatialGeometryPlan2D::new(&pattern.x_um, &pattern.y_um, window, limits)
        .map_err(|error| C::invalid(error.to_string()))?;
    Ok(PreparedGeometry {
        limits,
        estimated_storage_bytes,
        logical_digest: plan.logical_digest().to_string(),
    })
}

/// Coordinates, window, curves and envelope workspace alive during one analysis.
fn retained_bytes<C: EdgeWeighting, P>(
    points: usize,
    window: &ObservationWindow2D,
    limits: C::Limits,
    radii: usize,
    simulations: usize,
) -> Option<usize> {
    let coordinates = points
        .checked_mul(size_of::<[f64; 2]>())?
        .checked_mul(C::COORDINATE_COPIES)?;
    let boundary = window
        .descriptor()
        .vertex_count
        .checked_mul(size_of::<[f64; 2]>())?
        .checked_mul(3)?
        .checked_add(window.boundary_storage_bytes())?;
    let curves = radii.checked_mul(size_of::<P>())?.checked_mul(5)?;
    let simulated = simulations
        .checked_mul(radii)?
        .checked_mul(size_of::<f64>())?;
    coordinates
        .checked_add(boundary)?
        .checked_add(curves)?
        .checked_add(simulated)?
        .checked_add(erl_workspace_bytes(simulations, radii)?)?
        .checked_add(C::scratch_bytes(window, limits)?)
}

pub(crate) struct CorrectedRadius {
    pub(crate) radius_um: f64,
    pub(crate) ordered_pairs: usize,
    pub(crate) evaluations: usize,
    pub(crate) measure_sum: f64,
    pub(crate) weighted_sum: f64,
    /// K, or g when a kernel bandwidth is set. Absent with fewer than two points.
    pub(crate) statistic: Option<f64>,
    /// The value the envelope tests: L for K, g itself for g.
    pub(crate) tested: Option<f64>,
}

/// Estimate K/L, or g when `bandwidth` is set, for a pattern of at least two points.
pub(crate) fn evaluate_curve<C: EdgeWeighting, P>(
    x: &[f64],
    y: &[f64],
    window: &ObservationWindow2D,
    radii: &[f64],
    bandwidth: Option<f64>,
    correction: &mut C,
    make_point: impl Fn(CorrectedRadius) -> P,
) -> Result<CurveEvaluation<P>, C::Error> {
    let work = estimate_curve(x, y, window, radii, bandwidth, correction)?;
    let ordered_point_pairs = x
        .len()
        .checked_mul(x.len().saturating_sub(1))
        .ok_or_else(C::overflow)? as f64;
    let mut curve =
        CurveEvaluation::try_with_capacity(radii.len()).map_err(|_| C::allocation_failed())?;
    for (index, radius_um) in radii.iter().copied().enumerate() {
        let scaled = window.area_um2() * work.weighted_sums[index];
        let (statistic, tested) = if bandwidth.is_some() {
            let g =
                canonical_zero(scaled / (std::f64::consts::TAU * radius_um * ordered_point_pairs));
            (g, g)
        } else {
            let k = canonical_zero(scaled / ordered_point_pairs);
            (k, (k / std::f64::consts::PI).sqrt())
        };
        if !statistic.is_finite() || !tested.is_finite() {
            return Err(C::invalid(if bandwidth.is_some() {
                format!("{} pair-correlation normalization is non-finite", C::NAME)
            } else {
                C::NON_FINITE_KL.into()
            }));
        }
        curve.points.push(make_point(CorrectedRadius {
            radius_um,
            ordered_pairs: work.pair_counts[index]
                .checked_mul(2 / C::EVALUATIONS_PER_PAIR)
                .ok_or_else(C::overflow)?,
            evaluations: work.evaluations[index],
            measure_sum: canonical_zero(work.measure_sums[index]),
            weighted_sum: canonical_zero(work.weighted_sums[index]),
            statistic: Some(statistic),
            tested: Some(tested),
        }));
        curve.values.push(tested);
        curve.eligible.push(true);
    }
    Ok(curve)
}

pub(crate) fn unavailable_curve<P>(
    radii: &[f64],
    make_point: impl Fn(CorrectedRadius) -> P,
) -> Vec<P> {
    radii
        .iter()
        .map(|&radius_um| {
            make_point(CorrectedRadius {
                radius_um,
                ordered_pairs: 0,
                evaluations: 0,
                measure_sum: 0.0,
                weighted_sum: 0.0,
                statistic: None,
                tested: None,
            })
        })
        .collect()
}

struct CurveWork {
    /// Directed counts for isotropic correction, unordered counts for translation.
    pair_counts: Vec<usize>,
    evaluations: Vec<usize>,
    measure_sums: Vec<f64>,
    weighted_sums: Vec<f64>,
}

/// K/L bins each pair at its first eligible radius.
fn estimate_curve<C: EdgeWeighting>(
    x: &[f64],
    y: &[f64],
    window: &ObservationWindow2D,
    radii: &[f64],
    bandwidth: Option<f64>,
    correction: &mut C,
) -> Result<CurveWork, C::Error> {
    let mut work = CurveWork {
        pair_counts: vec![0; radii.len()],
        evaluations: vec![0; radii.len()],
        measure_sums: vec![0.0; radii.len()],
        weighted_sums: vec![0.0; radii.len()],
    };
    let maximum_radius = *radii.last().expect("validated radii");
    for left in 0..x.len() {
        for right in (left + 1)..x.len() {
            correction.charge_pair()?;
            let distance = (x[right] - x[left]).hypot(y[right] - y[left]);
            let (start, end) = if let Some(width) = bandwidth {
                if distance >= maximum_radius + width {
                    continue;
                }
                (
                    radii.partition_point(|r| *r <= distance - width),
                    radii.partition_point(|r| *r < distance + width),
                )
            } else {
                if distance > maximum_radius {
                    continue;
                }
                let start = radii.partition_point(|r| *r < distance);
                (start, (start + 1).min(radii.len()))
            };
            if start == end {
                continue;
            }
            let values = correction.pair(
                window,
                &PairGeometry {
                    left,
                    right,
                    left_xy: [x[left], y[left]],
                    right_xy: [x[right], y[right]],
                    distance,
                },
            )?;
            let measure = C::measure(values);
            let weight = C::ordered_weight(values, window.area_um2());
            if bandwidth.is_some() && C::EVALUATIONS_PER_PAIR == 1 && !weight.is_finite() {
                return Err(C::invalid("translation pair weight is non-finite".into()));
            }
            for (index, radius) in radii.iter().enumerate().take(end).skip(start) {
                work.pair_counts[index] = work.pair_counts[index]
                    .checked_add(C::EVALUATIONS_PER_PAIR)
                    .ok_or_else(C::overflow)?;
                work.evaluations[index] = work.evaluations[index]
                    .checked_add(C::EVALUATIONS_PER_PAIR)
                    .ok_or_else(C::overflow)?;
                work.measure_sums[index] += measure;
                work.weighted_sums[index] += match bandwidth {
                    Some(width) => {
                        epanechnikov_weight(*radius, distance, width)
                            .expect("strict compact support")
                            * weight
                    }
                    None => weight,
                };
                if !work.measure_sums[index].is_finite() || !work.weighted_sums[index].is_finite() {
                    let quantity = if bandwidth.is_some() {
                        "pair-correlation"
                    } else {
                        "pair"
                    };
                    return Err(C::invalid(format!(
                        "{} {quantity} accumulation is non-finite",
                        C::NAME
                    )));
                }
            }
        }
    }
    if bandwidth.is_none() {
        for values in [&mut work.pair_counts, &mut work.evaluations] {
            for index in 1..values.len() {
                values[index] = values[index]
                    .checked_add(values[index - 1])
                    .ok_or_else(C::overflow)?;
            }
        }
        for values in [&mut work.measure_sums, &mut work.weighted_sums] {
            for index in 1..values.len() {
                values[index] += values[index - 1];
                if !values[index].is_finite() {
                    return Err(C::invalid(format!(
                        "{} cumulative sum is non-finite",
                        C::NAME
                    )));
                }
            }
        }
    }
    Ok(work)
}

pub(crate) fn cache_corrections<C: EdgeWeighting>(
    input: &DeclaredScalarPatternInput<'_>,
    window: &ObservationWindow2D,
    config: &CategoricalCrossPairCorrelationConfig,
    plan: &MarkPairPlan,
    correction: &mut C,
) -> Result<BTreeMap<(usize, usize), f64>, C::Error> {
    let pattern = input.pattern();
    let mut cache = BTreeMap::new();
    for pair in &plan.pairs {
        if pair.source >= pair.target {
            continue;
        }
        correction.charge_pair()?;
        let start = config
            .radii_um()
            .partition_point(|radius| *radius <= pair.distance_um - config.bandwidth_um());
        let end = config
            .radii_um()
            .partition_point(|radius| *radius < pair.distance_um + config.bandwidth_um());
        if start == end {
            continue;
        }
        let values = correction.pair(
            window,
            &PairGeometry {
                left: pair.source,
                right: pair.target,
                left_xy: [pattern.x_um[pair.source], pattern.y_um[pair.source]],
                right_xy: [pattern.x_um[pair.target], pattern.y_um[pair.target]],
                distance: pair.distance_um,
            },
        )?;
        cache.insert((pair.source, pair.target), values[0]);
        if C::EVALUATIONS_PER_PAIR == 2 {
            cache.insert((pair.target, pair.source), values[1]);
        }
    }
    Ok(cache)
}

pub(crate) struct CrossWork {
    pub(crate) counts: Vec<usize>,
    pub(crate) measure_sums: Vec<f64>,
    pub(crate) weighted_sums: Vec<f64>,
    /// Weights of the same pairs under a unit kernel.
    pub(crate) unit_sums: Vec<f64>,
}

pub(crate) fn estimate_cross<C: EdgeWeighting>(
    codes: &[u32],
    levels: (u32, u32),
    area: f64,
    plan: &MarkPairPlan,
    cache: &BTreeMap<(usize, usize), f64>,
    config: &CategoricalCrossPairCorrelationConfig,
) -> Result<CrossWork, CategoricalCrossPairCorrelationError> {
    let mut work = CrossWork {
        counts: vec![0; config.radii_um().len()],
        measure_sums: vec![0.0; config.radii_um().len()],
        weighted_sums: vec![0.0; config.radii_um().len()],
        unit_sums: vec![0.0; config.radii_um().len()],
    };
    for pair in &plan.pairs {
        if codes[pair.source] != levels.0 || codes[pair.target] != levels.1 {
            continue;
        }
        let key = if C::EVALUATIONS_PER_PAIR == 2 {
            (pair.source, pair.target)
        } else {
            (pair.source.min(pair.target), pair.source.max(pair.target))
        };
        let Some(value) = cache.get(&key).copied() else {
            continue;
        };
        let start = config
            .radii_um()
            .partition_point(|radius| *radius <= pair.distance_um - config.bandwidth_um());
        let end = config
            .radii_um()
            .partition_point(|radius| *radius < pair.distance_um + config.bandwidth_um());
        for index in start..end {
            let kernel = epanechnikov_weight(
                config.radii_um()[index],
                pair.distance_um,
                config.bandwidth_um(),
            )
            .expect("strict compact support");
            work.counts[index] = work.counts[index]
                .checked_add(1)
                .ok_or(CategoricalCrossPairCorrelationError::SizeOverflow)?;
            work.measure_sums[index] += value;
            work.weighted_sums[index] += C::directed_weight(value, area, kernel);
            work.unit_sums[index] += C::directed_weight(value, area, 1.0);
            if C::EVALUATIONS_PER_PAIR == 2
                && (!work.measure_sums[index].is_finite() || !work.weighted_sums[index].is_finite())
            {
                return Err(CategoricalCrossPairCorrelationError::Dependency(format!(
                    "{} cross-g accumulation is non-finite",
                    C::NAME
                )));
            }
        }
    }
    Ok(work)
}

use crate::result_vocabulary::{EdgeCorrection, MarkNullModel, MarkPermutationUnit};
use marklab_project::ContentDigest;

use crate::common::{digest::DigestFields, finite::canonical_zero, level_code};

use crate::{
    classical::window_summary,
    edge_corrected::{cache_corrections, estimate_cross, EdgeWeighting},
    mark_pair_plan::{build_mark_pair_plan, erl_workspace_bytes, MarkPairPlan},
    marks::{DeclaredScalarPatternInput, MarkTable, ScalarMarkId},
    pair_correlation::{epanechnikov_error, epanechnikov_weight},
    permutation::{envelopes::CurveEvaluation, labels::RandomLabeling},
    scalar_mark::COMPARTMENT_MARK_ID,
    spatial::{PairCorrelationKernel, PairCorrelationPointStatus},
    MeasurementStatus, ObservationWindow2D,
};

use super::types::*;

pub fn categorical_cross_pair_correlation(
    input: &DeclaredScalarPatternInput<'_>,
    window: &ObservationWindow2D,
    config: &CategoricalCrossPairCorrelationConfig,
) -> Result<CategoricalCrossPairCorrelationResult, CategoricalCrossPairCorrelationError> {
    let pairs = CrossPairs::prepare(input, window, config)?;
    let retained = retained_bytes(pairs.codes.len(), pairs.plan.retained_bytes, config)?;
    let fit = pairs.infer(
        retained,
        config.limits.maximum_retained_bytes,
        |codes| evaluate_border(&pairs, codes),
        |point, lower, upper| {
            point.inference_eligible = true;
            point.lower_cross_g = Some(lower);
            point.upper_cross_g = Some(upper);
        },
    )?;
    Ok(CategoricalCrossPairCorrelationResult {
        mark_id: pairs.mark_id.as_str().into(),
        measurement_status: fit.measurement_status,
        coordinate_frame_id: input.coordinate_frame_id().as_str().into(),
        window: window_summary(window.descriptor()),
        source_level: config.source_level.clone(),
        target_level: config.target_level.clone(),
        source_count: pairs.source_count,
        target_count: pairs.target_count,
        kernel: PairCorrelationKernel::Epanechnikov,
        bandwidth_um: config.bandwidth_um,
        edge_correction: EdgeCorrection::StandardBorderRadiusPlusBandwidth,
        geometry_digest: pairs.plan.geometry.logical_digest().to_string(),
        pair_plan_digest: pairs.plan.digest.to_string(),
        directed_pair_count: pairs.plan.pairs.len(),
        estimated_storage_bytes: fit.estimated_storage_bytes,
        configuration_digest: configuration_digest(config).to_string(),
        curve: fit.curve,
        inference: fit.inference,
    })
}

pub(super) struct CrossPairs<'a> {
    input: &'a DeclaredScalarPatternInput<'a>,
    window: &'a ObservationWindow2D,
    config: &'a CategoricalCrossPairCorrelationConfig,
    table: &'a MarkTable,
    pub(super) mark_id: ScalarMarkId,
    codes: &'a [u32],
    source_code: u32,
    target_code: u32,
    pub(super) source_count: usize,
    pub(super) target_count: usize,
    pub(super) plan: MarkPairPlan,
    permutation_pair_evaluations: usize,
}

pub(super) struct Fit<P> {
    pub(super) curve: Vec<P>,
    pub(super) inference: CategoricalCrossPairCorrelationInference,
    pub(super) estimated_storage_bytes: usize,
    pub(super) measurement_status: MeasurementStatus,
}

pub(super) struct CorrectedPoint {
    pub(super) radius_um: f64,
    pub(super) status: PairCorrelationPointStatus,
    pub(super) count: usize,
    pub(super) measure_sum: f64,
    pub(super) weighted_sum: f64,
    pub(super) cross_g: f64,
}

impl<'a> CrossPairs<'a> {
    pub(super) fn prepare(
        input: &'a DeclaredScalarPatternInput<'a>,
        window: &'a ObservationWindow2D,
        config: &'a CategoricalCrossPairCorrelationConfig,
    ) -> Result<Self, CategoricalCrossPairCorrelationError> {
        let frame = window
            .coordinate_frame_id()
            .ok_or(CategoricalCrossPairCorrelationError::CoordinateFrameMismatch)?;
        if frame != input.coordinate_frame_id() {
            return Err(CategoricalCrossPairCorrelationError::CoordinateFrameMismatch);
        }
        let mark_id = ScalarMarkId::new(COMPARTMENT_MARK_ID).map_err(dependency)?;
        let table = input
            .mark_table()
            .ok_or(CategoricalCrossPairCorrelationError::MissingCategoricalMark)?;
        let codes = table
            .categorical_values(&mark_id)
            .ok_or(CategoricalCrossPairCorrelationError::MissingCategoricalMark)?;
        let levels = table
            .categorical_levels(&mark_id)
            .ok_or(CategoricalCrossPairCorrelationError::MissingCategoricalMark)?;
        let source_code = resolve(levels, &config.source_level)?;
        let target_code = resolve(levels, &config.target_level)?;
        let source_count = codes.iter().filter(|code| **code == source_code).count();
        let target_count = codes.iter().filter(|code| **code == target_code).count();
        if source_count == 0 || target_count == 0 {
            return Err(CategoricalCrossPairCorrelationError::MissingLevel(
                if source_count == 0 {
                    config.source_level.clone()
                } else {
                    config.target_level.clone()
                },
            ));
        }
        let support_radius = config.radii_um[config.radii_um.len() - 1] + config.bandwidth_um;
        let plan = build_mark_pair_plan(input, window, &[support_radius], config.limits)
            .map_err(|error| dependency(format!("{error:?}")))?;
        let permutation_pair_evaluations = plan
            .pairs
            .len()
            .checked_mul(config.permutations)
            .ok_or(CategoricalCrossPairCorrelationError::SizeOverflow)?;
        if permutation_pair_evaluations > config.limits.maximum_permutation_pair_evaluations {
            return Err(CategoricalCrossPairCorrelationError::ResourceLimitExceeded);
        }
        Ok(Self {
            input,
            window,
            config,
            table,
            mark_id,
            codes,
            source_code,
            target_code,
            source_count,
            target_count,
            plan,
            permutation_pair_evaluations,
        })
    }

    fn kernel_error(&self) -> f64 {
        let pattern = self.input.pattern();
        let largest_coordinate = pattern
            .x_um
            .iter()
            .chain(&pattern.y_um)
            .fold(0.0_f64, |largest, value| largest.max(value.abs()));
        let largest_radius = self.config.radii_um[self.config.radii_um.len() - 1];
        epanechnikov_error(largest_radius, largest_coordinate, self.config.bandwidth_um)
    }

    fn infer<P>(
        &self,
        estimated_storage_bytes: usize,
        maximum_retained_bytes: usize,
        evaluate: impl Fn(&[u32]) -> Result<CurveEvaluation<P>, CategoricalCrossPairCorrelationError>,
        attach_bounds: impl Fn(&mut P, f64, f64),
    ) -> Result<Fit<P>, CategoricalCrossPairCorrelationError> {
        if estimated_storage_bytes > maximum_retained_bytes {
            return Err(
                CategoricalCrossPairCorrelationError::RetainedByteLimitExceeded {
                    required: estimated_storage_bytes,
                    maximum: maximum_retained_bytes,
                },
            );
        }
        let config = self.config;
        let (curve, summary) = RandomLabeling {
            permutations: config.permutations,
            seed: config.seed,
            alpha: config.alpha,
        }
        .infer(
            self.codes,
            evaluate,
            |point, lower, upper| {
                attach_bounds(point, canonical_zero(lower), canonical_zero(upper))
            },
            || CategoricalCrossPairCorrelationError::AllocationFailed,
            CategoricalCrossPairCorrelationError::Dependency,
        )?;
        Ok(Fit {
            curve,
            measurement_status: self
                .table
                .measurement_status(&self.mark_id)
                .ok_or(CategoricalCrossPairCorrelationError::MissingCategoricalMark)?,
            estimated_storage_bytes,
            inference: CategoricalCrossPairCorrelationInference {
                null_model: MarkNullModel::RandomLabeling,
                permutation_unit: MarkPermutationUnit::CompleteCategoricalRow,
                p_global: summary.as_ref().map(|s| canonical_zero(s.p_global)),
                erl_depth: summary.as_ref().map(|s| canonical_zero(s.erl_depth)),
                critical_depth: summary.as_ref().map(|s| canonical_zero(s.critical_depth)),
                eligible_radius_count: summary.map_or(0, |s| s.eligible_radius_count),
                permutations_completed: config.permutations,
                seed: config.seed,
                alpha: config.alpha,
                permutation_pair_evaluations: self.permutation_pair_evaluations,
            },
        })
    }

    pub(super) fn corrected<C: EdgeWeighting, P>(
        &self,
        budget: &mut C,
        maximum_retained_bytes: usize,
        make_point: impl Fn(CorrectedPoint) -> P,
        attach_bounds: impl Fn(&mut P, f64, f64),
    ) -> Result<Fit<P>, CategoricalCrossPairCorrelationError> {
        let config = self.config;
        let cache = cache_corrections(self.input, self.window, config, &self.plan, budget)
            .map_err(dependency)?;
        let retained = corrected_retained_bytes(
            self.codes.len(),
            self.plan.retained_bytes,
            cache.len(),
            config,
        )?;
        let area = self.window.area_um2();
        let kernel_error = self.kernel_error();
        self.infer(
            retained,
            maximum_retained_bytes,
            |codes| {
                let work = estimate_cross::<C>(
                    codes,
                    (self.source_code, self.target_code),
                    area,
                    &self.plan,
                    &cache,
                    config,
                )?;
                let mut curve = CurveEvaluation::try_with_capacity(config.radii_um.len())
                    .map_err(|_| CategoricalCrossPairCorrelationError::AllocationFailed)?;
                // Both levels are present by construction and shuffling preserves their counts.
                for (index, &radius_um) in config.radii_um.iter().enumerate() {
                    let count = work.counts[index];
                    let normalization = std::f64::consts::TAU
                        * radius_um
                        * self.source_count as f64
                        * self.target_count as f64;
                    let cross_g = area * work.weighted_sums[index] / normalization;
                    if !cross_g.is_finite() {
                        return Err(dependency(format!(
                            "{} cross-g normalization is non-finite",
                            C::NAME
                        )));
                    }
                    curve.values.push(cross_g);
                    curve.eligible.push(true);
                    // The edge weights are the same in every relabeling. Kernel weights round
                    // before they multiply them, and each addition rounds a partial sum.
                    curve.rounding.push(
                        area * kernel_error * work.unit_sums[index] / normalization
                            + (count as f64 + 8.0) * f64::EPSILON * cross_g,
                    );
                    curve.points.push(make_point(CorrectedPoint {
                        radius_um,
                        status: if count > 0 {
                            PairCorrelationPointStatus::Available
                        } else {
                            PairCorrelationPointStatus::NoPairsInKernelSupport
                        },
                        count,
                        measure_sum: canonical_zero(work.measure_sums[index]),
                        weighted_sum: canonical_zero(work.weighted_sums[index]),
                        cross_g: canonical_zero(cross_g),
                    }));
                }
                Ok(curve)
            },
            attach_bounds,
        )
    }
}

fn evaluate_border(
    comparison: &CrossPairs<'_>,
    codes: &[u32],
) -> Result<
    CurveEvaluation<CategoricalCrossPairCorrelationPoint>,
    CategoricalCrossPairCorrelationError,
> {
    let config = comparison.config;
    let plan = &comparison.plan;
    let area_um2 = comparison.window.area_um2();
    let mut centers = zeroed_vec::<usize>(config.radii_um.len())?;
    let mut pairs = zeroed_vec::<usize>(config.radii_um.len())?;
    let mut sums = zeroed_vec::<f64>(config.radii_um.len())?;
    let mut compensation = zeroed_vec::<f64>(config.radii_um.len())?;
    for (row, code) in codes.iter().copied().enumerate() {
        if code == comparison.source_code {
            let end = config.radii_um.partition_point(|radius| {
                *radius + config.bandwidth_um <= plan.geometry.boundary_distances()[row]
            });
            for value in &mut centers[..end] {
                *value = value
                    .checked_add(1)
                    .ok_or(CategoricalCrossPairCorrelationError::SizeOverflow)?;
            }
        }
    }
    for pair in &plan.pairs {
        if codes[pair.source] != comparison.source_code
            || codes[pair.target] != comparison.target_code
        {
            continue;
        }
        let lower = pair.distance_um - config.bandwidth_um;
        let upper = pair.distance_um + config.bandwidth_um;
        let start = config.radii_um.partition_point(|radius| *radius <= lower);
        let end = config.radii_um.partition_point(|radius| *radius < upper);
        for index in start..end {
            let radius = config.radii_um[index];
            if radius + config.bandwidth_um <= plan.geometry.boundary_distances()[pair.source] {
                if let Some(weight) =
                    epanechnikov_weight(radius, pair.distance_um, config.bandwidth_um)
                {
                    pairs[index] = pairs[index]
                        .checked_add(1)
                        .ok_or(CategoricalCrossPairCorrelationError::SizeOverflow)?;
                    let corrected = weight - compensation[index];
                    let next = sums[index] + corrected;
                    compensation[index] = (next - sums[index]) - corrected;
                    sums[index] = next;
                    if !sums[index].is_finite() {
                        return Err(CategoricalCrossPairCorrelationError::Dependency(
                            "cross-g kernel accumulation is non-finite".into(),
                        ));
                    }
                }
            }
        }
    }
    let kernel_error = comparison.kernel_error();
    let mut curve = CurveEvaluation::try_with_capacity(config.radii_um.len())
        .map_err(|_| CategoricalCrossPairCorrelationError::AllocationFailed)?;
    for index in 0..config.radii_um.len() {
        let status = if centers[index] == 0 {
            PairCorrelationPointStatus::NoEligibleCenters
        } else if pairs[index] == 0 {
            PairCorrelationPointStatus::NoPairsInKernelSupport
        } else {
            PairCorrelationPointStatus::Available
        };
        let normalization = 2.0
            * std::f64::consts::PI
            * config.radii_um[index]
            * centers[index] as f64
            * comparison.target_count as f64;
        let cross_g = (centers[index] > 0 && comparison.target_count > 0)
            .then(|| area_um2 * sums[index] / normalization);
        if cross_g.is_some_and(|value| !value.is_finite()) {
            return Err(CategoricalCrossPairCorrelationError::Dependency(
                "cross-g normalization is non-finite".into(),
            ));
        }
        curve.values.push(cross_g.unwrap_or(0.0));
        curve.rounding.push(cross_g.map_or(0.0, |value| {
            area_um2 * kernel_error * pairs[index] as f64 / normalization
                + 4.0 * f64::EPSILON * value
        }));
        curve.eligible.push(cross_g.is_some());
        curve.points.push(CategoricalCrossPairCorrelationPoint {
            radius_um: config.radii_um[index],
            status,
            eligible_source_centers: centers[index],
            directed_source_target_pairs_in_support: pairs[index],
            kernel_weight_sum: canonical_zero(sums[index]),
            cross_g: cross_g.map(canonical_zero),
            theoretical_cross_g: 1.0,
            inference_eligible: false,
            lower_cross_g: None,
            upper_cross_g: None,
        });
    }
    Ok(curve)
}

fn corrected_retained_bytes(
    rows: usize,
    plan_bytes: usize,
    entries: usize,
    base: &CategoricalCrossPairCorrelationConfig,
) -> Result<usize, CategoricalCrossPairCorrelationError> {
    let matrices = base
        .permutations
        .checked_mul(base.radii_um.len())
        .and_then(|value| value.checked_mul(std::mem::size_of::<f64>()))
        .ok_or(CategoricalCrossPairCorrelationError::SizeOverflow)?;
    let row_bytes = rows
        .checked_mul(4 * std::mem::size_of::<usize>())
        .ok_or(CategoricalCrossPairCorrelationError::SizeOverflow)?;
    let cache_bytes = entries
        .checked_mul(std::mem::size_of::<((usize, usize), f64)>())
        .and_then(|value| value.checked_mul(3))
        .ok_or(CategoricalCrossPairCorrelationError::SizeOverflow)?;
    let erl = erl_workspace_bytes(base.permutations, base.radii_um.len())
        .ok_or(CategoricalCrossPairCorrelationError::SizeOverflow)?;
    plan_bytes
        .checked_add(matrices)
        .and_then(|value| value.checked_add(row_bytes))
        .and_then(|value| value.checked_add(cache_bytes))
        .and_then(|value| value.checked_add(erl))
        .ok_or(CategoricalCrossPairCorrelationError::SizeOverflow)
}

fn retained_bytes(
    rows: usize,
    plan_bytes: usize,
    config: &CategoricalCrossPairCorrelationConfig,
) -> Result<usize, CategoricalCrossPairCorrelationError> {
    let matrix_values = config
        .permutations
        .checked_mul(config.radii_um.len())
        .and_then(|value| value.checked_mul(std::mem::size_of::<f64>()))
        .ok_or(CategoricalCrossPairCorrelationError::SizeOverflow)?;
    let matrix_descriptors = config
        .permutations
        .checked_mul(std::mem::size_of::<Vec<f64>>())
        .ok_or(CategoricalCrossPairCorrelationError::SizeOverflow)?;
    let permutation_work = rows
        .checked_mul(
            3 * std::mem::size_of::<usize>()
                + std::mem::size_of::<u32>()
                + std::mem::size_of::<bool>(),
        )
        .ok_or(CategoricalCrossPairCorrelationError::SizeOverflow)?;
    let radius_work = config
        .radii_um
        .len()
        .checked_mul(
            2 * std::mem::size_of::<CategoricalCrossPairCorrelationPoint>()
                + 5 * std::mem::size_of::<usize>()
                + 5 * std::mem::size_of::<f64>()
                + 2 * std::mem::size_of::<bool>(),
        )
        .ok_or(CategoricalCrossPairCorrelationError::SizeOverflow)?;
    let work = permutation_work
        .checked_add(radius_work)
        .and_then(|value| {
            value.checked_add(std::mem::size_of::<Vec<CategoricalCrossPairCorrelationPoint>>())
        })
        .ok_or(CategoricalCrossPairCorrelationError::SizeOverflow)?;
    let erl = erl_workspace_bytes(config.permutations, config.radii_um.len())
        .ok_or(CategoricalCrossPairCorrelationError::SizeOverflow)?;
    plan_bytes
        .checked_add(matrix_values)
        .and_then(|value| value.checked_add(matrix_descriptors))
        .and_then(|value| value.checked_add(work))
        .and_then(|value| value.checked_add(erl))
        .ok_or(CategoricalCrossPairCorrelationError::SizeOverflow)
}

pub(crate) fn configuration_digest(
    config: &CategoricalCrossPairCorrelationConfig,
) -> ContentDigest {
    DigestFields::new(b"marklab-categorical-cross-g-config-v1")
        .floats(&config.radii_um)
        .float(config.bandwidth_um)
        .bytes(config.source_level.as_bytes())
        .bytes(config.target_level.as_bytes())
        .count(config.permutations)
        .seed(config.seed)
        .float(config.alpha)
        .counts([
            config.limits.maximum_points,
            config.limits.maximum_radii,
            config.limits.maximum_directed_pairs,
            config.limits.maximum_permutation_pair_evaluations,
            config.limits.maximum_retained_bytes,
        ])
        .finish()
}

fn zeroed_vec<T: Default + Clone>(
    length: usize,
) -> Result<Vec<T>, CategoricalCrossPairCorrelationError> {
    crate::common::alloc::try_filled(length, T::default())
        .map_err(|_| CategoricalCrossPairCorrelationError::AllocationFailed)
}

fn resolve(
    levels: &[String],
    requested: &str,
) -> Result<u32, CategoricalCrossPairCorrelationError> {
    level_code(levels, requested)
        .ok_or_else(|| CategoricalCrossPairCorrelationError::MissingLevel(requested.into()))
}

pub(super) fn dependency(error: impl std::fmt::Display) -> CategoricalCrossPairCorrelationError {
    CategoricalCrossPairCorrelationError::Dependency(error.to_string())
}

use marklab_project::ContentDigest;

use crate::{
    classical::SpatialGeometryPlan2D,
    common::digest::DigestFields,
    marks::{
        CategoricalPairError, CategoricalPairLimits, ContinuousMarkCorrelationError,
        ContinuousMarkCorrelationLimits, DeclaredScalarPatternInput, MarkWeightedKError,
        MarkWeightedKLimits, ProbabilityPairError, ProbabilityPairLimits,
    },
    spatial::{ClassicalSpatialError, ClassicalSpatialLimits},
    ObservationWindow2D, Pattern,
};

#[derive(Clone, Copy)]
pub(crate) struct DirectedPair {
    pub(crate) source: usize,
    pub(crate) target: usize,
    pub(crate) distance_um: f64,
}

pub(crate) struct MarkPairPlan {
    pub(crate) geometry: SpatialGeometryPlan2D,
    pub(crate) pairs: Vec<DirectedPair>,
    pub(crate) digest: ContentDigest,
    pub(crate) retained_bytes: usize,
}

#[derive(Debug)]
pub(crate) enum MarkPairPlanError {
    DirectedPairLimitExceeded { maximum: usize },
    PermutationPairLimitExceeded { required: usize, maximum: usize },
    RetainedByteLimitExceeded { required: usize, maximum: usize },
    AllocationFailed,
    SizeOverflow,
    Dependency(String),
}

macro_rules! pair_plan_errors {
    ($($error:ident),+) => {$(
        impl From<MarkPairPlanError> for $error {
            fn from(error: MarkPairPlanError) -> Self {
                match error {
                    MarkPairPlanError::DirectedPairLimitExceeded { maximum } =>
                        Self::DirectedPairLimitExceeded { maximum },
                    MarkPairPlanError::PermutationPairLimitExceeded { required, maximum } =>
                        Self::PermutationPairLimitExceeded { required, maximum },
                    MarkPairPlanError::RetainedByteLimitExceeded { required, maximum } =>
                        Self::RetainedByteLimitExceeded { required, maximum },
                    MarkPairPlanError::AllocationFailed => Self::AllocationFailed,
                    MarkPairPlanError::SizeOverflow => Self::SizeOverflow,
                    MarkPairPlanError::Dependency(reason) => Self::Dependency { reason },
                }
            }
        }
    )+};
}

pair_plan_errors!(
    CategoricalPairError,
    ContinuousMarkCorrelationError,
    MarkWeightedKError,
    ProbabilityPairError
);

/// Geometry consumes only the observed pair budget. Each analysis accounts
/// for permutations and any class-specific working storage separately.
pub(crate) struct PairPlanLimits {
    maximum_points: usize,
    maximum_radii: usize,
    maximum_pairs: usize,
    maximum_retained_bytes: usize,
}

macro_rules! pair_plan_limits {
    ($pairs:ident, |$limits:ident| $radii:expr, $($type:ty),+ $(,)?) => {$(
        impl From<$type> for PairPlanLimits {
            fn from($limits: $type) -> Self {
                Self {
                    maximum_points: $limits.maximum_points,
                    maximum_radii: $radii,
                    maximum_pairs: $limits.$pairs,
                    maximum_retained_bytes: $limits.maximum_retained_bytes,
                }
            }
        }
    )+};
}

pair_plan_limits!(
    maximum_directed_pairs,
    |limits| limits.maximum_radii,
    CategoricalPairLimits,
    ProbabilityPairLimits,
    ContinuousMarkCorrelationLimits,
    MarkWeightedKLimits,
);
pair_plan_limits!(
    maximum_pair_visits,
    |limits| limits.maximum_radii,
    crate::marks::SoftMultiscaleNeighborhoodLimits,
);
pair_plan_limits!(
    maximum_pair_visits,
    |limits| 1,
    crate::marks::CategoricalNeighborhoodMixingLimits,
    crate::marks::CategoricalSupportMixingLimits,
    crate::marks::SoftPairMixingLimits,
    crate::marks::SoftNeighborhoodCompositionLimits,
    crate::marks::Top1PairMixingBoundsLimits,
    crate::compartments::CompartmentCellMixingLimits,
);

impl PairPlanLimits {
    pub(crate) fn geometry(
        &self,
        pattern: &Pattern,
        window: &ObservationWindow2D,
    ) -> Result<SpatialGeometryPlan2D, ClassicalSpatialError> {
        let limits = ClassicalSpatialLimits {
            maximum_points: self.maximum_points,
            maximum_radii: self.maximum_radii,
            maximum_pair_visits: self.maximum_pairs,
            maximum_csr_draws: 1,
            maximum_retained_bytes: self.maximum_retained_bytes,
        }
        .checked()?;
        SpatialGeometryPlan2D::new(&pattern.x_um, &pattern.y_um, window, limits)
    }
}

pub(crate) fn build_mark_pair_plan(
    input: &DeclaredScalarPatternInput<'_>,
    window: &ObservationWindow2D,
    radii_um: &[f64],
    limits: impl Into<PairPlanLimits>,
) -> Result<MarkPairPlan, MarkPairPlanError> {
    let limits = limits.into();
    let pattern = input.pattern();
    let geometry = limits.geometry(pattern, window).map_err(dependency)?;
    let maximum_radius = *radii_um.last().expect("validated nonempty radii");
    let mut pairs = Vec::new();
    for source in 0..pattern.len() {
        let mut failure = None;
        geometry
            .index()
            .visit_within_radius(source, maximum_radius, |neighbor| {
                retain_pair(
                    &geometry,
                    &mut pairs,
                    &mut failure,
                    source,
                    neighbor.index,
                    neighbor.distance_um,
                    &limits,
                );
            })
            .map_err(dependency)?;
        if let Some(error) = failure {
            return Err(error);
        }
    }
    pairs.sort_by(|left, right| {
        left.source
            .cmp(&right.source)
            .then_with(|| left.target.cmp(&right.target))
    });
    let digest = pair_plan_digest(geometry.logical_digest(), maximum_radius, &pairs);
    let retained_bytes = geometry
        .estimated_storage_bytes()
        .checked_add(
            pairs
                .capacity()
                .checked_mul(std::mem::size_of::<DirectedPair>())
                .ok_or(MarkPairPlanError::SizeOverflow)?,
        )
        .ok_or(MarkPairPlanError::SizeOverflow)?;
    if retained_bytes > limits.maximum_retained_bytes {
        return Err(MarkPairPlanError::RetainedByteLimitExceeded {
            required: retained_bytes,
            maximum: limits.maximum_retained_bytes,
        });
    }
    Ok(MarkPairPlan {
        geometry,
        pairs,
        digest,
        retained_bytes,
    })
}

pub(crate) struct PermutationBudget {
    pub(crate) permutations: usize,
    pub(crate) curves_per_permutation: usize,
    pub(crate) bytes_per_radius: usize,
    pub(crate) maximum_pair_evaluations: usize,
    pub(crate) maximum_retained_bytes: usize,
}

pub(crate) struct PermutationWork {
    pub(crate) pair_evaluations: usize,
    pub(crate) retained_bytes: usize,
}

impl MarkPairPlan {
    /// All curves share one traversal per labeling. Their simulation matrices
    /// coexist, while the ERL workspace is needed for only one curve at a time.
    pub(crate) fn permutation_work<T>(
        &self,
        marks: &[T],
        radii: &[f64],
        budget: PermutationBudget,
    ) -> Result<PermutationWork, MarkPairPlanError> {
        use MarkPairPlanError::SizeOverflow;
        let pair_evaluations = self
            .pairs
            .len()
            .checked_mul(budget.permutations)
            .ok_or(SizeOverflow)?;
        if pair_evaluations > budget.maximum_pair_evaluations {
            return Err(MarkPairPlanError::PermutationPairLimitExceeded {
                required: pair_evaluations,
                maximum: budget.maximum_pair_evaluations,
            });
        }
        let curves = budget
            .permutations
            .checked_mul(budget.curves_per_permutation)
            .ok_or(SizeOverflow)?;
        let matrix_values = curves
            .checked_mul(radii.len())
            .and_then(|count| count.checked_mul(size_of::<f64>()))
            .ok_or(SizeOverflow)?;
        let matrix_descriptors = curves
            .checked_mul(size_of::<Vec<f64>>())
            .ok_or(SizeOverflow)?;
        let radius_work = radii
            .len()
            .checked_mul(budget.bytes_per_radius)
            .ok_or(SizeOverflow)?;
        let permutation_work = marks
            .len()
            .checked_mul(4 * size_of::<usize>() + size_of::<T>() + size_of::<bool>())
            .ok_or(SizeOverflow)?;
        let erl = erl_workspace_bytes(budget.permutations, radii.len()).ok_or(SizeOverflow)?;
        let retained_bytes = self
            .retained_bytes
            .checked_add(matrix_values)
            .and_then(|value| value.checked_add(matrix_descriptors))
            .and_then(|value| value.checked_add(radius_work))
            .and_then(|value| value.checked_add(permutation_work))
            .and_then(|value| value.checked_add(erl))
            .ok_or(SizeOverflow)?;
        if retained_bytes > budget.maximum_retained_bytes {
            return Err(MarkPairPlanError::RetainedByteLimitExceeded {
                required: retained_bytes,
                maximum: budget.maximum_retained_bytes,
            });
        }
        Ok(PermutationWork {
            pair_evaluations,
            retained_bytes,
        })
    }
}

pub(crate) fn erl_workspace_bytes(permutations: usize, radii: usize) -> Option<usize> {
    let curves = permutations.checked_add(1)?;
    let copied_permutation_cells = permutations.checked_mul(radii)?;
    let inference_and_rank_cells = curves.checked_mul(radii)?.checked_mul(2)?;
    let matrix_bytes = copied_permutation_cells
        .checked_add(inference_and_rank_cells)?
        .checked_mul(std::mem::size_of::<f64>())?;
    let per_curve_scratch = 4_usize
        .checked_mul(std::mem::size_of::<f64>())?
        .checked_add(2_usize.checked_mul(std::mem::size_of::<usize>())?)?;
    let curve_scratch_bytes = curves.checked_mul(per_curve_scratch)?;
    let per_radius_scratch = 2_usize
        .checked_mul(std::mem::size_of::<f64>())?
        .checked_add(std::mem::size_of::<usize>())?;
    let radius_scratch_bytes = radii.checked_mul(per_radius_scratch)?;
    matrix_bytes
        .checked_add(curve_scratch_bytes)?
        .checked_add(radius_scratch_bytes)
}

fn retain_pair(
    geometry: &SpatialGeometryPlan2D,
    pairs: &mut Vec<DirectedPair>,
    failure: &mut Option<MarkPairPlanError>,
    source: usize,
    target: usize,
    distance_um: f64,
    limits: &PairPlanLimits,
) {
    if failure.is_some() {
        return;
    }
    if pairs.len() >= limits.maximum_pairs {
        *failure = Some(MarkPairPlanError::DirectedPairLimitExceeded {
            maximum: limits.maximum_pairs,
        });
        return;
    }
    let required = geometry.estimated_storage_bytes().saturating_add(
        pairs
            .len()
            .saturating_add(1)
            .saturating_mul(std::mem::size_of::<DirectedPair>()),
    );
    if required > limits.maximum_retained_bytes {
        *failure = Some(MarkPairPlanError::RetainedByteLimitExceeded {
            required,
            maximum: limits.maximum_retained_bytes,
        });
        return;
    }
    if pairs.try_reserve_exact(1).is_err() {
        *failure = Some(MarkPairPlanError::AllocationFailed);
        return;
    }
    let allocated_required = geometry.estimated_storage_bytes().saturating_add(
        pairs
            .capacity()
            .saturating_mul(std::mem::size_of::<DirectedPair>()),
    );
    if allocated_required > limits.maximum_retained_bytes {
        *failure = Some(MarkPairPlanError::RetainedByteLimitExceeded {
            required: allocated_required,
            maximum: limits.maximum_retained_bytes,
        });
        return;
    }
    pairs.push(DirectedPair {
        source,
        target,
        distance_um,
    });
}

fn pair_plan_digest(
    geometry_digest: ContentDigest,
    maximum_radius: f64,
    pairs: &[DirectedPair],
) -> ContentDigest {
    // Keep the original domain string so existing categorical durable outputs remain compatible.
    let fields = DigestFields::new(b"marklab-categorical-directed-pair-plan-v1")
        .bytes(geometry_digest.as_bytes())
        .float(maximum_radius)
        .count(pairs.len());
    pairs
        .iter()
        .fold(fields, |fields, pair| {
            fields
                .count(pair.source)
                .count(pair.target)
                .float(pair.distance_um)
        })
        .finish()
}

fn dependency(error: impl std::fmt::Display) -> MarkPairPlanError {
    MarkPairPlanError::Dependency(error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pair_plan_digest_frames_every_pair_field() {
        let geometry = ContentDigest::from_bytes(b"geometry");
        let pairs =
            [(0, 1, 1.5), (1, 0, 1.5), (300, 2, 0.25)].map(|(source, target, distance_um)| {
                DirectedPair {
                    source,
                    target,
                    distance_um,
                }
            });
        let mut buffered = vec![
            b"marklab-categorical-directed-pair-plan-v1".to_vec(),
            geometry.as_bytes().to_vec(),
            4.0_f64.to_bits().to_be_bytes().to_vec(),
            3_u128.to_be_bytes().to_vec(),
        ];
        for pair in &pairs {
            buffered.push((pair.source as u128).to_be_bytes().to_vec());
            buffered.push((pair.target as u128).to_be_bytes().to_vec());
            buffered.push(pair.distance_um.to_bits().to_be_bytes().to_vec());
        }
        assert_eq!(
            pair_plan_digest(geometry, 4.0, &pairs),
            ContentDigest::from_framed(buffered.iter().map(Vec::as_slice))
        );
    }
}

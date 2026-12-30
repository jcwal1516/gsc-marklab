use marklab_core::Enclosure;
use marklab_numerics::canonical_zero;

use crate::{neumaier_sum, CohortInferenceError, InferenceDesign, PermutationAlternative};

#[derive(Default)]
pub(crate) struct TailCounts {
    lower: usize,
    upper: usize,
}

impl TailCounts {
    pub(crate) fn record(&mut self, statistic: Enclosure, observed: Enclosure) {
        self.lower += usize::from(statistic.at_most(observed));
        self.upper += usize::from(statistic.at_least(observed));
    }

    pub(crate) fn p_value(&self, design: &InferenceDesign) -> f64 {
        let denominator = (design.permutations() + 1) as f64;
        match design.alternative() {
            PermutationAlternative::Less => (self.lower as f64 + 1.0) / denominator,
            PermutationAlternative::Greater => (self.upper as f64 + 1.0) / denominator,
            PermutationAlternative::TwoSided => {
                (2.0 * ((self.lower.min(self.upper) as f64 + 1.0) / denominator)).min(1.0)
            }
        }
    }
}

/// Rounding error of a mean, a difference of two means or a standard error, relative to the
/// largest magnitude summed. Reading decimals, forming means or paired differences, compensated
/// sums, centering and division stay below 42 units of 2^-53. This is 64.
const MEAN_ROUNDING: f64 = 32.0 * f64::EPSILON;

pub(crate) fn largest_magnitude(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().map(f64::abs).fold(0.0, f64::max)
}

#[derive(Clone, Copy)]
pub(crate) struct Studentized {
    pub(crate) value: f64,
    pub(crate) bounds: Enclosure,
}

impl Studentized {
    /// `magnitude` is the largest magnitude summed into the contrast, before any cancellation.
    pub(crate) fn new(contrast: f64, standard_error: f64, magnitude: f64) -> Self {
        let error = MEAN_ROUNDING * magnitude;
        Self {
            value: if standard_error == 0.0 {
                zero_spread_statistic(contrast)
            } else {
                contrast / standard_error
            },
            bounds: Enclosure::quotient(contrast, error, standard_error, error),
        }
    }
}

pub(crate) struct MeanStandardError {
    pub(crate) count: usize,
    pub(crate) mean: f64,
    pub(crate) standard_error: f64,
    pub(crate) degrees_of_freedom: f64,
}

pub(crate) fn mean_standard_error(
    values: &[f64],
) -> Result<MeanStandardError, CohortInferenceError> {
    require_spread(unchecked_mean_standard_error(values)?)
}

pub(crate) fn sign_flip_replicate_statistic(
    values: &[f64],
    magnitude: f64,
) -> Result<Studentized, CohortInferenceError> {
    let mut summary = unchecked_mean_standard_error(values)?;
    if summary.standard_error != 0.0 {
        summary = require_spread(summary)?;
    }
    Ok(Studentized::new(
        summary.mean,
        summary.standard_error,
        magnitude,
    ))
}

/// Exact-fit replicates stay in the tail. A nonzero contrast outranks every finite
/// statistic on its side, while zero scores zero.
pub(crate) fn zero_spread_statistic(contrast: f64) -> f64 {
    if contrast == 0.0 {
        0.0
    } else {
        f64::INFINITY.copysign(contrast)
    }
}

fn unchecked_mean_standard_error(
    values: &[f64],
) -> Result<MeanStandardError, CohortInferenceError> {
    if values.len() < 2 {
        return Err(CohortInferenceError::InvalidInput(
            "at least two patient effects are required".into(),
        ));
    }
    let mean = stable_mean(values)?;
    let variance = sample_variance(values.iter().copied(), mean, values.len());
    Ok(MeanStandardError {
        count: values.len(),
        mean,
        standard_error: (variance / values.len() as f64).sqrt(),
        degrees_of_freedom: (values.len() - 1) as f64,
    })
}

fn require_spread(summary: MeanStandardError) -> Result<MeanStandardError, CohortInferenceError> {
    if !summary.mean.is_finite()
        || !summary.standard_error.is_finite()
        || summary.standard_error == 0.0
    {
        return Err(CohortInferenceError::NumericalFailure(
            "patient effects have zero or non-finite standard error".into(),
        ));
    }
    Ok(summary)
}

pub(crate) fn stable_mean(values: &[f64]) -> Result<f64, CohortInferenceError> {
    if values.is_empty() || values.iter().any(|value| !value.is_finite()) {
        return Err(CohortInferenceError::InvalidInput(
            "stable mean requires at least one finite value".into(),
        ));
    }
    let (_, mean) = scaled_mean(values.iter().copied());
    if !mean.is_finite() {
        return Err(CohortInferenceError::NumericalFailure(
            "stable mean produced a non-finite result".into(),
        ));
    }
    Ok(canonical_zero(mean))
}

/// Count and mean, summed after dividing by the largest magnitude so finite values cannot
/// overflow. Unlike `stable_mean`, this checks nothing and may return a negative zero.
pub(crate) fn scaled_mean(values: impl Iterator<Item = f64> + Clone) -> (usize, f64) {
    let count = values.clone().count();
    let scale = values.clone().map(f64::abs).fold(0.0_f64, f64::max);
    if scale == 0.0 {
        return (count, 0.0);
    }
    let normalized_sum = neumaier_sum(values.map(|value| value / scale));
    (count, (normalized_sum / count as f64) * scale)
}

pub(crate) fn sample_variance(values: impl Iterator<Item = f64>, mean: f64, count: usize) -> f64 {
    neumaier_sum(values.map(|value| {
        let centered = value - mean;
        centered * centered
    })) / (count - 1) as f64
}

pub(crate) fn nearest_rank(ordered: &[f64], probability: f64) -> f64 {
    let rank = (probability * ordered.len() as f64).ceil() as usize;
    ordered[rank.saturating_sub(1).min(ordered.len() - 1)]
}

pub(crate) struct WelchContrast {
    pub(crate) group_a_count: usize,
    pub(crate) group_b_count: usize,
    pub(crate) group_a_mean: f64,
    pub(crate) group_b_mean: f64,
    pub(crate) effect: f64,
    pub(crate) standard_error: f64,
}

impl WelchContrast {
    pub(crate) fn studentized(&self, magnitude: f64) -> Studentized {
        Studentized::new(self.effect, self.standard_error, magnitude)
    }
}

pub(crate) fn welch_contrast(
    values: &[f64],
    labels: &[bool],
) -> Result<WelchContrast, CohortInferenceError> {
    let group = |in_group_a: bool| {
        values
            .iter()
            .zip(labels)
            .filter(move |(_, label)| **label == in_group_a)
            .map(|(value, _)| *value)
    };
    let (group_a_count, group_a_mean) = scaled_mean(group(true));
    let (group_b_count, group_b_mean) = scaled_mean(group(false));
    if group_a_count < 2 || group_b_count < 2 {
        return Err(CohortInferenceError::InvalidInput(
            "each group must contain at least two patients".into(),
        ));
    }
    let group_a_variance = sample_variance(group(true), group_a_mean, group_a_count);
    let group_b_variance = sample_variance(group(false), group_b_mean, group_b_count);
    let standard_error =
        (group_a_variance / group_a_count as f64 + group_b_variance / group_b_count as f64).sqrt();
    if !standard_error.is_finite() || standard_error == 0.0 {
        return Err(CohortInferenceError::NumericalFailure(
            "group contrast has zero or non-finite standard error".into(),
        ));
    }
    let effect = group_a_mean - group_b_mean;
    if !effect.is_finite() || !(effect / standard_error).is_finite() {
        return Err(CohortInferenceError::NumericalFailure(
            "group contrast produced a non-finite result".into(),
        ));
    }
    Ok(WelchContrast {
        group_a_count,
        group_b_count,
        group_a_mean,
        group_b_mean,
        effect,
        standard_error,
    })
}

pub(crate) fn solve_design(
    matrix: &[Vec<f64>],
    rhs: &[f64],
    model: &str,
) -> Result<Vec<f64>, CohortInferenceError> {
    let solution = marklab_numerics::dense::gauss_jordan_solve(matrix, rhs).ok_or_else(|| {
        CohortInferenceError::InvalidInput(format!("{model} model design is rank deficient"))
    })?;
    if solution.iter().any(|value| !value.is_finite()) {
        return Err(CohortInferenceError::NumericalFailure(format!(
            "{model} model solve produced a non-finite coefficient"
        )));
    }
    Ok(solution)
}

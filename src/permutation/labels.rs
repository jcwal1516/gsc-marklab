use marklab_cohort::{InferenceAlternative, InferenceDesign};

use super::envelopes::{CurveEvaluation, GlobalEnvelope};
use crate::{
    common::seeds::splitmix64,
    errors::{MarklabError, Result},
};

pub fn marked_count(labels: &[u8]) -> usize {
    labels.iter().filter(|value| **value == 1).count()
}

pub fn permute_fixed_count(n: usize, n_marked: usize, seed: u64) -> Result<Vec<u8>> {
    let mut indices = Vec::with_capacity(n);
    let mut labels = Vec::with_capacity(n);
    permute_fixed_count_into(n, n_marked, seed, &mut indices, &mut labels)?;
    Ok(labels)
}

pub(crate) fn permute_fixed_count_into(
    n: usize,
    n_marked: usize,
    seed: u64,
    indices: &mut Vec<usize>,
    labels: &mut Vec<u8>,
) -> Result<()> {
    permute_fixed_count_indices_into(n, n_marked, seed, indices)?;
    labels.clear();
    labels.resize(n, 0);
    for index in indices.iter().copied() {
        labels[index] = 1;
    }
    Ok(())
}

#[cfg(test)]
pub fn permute_fixed_count_indices(n: usize, n_marked: usize, seed: u64) -> Result<Vec<usize>> {
    let mut indices = Vec::with_capacity(n);
    permute_fixed_count_indices_into(n, n_marked, seed, &mut indices)?;
    Ok(indices)
}

pub fn permute_fixed_count_indices_into(
    n: usize,
    n_marked: usize,
    seed: u64,
    indices: &mut Vec<usize>,
) -> Result<()> {
    if n_marked > n {
        return Err(MarklabError::Validation(
            "n_marked cannot exceed n in fixed-count permutation".into(),
        ));
    }

    indices.clear();
    indices.extend(0..n);
    deterministic_shuffle(indices.as_mut_slice(), seed);
    indices.truncate(n_marked);
    indices.sort_unstable();
    Ok(())
}

pub(crate) fn deterministic_shuffle<T>(values: &mut [T], seed: u64) {
    let mut state = seed;
    for i in (1..values.len()).rev() {
        state = splitmix64(state ^ i as u64);
        let j = (state % (i as u64 + 1)) as usize;
        values.swap(i, j);
    }
}

/// One two-sided envelope for a curve obtained by relabeling complete mark rows.
pub(crate) struct RandomLabeling {
    pub(crate) permutations: usize,
    pub(crate) seed: u64,
    pub(crate) alpha: f64,
}

pub(crate) struct EnvelopeSummary {
    pub(crate) p_global: f64,
    pub(crate) erl_depth: f64,
    pub(crate) critical_depth: f64,
    pub(crate) eligible_radius_count: usize,
}

impl RandomLabeling {
    /// A radius must be estimable in every labeling. This is fixed by geometry
    /// for scalar marks, but border correction can lose its eligible source
    /// centers when categorical labels move.
    pub(crate) fn infer<T: Copy, P, E>(
        self,
        marks: &[T],
        evaluate: impl Fn(&[T]) -> std::result::Result<CurveEvaluation<P>, E>,
        attach_bounds: impl Fn(&mut P, f64, f64),
        allocation_failed: fn() -> E,
        dependency: fn(String) -> E,
    ) -> std::result::Result<(Vec<P>, Option<EnvelopeSummary>), E> {
        let CurveEvaluation {
            mut points,
            values,
            mut eligible,
        } = evaluate(marks)?;
        let design = InferenceDesign::random_labeling(
            marks.len(),
            self.permutations,
            self.seed,
            InferenceAlternative::TwoSided,
        )
        .map_err(|error| dependency(error.to_string()))?;
        let mut simulations = Vec::new();
        simulations
            .try_reserve_exact(self.permutations)
            .map_err(|_| allocation_failed())?;
        for replicate in 0..self.permutations {
            let indices = design
                .permuted_indices(replicate)
                .map_err(|error| dependency(error.to_string()))?;
            let mut permuted = Vec::new();
            permuted
                .try_reserve_exact(indices.len())
                .map_err(|_| allocation_failed())?;
            permuted.extend(indices.iter().map(|index| marks[*index]));
            let evaluated = evaluate(&permuted)?;
            for (joint, current) in eligible.iter_mut().zip(evaluated.eligible) {
                *joint &= current;
            }
            simulations.push(evaluated.values);
        }
        let eligible_radius_count = eligible.iter().filter(|value| **value).count();
        if eligible_radius_count == 0 {
            return Ok((points, None));
        }
        let envelope = GlobalEnvelope::from_curves_with_eligibility(
            &values,
            &simulations,
            self.alpha,
            &eligible,
        )
        .map_err(|error| dependency(error.to_string()))?;
        for (index, point) in points.iter_mut().enumerate() {
            if eligible[index] {
                attach_bounds(point, envelope.lower[index], envelope.upper[index]);
            }
        }
        Ok((
            points,
            Some(EnvelopeSummary {
                p_global: envelope.p_global,
                erl_depth: envelope.erl_depth,
                critical_depth: envelope.critical_depth,
                eligible_radius_count,
            }),
        ))
    }
}

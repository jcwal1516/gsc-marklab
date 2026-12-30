#[derive(Clone, Debug, PartialEq)]
pub struct GlobalEnvelope {
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
    pub p_global: f64,
    pub erl_depth: f64,
    pub critical_depth: f64,
    pub n_permutations: usize,
}

use crate::{
    common::matrix::F64Matrix,
    errors::{MarklabError, Result},
};

pub(crate) struct CurveEvaluation<P> {
    pub(crate) points: Vec<P>,
    pub(crate) values: Vec<f64>,
    pub(crate) eligible: Vec<bool>,
    /// Bound on the error that summation leaves in each value. Empty for ratios of counts.
    pub(crate) rounding: Vec<f64>,
}

impl<P> CurveEvaluation<P> {
    pub(crate) fn try_with_capacity(
        radii: usize,
    ) -> std::result::Result<Self, std::collections::TryReserveError> {
        let mut points = Vec::new();
        let mut values = Vec::new();
        let mut eligible = Vec::new();
        points.try_reserve_exact(radii)?;
        values.try_reserve_exact(radii)?;
        eligible.try_reserve_exact(radii)?;
        Ok(Self {
            points,
            values,
            eligible,
            rounding: Vec::new(),
        })
    }
}

impl GlobalEnvelope {
    #[cfg(test)]
    pub fn from_curves(observed: &[f64], permutations: &[Vec<f64>], alpha: f64) -> Result<Self> {
        Self::from_curves_with_eligibility(
            observed,
            permutations,
            alpha,
            &vec![true; observed.len()],
        )
    }

    pub fn from_curves_with_eligibility(
        observed: &[f64],
        permutations: &[Vec<f64>],
        alpha: f64,
        inference_eligible: &[bool],
    ) -> Result<Self> {
        Self::from_curves_with_rounding(
            observed,
            permutations,
            alpha,
            inference_eligible,
            &vec![0.0; observed.len()],
        )
    }

    /// `rounding` bounds the absolute error that sums leave in any curve at each point.
    pub(crate) fn from_curves_with_rounding(
        observed: &[f64],
        permutations: &[Vec<f64>],
        alpha: f64,
        inference_eligible: &[bool],
        rounding: &[f64],
    ) -> Result<Self> {
        if observed.is_empty() {
            return Err(MarklabError::Validation(
                "observed curve must not be empty".into(),
            ));
        }
        if permutations.is_empty() {
            return Err(MarklabError::Validation(
                "global envelope requires at least one permutation curve".into(),
            ));
        }
        if permutations
            .iter()
            .any(|curve| curve.len() != observed.len())
        {
            return Err(MarklabError::Validation(
                "all permutation curves must match observed curve length".into(),
            ));
        }
        let matrix = F64Matrix::from_rows(permutations).ok_or_else(|| {
            MarklabError::Validation(
                "all permutation curves must match observed curve length".into(),
            )
        })?;
        Self::from_matrix_with_rounding(observed, &matrix, alpha, inference_eligible, rounding)
    }

    pub(crate) fn from_matrix_with_eligibility(
        observed: &[f64],
        permutations: &F64Matrix,
        alpha: f64,
        inference_eligible: &[bool],
    ) -> Result<Self> {
        Self::from_matrix_with_rounding(
            observed,
            permutations,
            alpha,
            inference_eligible,
            &vec![0.0; observed.len()],
        )
    }

    pub(crate) fn from_matrix_with_rounding(
        observed: &[f64],
        permutations: &F64Matrix,
        alpha: f64,
        inference_eligible: &[bool],
        rounding: &[f64],
    ) -> Result<Self> {
        if observed.is_empty() {
            return Err(MarklabError::Validation(
                "observed curve must not be empty".into(),
            ));
        }
        if permutations.row_count() == 0 {
            return Err(MarklabError::Validation(
                "global envelope requires at least one permutation curve".into(),
            ));
        }
        if permutations.column_count() != observed.len() {
            return Err(MarklabError::Validation(
                "all permutation curves must match observed curve length".into(),
            ));
        }
        if inference_eligible.len() != observed.len()
            || !inference_eligible.iter().any(|value| *value)
        {
            return Err(MarklabError::Validation(
                "global envelope requires at least one inference-eligible curve point".into(),
            ));
        }
        if !(alpha.is_finite() && 0.0 < alpha && alpha < 1.0) {
            return Err(MarklabError::Validation(
                "global-envelope alpha must be finite and strictly between zero and one".into(),
            ));
        }
        let n_curves = permutations.row_count() + 1;
        if n_curves as f64 * alpha < 1.0 {
            return Err(MarklabError::Validation(format!(
                "global envelope requires (B + 1) * alpha >= 1 (got {n_curves} curves and alpha {alpha})"
            )));
        }

        if observed.iter().any(|value| !value.is_finite())
            || permutations.values().iter().any(|value| !value.is_finite())
        {
            return Err(MarklabError::Compute(
                "global-envelope curves contain a non-finite value".into(),
            ));
        }

        let rows = permutations.iter_rows().collect::<Vec<_>>();
        // Equal ratios of different counts also round apart, by fewer than eight units of 2^-53.
        let rounding = rounding
            .iter()
            .enumerate()
            .map(|(point, error)| {
                let largest = rows.iter().fold(observed[point].abs(), |largest, row| {
                    largest.max(row[point].abs())
                });
                error + 4.0 * f64::EPSILON * largest
            })
            .collect::<Vec<_>>();
        let envelope = marklab_numerics::extreme_rank_length_envelope_with_rounding(
            observed,
            &rows,
            alpha,
            inference_eligible,
            &rounding,
        )
        .map_err(|error| MarklabError::Compute(error.to_string()))?;

        Ok(Self {
            lower: envelope.lower,
            upper: envelope.upper,
            p_global: envelope.p_global,
            erl_depth: envelope.observed_depth,
            critical_depth: envelope.critical_depth,
            n_permutations: rows.len(),
        })
    }
}

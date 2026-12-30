use marklab_core::Enclosure;
use marklab_numerics::dense::{cholesky, solve_lower};

use crate::{numeric::zero_spread_statistic, CohortInferenceError};

pub(crate) struct OlsFit {
    coefficients: Vec<f64>,
    pub(crate) fitted: Vec<f64>,
    pub(crate) target_coefficient: f64,
    pub(crate) target_standard_error: f64,
    pub(crate) target_statistic: f64,
    pub(crate) residual_degrees_of_freedom: usize,
}

pub(crate) fn design_rows(columns: &[Vec<f64>]) -> Vec<Vec<f64>> {
    (0..columns[0].len())
        .map(|row| columns.iter().map(|column| column[row]).collect())
        .collect()
}

/// Approximate multiply-adds for the observed fits and every permuted refit, or `None` on
/// overflow.
pub(crate) fn permuted_fit_work(rows: usize, columns: usize, permutations: usize) -> Option<usize> {
    rows.checked_mul(columns)?
        .checked_mul(columns)?
        .checked_add(columns.pow(3))?
        .checked_mul(permutations + 2)
}

/// Rounding bounds for the target statistic, the last column of a full design.
///
/// WHY: the statistic is a projection of the outcome over the norm of its residual. With column
/// norms `b`, roots of the inverse diagonal `s` and coefficients `c`, two errors move either.
/// - Forming and solving the normal equations and evaluating the residual add at most
///   `4 (rows + columns) EPSILON * sum(b s) * (|y| + sum(b |c|))`.
/// - Errors `d` already in the columns and `e` in the outcome, from reading decimals and
///   centering, add `|e| + sum(d |c|) + sum(d s) * |residual|`.
///
/// Only the second kind grows with a common offset, and only linearly. A replicate also inherits
/// the error of the reduced fit whose residuals it permutes.
pub(crate) struct OlsRounding {
    outcome_norm: f64,
    column_norms: Vec<f64>,
    column_errors: Vec<f64>,
    arithmetic_error: f64,
    constant_error: f64,
    target_scale: f64,
}

impl OlsRounding {
    /// Magnitudes are the largest ones that entered each column and the outcome before centering.
    pub(crate) fn new(
        design: &[Vec<f64>],
        column_magnitudes: &[f64],
        outcomes: &[f64],
        outcome_magnitude: f64,
        reduced_residuals: &[f64],
    ) -> Self {
        let rows = design.len() as f64;
        let columns = column_magnitudes.len();
        let norm = |values: &mut dyn Iterator<Item = f64>| {
            values.map(|value| value * value).sum::<f64>().sqrt()
        };
        let mut cross = vec![0.0; columns * columns];
        for row in design {
            for left in 0..columns {
                for right in 0..=left {
                    cross[left * columns + right] += row[left] * row[right];
                }
            }
        }
        // A design too ill-conditioned to factor leaves the statistic unbounded.
        let inverse_scales = match cholesky(&cross, columns) {
            Some(lower) => (0..columns)
                .map(|column| {
                    let mut unit = vec![0.0; columns];
                    unit[column] = 1.0;
                    norm(&mut solve_lower(&lower, columns, &unit).into_iter())
                })
                .collect(),
            None => vec![f64::INFINITY; columns],
        };
        let column_norms = (0..columns)
            .map(|column| norm(&mut design.iter().map(|row| row[column])))
            .collect::<Vec<_>>();
        // Per entry: at most eight units of 2^-53 of the raw magnitude, and block centering,
        // which sums up to `rows` standardized values.
        let column_errors = column_magnitudes
            .iter()
            .map(|magnitude| rows.sqrt() * (4.0 * magnitude + rows) * f64::EPSILON)
            .collect::<Vec<_>>();
        let scaled = |lengths: &[f64]| {
            lengths
                .iter()
                .zip(&inverse_scales)
                .map(|(length, scale)| length * scale)
                .sum::<f64>()
        };
        Self {
            // A replicate's outcome is at most twice as long as the observed one.
            outcome_norm: 2.0 * norm(&mut outcomes.iter().copied()),
            arithmetic_error: 4.0 * (rows + columns as f64) * f64::EPSILON * scaled(&column_norms),
            constant_error: rows.sqrt() * outcome_magnitude * (rows + 4.0) * f64::EPSILON
                + scaled(&column_errors) * norm(&mut reduced_residuals.iter().copied()),
            target_scale: inverse_scales[columns - 1],
            column_norms,
            column_errors,
        }
    }

    fn projection_error(&self, fit: &OlsFit) -> f64 {
        let weighted = |weights: &[f64]| {
            weights
                .iter()
                .zip(&fit.coefficients)
                .map(|(weight, coefficient)| weight * coefficient.abs())
                .sum::<f64>()
        };
        self.arithmetic_error * (self.outcome_norm + weighted(&self.column_norms))
            + weighted(&self.column_errors)
            + self.constant_error
    }

    pub(crate) fn bounds(&self, fit: &OlsFit, reduced: &OlsFit) -> Enclosure {
        let error =
            (self.projection_error(fit) + self.projection_error(reduced)) * self.target_scale;
        Enclosure::quotient(
            fit.target_coefficient,
            error,
            fit.target_standard_error,
            error / (fit.residual_degrees_of_freedom as f64).sqrt(),
        )
    }
}

#[derive(Clone, Copy)]
pub(crate) enum OlsContext {
    Covariate,
    Repeated,
}

impl OlsContext {
    pub(crate) fn fit(
        self,
        design: &[Vec<f64>],
        outcome: &[f64],
        target_index: Option<usize>,
        absorbed: usize,
    ) -> Result<OlsFit, CohortInferenceError> {
        self.fit_scoring_zero_spread(design, outcome, target_index, absorbed, false)
    }

    pub(crate) fn fit_sign_flip_replicate(
        self,
        design: &[Vec<f64>],
        outcome: &[f64],
        target_index: usize,
    ) -> Result<OlsFit, CohortInferenceError> {
        self.fit_scoring_zero_spread(design, outcome, Some(target_index), 0, true)
    }

    fn fit_scoring_zero_spread(
        self,
        design: &[Vec<f64>],
        outcome: &[f64],
        target_index: Option<usize>,
        absorbed: usize,
        score_zero_spread: bool,
    ) -> Result<OlsFit, CohortInferenceError> {
        let (model, no_degrees_of_freedom, undefined_target) = match self {
            Self::Covariate => (
                "covariate",
                "covariate model has no residual degrees of freedom",
                "covariate-adjusted target statistic is undefined or non-finite",
            ),
            Self::Repeated => (
                "repeated",
                "repeated full model has no residual degrees of freedom",
                "repeated target statistic is undefined or non-finite",
            ),
        };
        let row_count = design.len();
        let column_count = design[0].len();
        if row_count <= column_count + absorbed {
            return Err(CohortInferenceError::InvalidInput(
                no_degrees_of_freedom.into(),
            ));
        }
        let mut cross = vec![vec![0.0; column_count]; column_count];
        let mut rhs = vec![0.0; column_count];
        for (row, value) in design.iter().zip(outcome) {
            for left in 0..column_count {
                rhs[left] += row[left] * value;
                for right in 0..column_count {
                    cross[left][right] += row[left] * row[right];
                }
            }
        }
        let coefficients = crate::numeric::solve_design(&cross, &rhs, model)?;
        let fitted = design
            .iter()
            .map(|row| {
                row.iter()
                    .zip(&coefficients)
                    .map(|(x, beta)| x * beta)
                    .sum()
            })
            .collect::<Vec<f64>>();
        let residual_degrees_of_freedom = row_count - column_count - absorbed;
        let Some(target_index) = target_index else {
            return Ok(OlsFit {
                coefficients,
                fitted,
                target_coefficient: 0.0,
                target_standard_error: 0.0,
                target_statistic: 0.0,
                residual_degrees_of_freedom,
            });
        };
        let rss = outcome
            .iter()
            .zip(&fitted)
            .map(|(actual, predicted)| (actual - predicted).powi(2))
            .sum::<f64>();
        let variance = rss / residual_degrees_of_freedom as f64;
        let mut unit = vec![0.0; column_count];
        unit[target_index] = 1.0;
        let inverse_column = crate::numeric::solve_design(&cross, &unit, model)?;
        let standard_error = (variance * inverse_column[target_index]).sqrt();
        let coefficient = coefficients[target_index];
        if score_zero_spread && standard_error == 0.0 && coefficient.is_finite() {
            return Ok(OlsFit {
                coefficients,
                fitted,
                target_coefficient: coefficient,
                target_standard_error: standard_error,
                target_statistic: zero_spread_statistic(coefficient),
                residual_degrees_of_freedom,
            });
        }
        let statistic = coefficient / standard_error;
        if !coefficient.is_finite()
            || !standard_error.is_finite()
            || standard_error <= 0.0
            || !statistic.is_finite()
        {
            return Err(CohortInferenceError::NumericalFailure(
                undefined_target.into(),
            ));
        }
        Ok(OlsFit {
            coefficients,
            fitted,
            target_coefficient: coefficient,
            target_standard_error: standard_error,
            target_statistic: statistic,
            residual_degrees_of_freedom,
        })
    }
}

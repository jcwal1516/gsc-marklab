use crate::{numeric::zero_spread_statistic, CohortInferenceError};

pub(crate) struct OlsFit {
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

    pub(crate) fn sign_flip_replicate_statistic(
        self,
        design: &[Vec<f64>],
        outcome: &[f64],
        target_index: usize,
    ) -> Result<f64, CohortInferenceError> {
        self.fit_scoring_zero_spread(design, outcome, Some(target_index), 0, true)
            .map(|fit| fit.target_statistic)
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
            fitted,
            target_coefficient: coefficient,
            target_standard_error: standard_error,
            target_statistic: statistic,
            residual_degrees_of_freedom,
        })
    }
}

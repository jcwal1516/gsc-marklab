use crate::{
    inference_design::design_error,
    numeric::TailCounts,
    ols::{design_rows, OlsContext, OlsFit, OlsRounding},
    CohortInferenceError, InferenceDesign,
};

pub(crate) struct FreedmanLaneFit {
    pub(crate) observed: OlsFit,
    pub(crate) p_value: f64,
}

/// `magnitudes` holds the largest magnitude that entered each reduced column, then the outcome,
/// before any centering.
pub(crate) fn fit(
    outcomes: &[f64],
    mut columns: Vec<Vec<f64>>,
    (mut column_magnitudes, outcome_magnitude): (Vec<f64>, f64),
    group: Vec<f64>,
    absorbed: usize,
    design: &InferenceDesign,
) -> Result<FreedmanLaneFit, CohortInferenceError> {
    let target_index = columns.len();
    let reduced = design_rows(&columns);
    columns.push(group);
    column_magnitudes.push(1.0);
    let full = design_rows(&columns);
    let reduced_fit = OlsContext::Covariate.fit(&reduced, outcomes, None, absorbed)?;
    let observed = OlsContext::Covariate.fit(&full, outcomes, Some(target_index), absorbed)?;
    let residuals = outcomes
        .iter()
        .zip(&reduced_fit.fitted)
        .map(|(outcome, fitted)| outcome - fitted)
        .collect::<Vec<_>>();
    let rounding = OlsRounding::new(
        &full,
        &column_magnitudes,
        outcomes,
        outcome_magnitude,
        &residuals,
    );
    let observed_bounds = rounding.bounds(&observed, &reduced_fit);
    let mut tails = TailCounts::default();
    let mut permuted = vec![0.0; outcomes.len()];
    for replicate in 0..design.permutations() {
        let indices = design.permuted_indices(replicate).map_err(design_error)?;
        for index in 0..outcomes.len() {
            permuted[index] = reduced_fit.fitted[index] + residuals[indices[index]];
        }
        let replicate =
            OlsContext::Covariate.fit(&full, &permuted, Some(target_index), absorbed)?;
        tails.record(rounding.bounds(&replicate, &reduced_fit), observed_bounds);
    }
    Ok(FreedmanLaneFit {
        observed,
        p_value: tails.p_value(design),
    })
}

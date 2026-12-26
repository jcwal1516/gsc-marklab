use crate::{
    inference_design::design_error,
    numeric::TailCounts,
    ols::{design_rows, OlsContext, OlsFit},
    CohortInferenceError, InferenceDesign,
};

pub(crate) struct FreedmanLaneFit {
    pub(crate) observed: OlsFit,
    pub(crate) p_value: f64,
}

pub(crate) fn fit(
    outcomes: &[f64],
    mut columns: Vec<Vec<f64>>,
    group: Vec<f64>,
    absorbed: usize,
    design: &InferenceDesign,
) -> Result<FreedmanLaneFit, CohortInferenceError> {
    let target_index = columns.len();
    let reduced = design_rows(&columns);
    columns.push(group);
    let full = design_rows(&columns);
    let reduced_fit = OlsContext::Covariate.fit(&reduced, outcomes, None, absorbed)?;
    let observed = OlsContext::Covariate.fit(&full, outcomes, Some(target_index), absorbed)?;
    let residuals = outcomes
        .iter()
        .zip(&reduced_fit.fitted)
        .map(|(outcome, fitted)| outcome - fitted)
        .collect::<Vec<_>>();
    let mut tails = TailCounts::default();
    let mut permuted = vec![0.0; outcomes.len()];
    for replicate in 0..design.permutations() {
        let indices = design.permuted_indices(replicate).map_err(design_error)?;
        for index in 0..outcomes.len() {
            permuted[index] = reduced_fit.fitted[index] + residuals[indices[index]];
        }
        let statistic = OlsContext::Covariate
            .fit(&full, &permuted, Some(target_index), absorbed)?
            .target_statistic;
        tails.record(statistic, observed.target_statistic);
    }
    Ok(FreedmanLaneFit {
        observed,
        p_value: tails.p_value(design),
    })
}

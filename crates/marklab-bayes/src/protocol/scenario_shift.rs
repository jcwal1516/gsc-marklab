//! How far a sensitivity scenario moves the posterior of its baseline fit, in the reports of the
//! exact-window and conditional-mark models.

use crate::{FitState, McseScalarSummary};
use serde::Serialize;

/// Change of the posterior mean in baseline posterior SDs. An SD below `minimum_sd` counts as that.
pub fn mean_shift(
    baseline: &McseScalarSummary,
    scenario: &McseScalarSummary,
    minimum_sd: f64,
) -> f64 {
    (scenario.mean - baseline.mean).abs() / baseline.sd.max(minimum_sd)
}

/// Largest [`mean_shift`] of one quantity over rows in the same order.
pub fn maximum_shift<Row>(
    baseline: &[Row],
    scenario: &[Row],
    minimum_sd: f64,
    quantity: fn(&Row) -> &McseScalarSummary,
) -> f64 {
    baseline
        .iter()
        .zip(scenario)
        .map(|(before, after)| mean_shift(quantity(before), quantity(after), minimum_sd))
        .fold(0.0, f64::max)
}

/// Root mean square change of the posterior means over the root mean square baseline `scale`, for
/// rows in the same order.
pub fn rms_shift<Row>(
    baseline: &[Row],
    scenario: &[Row],
    quantity: fn(&Row) -> &McseScalarSummary,
    scale: fn(&McseScalarSummary) -> f64,
) -> f64 {
    let rows = baseline.len() as f64;
    let (mut change, mut scales) = (0.0, 0.0);
    for (before, after) in baseline.iter().zip(scenario) {
        change += (quantity(after).mean - quantity(before).mean).powi(2);
        scales += scale(quantity(before)).powi(2);
    }
    (change / rows).sqrt() / (scales / rows).sqrt().max(f64::EPSILON)
}

/// `Complete` only if every fit is.
pub fn grid_fit_state(fits: impl IntoIterator<Item = FitState>) -> FitState {
    if fits.into_iter().all(|state| state == FitState::Complete) {
        FitState::Complete
    } else {
        FitState::Nonconverged
    }
}

/// Verdict on a grid whose first scenario is the baseline.
#[derive(Debug, Serialize)]
pub struct GridSummary {
    pub all_fits_complete: bool,
    pub maximum_standardized_shift: f64,
    pub material_standardized_shift: f64,
    /// Scenarios that shift by at least `material_standardized_shift`.
    pub material_scenarios: Vec<String>,
}

impl GridSummary {
    /// Each scenario is its name, fit state and largest standardized shift.
    pub fn new<'a>(
        material_standardized_shift: f64,
        scenarios: impl Iterator<Item = (&'a str, FitState, f64)>,
    ) -> Self {
        let mut summary = Self {
            all_fits_complete: true,
            maximum_standardized_shift: 0.0,
            material_standardized_shift,
            material_scenarios: Vec::new(),
        };
        for (name, fit_state, shift) in scenarios {
            summary.all_fits_complete &= fit_state == FitState::Complete;
            summary.maximum_standardized_shift = summary.maximum_standardized_shift.max(shift);
            if shift >= material_standardized_shift {
                summary.material_scenarios.push(name.into());
            }
        }
        summary
    }
}

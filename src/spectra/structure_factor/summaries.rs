#[cfg(test)]
use crate::spectra::kgrid::KMode;
use crate::{
    common::matrix::F64Matrix,
    common::stats::{leave_one_out_medians, CenteredSums},
    errors::{MarklabError, Result},
    inference::scalar_pvalues::{
        permutation_p_value_with_rounding, PermutationTestSpec, Rounded, Tail,
    },
    permutation::envelopes::GlobalEnvelope,
};

use super::{shells::ShellPlan, PermutationWhitenedSpectrum, SpectrumPermutationOptions};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct SpectrumScalarReadouts {
    pub(super) low_k_excess: f64,
    pub(super) dominant_k: Option<f64>,
    pub(super) xi_um: Option<f64>,
    pub(super) xi_stability_interval_um: Option<[f64; 2]>,
    pub(super) xi_lower_um: Option<f64>,
    pub(super) xi_upper_um: Option<f64>,
    pub(super) alpha: Option<f64>,
}

#[cfg(test)]
pub(super) fn summarize_permutation_whitening(
    modes: &[KMode],
    observed_mode_power: Vec<f64>,
    permutation_mode_powers: Vec<Vec<f64>>,
    options: SpectrumPermutationOptions,
) -> Result<Option<PermutationWhitenedSpectrum>> {
    let Some(shell_plan) = ShellPlan::new(modes, options.n_shells) else {
        return Ok(None);
    };
    let Some(observed_power) = shell_plan.aggregate_mode_powers(&observed_mode_power) else {
        return Ok(None);
    };
    let Some(mut permutation_powers) =
        F64Matrix::zeros(permutation_mode_powers.len(), shell_plan.shell_count())
    else {
        return Ok(None);
    };
    for (target, source) in permutation_powers
        .iter_rows_mut()
        .zip(permutation_mode_powers)
    {
        let Some(shell_power) = shell_plan.aggregate_mode_powers(&source) else {
            return Ok(None);
        };
        target.copy_from_slice(&shell_power);
    }
    summarize_permutation_whitening_from_shells(
        &shell_plan,
        observed_power,
        permutation_powers,
        modes.len(),
        0.0,
        options,
    )
}

/// `amplitude_error` bounds the error in the root of every mode's power.
pub(super) fn summarize_permutation_whitening_from_shells(
    shell_plan: &ShellPlan,
    observed_power: Vec<f64>,
    permutation_powers: F64Matrix,
    n_modes: usize,
    amplitude_error: f64,
    options: SpectrumPermutationOptions,
) -> Result<Option<PermutationWhitenedSpectrum>> {
    if n_modes == 0
        || options.n_shells == 0
        || observed_power.len() != shell_plan.shell_count()
        || permutation_powers.row_count() == 0
        || permutation_powers.column_count() != shell_plan.shell_count()
    {
        return Ok(None);
    }

    let k_values = shell_plan.k_values().to_vec();
    let n_curve_points = k_values.len();
    let inference_eligible = k_values
        .iter()
        .map(|k| {
            k.is_finite() && *k > 0.0 && 2.0 * std::f64::consts::PI / *k <= options.max_scale_um
        })
        .collect::<Vec<_>>();
    let eligible_positions = inference_eligible
        .iter()
        .enumerate()
        .filter_map(|(index, eligible)| eligible.then_some(index))
        .collect::<Vec<_>>();
    if eligible_positions.len() < options.k_shell_min {
        return Ok(None);
    }

    let mut median_permutation_power = Vec::with_capacity(n_curve_points);
    let mut power_floors = Vec::with_capacity(n_curve_points);
    let mut power_errors = Vec::with_capacity(n_curve_points);
    // Include the observation in every permuted baseline to preserve rank-test symmetry.
    let mut permutation_baselines =
        F64Matrix::zeros(permutation_powers.row_count(), n_curve_points)
            .ok_or_else(|| MarklabError::Compute("invalid spectrum baseline dimensions".into()))?;
    for shell_position in 0..n_curve_points {
        let mut values = Vec::with_capacity(permutation_powers.row_count() + 1);
        values.push(observed_power[shell_position]);
        values.extend(
            permutation_powers
                .iter_rows()
                .map(|powers| powers[shell_position]),
        );
        let Some(baselines) = leave_one_out_medians(&values) else {
            return Err(MarklabError::Compute(
                "spectrum powers contain a non-finite or empty leave-one-out shell".into(),
            ));
        };
        // One shell-relative floor across all runs preserves exchangeability and amplitude invariance.
        let scale = values.iter().copied().fold(0.0_f64, f64::max);
        power_floors.push((scale * f64::EPSILON).max(f64::from_bits(1)));
        // A shell averages the powers of its modes.
        power_errors.push(
            (2.0 * scale.sqrt() + amplitude_error) * amplitude_error
                + (n_modes as f64 + 4.0) * f64::EPSILON * scale,
        );
        median_permutation_power.push(baselines[0]);
        for (permutation_index, baseline) in baselines.into_iter().skip(1).enumerate() {
            permutation_baselines
                .row_mut(permutation_index)
                .expect("baseline row")[shell_position] = baseline;
        }
    }

    let whitened_power = observed_power
        .iter()
        .zip(median_permutation_power.iter())
        .zip(&power_floors)
        .map(|((observed, baseline), floor)| observed / baseline.max(*floor))
        .collect::<Vec<_>>();
    let envelope = GlobalEnvelope::from_matrix_with_rounding(
        &observed_power,
        &permutation_powers,
        options.family_wise_alpha,
        &inference_eligible,
        &power_errors,
    )?;

    let eligible_k_values = eligible_positions
        .iter()
        .map(|index| k_values[*index])
        .collect::<Vec<_>>();
    let eligible_whitened_power = eligible_positions
        .iter()
        .map(|index| whitened_power[*index])
        .collect::<Vec<_>>();
    let low_count = options.low_k_modes.min(eligible_positions.len()).max(1);
    let observed_readouts = spectrum_scalar_readouts(
        &eligible_k_values,
        &eligible_whitened_power,
        low_count,
        options.fit_low_k_alpha,
    );
    let readout_errors =
        |readouts: &SpectrumScalarReadouts, powers: &[f64], baselines: &[f64], whitened: &[f64]| {
            let errors = eligible_positions
                .iter()
                .map(|&index| {
                    whitening_error(
                        powers[index],
                        baselines[index],
                        power_floors[index],
                        power_errors[index],
                    )
                })
                .collect::<Vec<_>>();
            spectrum_readout_errors(readouts, &eligible_k_values, whitened, &errors, low_count)
        };
    let observed_errors = readout_errors(
        &observed_readouts,
        &observed_power,
        &median_permutation_power,
        &eligible_whitened_power,
    );
    let permutation_readouts = permutation_powers
        .iter_rows()
        .zip(permutation_baselines.iter_rows())
        .map(|(powers, baselines)| {
            let whitened = powers
                .iter()
                .zip(baselines.iter())
                .zip(&power_floors)
                .map(|((observed, baseline), floor)| observed / baseline.max(*floor))
                .collect::<Vec<_>>();
            let eligible_whitened = eligible_positions
                .iter()
                .map(|index| whitened[*index])
                .collect::<Vec<_>>();
            let readouts = spectrum_scalar_readouts(
                &eligible_k_values,
                &eligible_whitened,
                low_count,
                options.fit_low_k_alpha,
            );
            let errors = readout_errors(&readouts, powers, baselines, &eligible_whitened);
            (readouts, errors)
        })
        .collect::<Vec<_>>();
    let p_value = |readout: fn(&SpectrumScalarReadouts) -> Option<f64>,
                   error: fn(&ReadoutErrors) -> f64,
                   tail: Tail| {
        let rounded = |readouts: &SpectrumScalarReadouts, errors: &ReadoutErrors| {
            readout(readouts).map(|value| Rounded {
                value,
                error: error(errors),
            })
        };
        let null = permutation_readouts
            .iter()
            .map(|(readouts, errors)| rounded(readouts, errors))
            .collect::<Option<Vec<_>>>();
        rounded(&observed_readouts, &observed_errors)
            .zip(null)
            .map(|(observed, null)| {
                permutation_p_value_with_rounding(
                    observed,
                    &null,
                    PermutationTestSpec::for_alpha(tail, options.family_wise_alpha)?,
                )
            })
            .transpose()
    };
    let low_k_excess_p_value = p_value(
        |readouts| Some(readouts.low_k_excess),
        |errors| errors.low_k_excess,
        Tail::OneSidedHigh,
    )?;
    let xi_um_p_value = p_value(
        |readouts| readouts.xi_um,
        |errors| errors.xi_um,
        Tail::TwoSided,
    )?;
    let alpha_p_value = p_value(
        |readouts| readouts.alpha,
        |errors| errors.alpha,
        Tail::TwoSided,
    )?;

    Ok(Some(PermutationWhitenedSpectrum {
        k_values,
        observed_power,
        median_permutation_power,
        whitened_power,
        inference_eligible,
        lower_global_envelope: envelope.lower,
        upper_global_envelope: envelope.upper,
        erl_depth: envelope.erl_depth,
        n_modes,
        n_permutations: envelope.n_permutations,
        low_k_excess: observed_readouts.low_k_excess,
        low_k_excess_p_value,
        p_global: envelope.p_global,
        dominant_k: observed_readouts.dominant_k,
        xi_um: observed_readouts.xi_um,
        xi_stability_interval_um: observed_readouts.xi_stability_interval_um,
        xi_lower_um: observed_readouts.xi_lower_um,
        xi_upper_um: observed_readouts.xi_upper_um,
        xi_um_p_value,
        alpha: observed_readouts.alpha,
        alpha_p_value,
    }))
}

struct ReadoutErrors {
    low_k_excess: f64,
    xi_um: f64,
    alpha: f64,
}

/// Bound on the error of a whitened power when the power and its baseline, a median of powers,
/// each have at most `error`.
fn whitening_error(power: f64, baseline: f64, floor: f64, error: f64) -> f64 {
    let whitened = power / baseline.max(floor);
    let upper = (power + error) / (baseline - error).max(floor);
    let lower = (power - error).max(0.0) / (baseline + error).max(floor);
    (upper - whitened).max(whitened - lower) + 2.0 * f64::EPSILON * whitened
}

fn spectrum_readout_errors(
    readouts: &SpectrumScalarReadouts,
    k_values: &[f64],
    whitened: &[f64],
    errors: &[f64],
    low_count: usize,
) -> ReadoutErrors {
    let low_k_excess = errors[..low_count].iter().sum::<f64>() / low_count as f64
        + low_count as f64 * f64::EPSILON * readouts.low_k_excess;
    // Any shell that may hold the peak may supply the length.
    let peak = whitened
        .iter()
        .zip(errors)
        .map(|(value, error)| value - error)
        .fold(f64::NEG_INFINITY, f64::max);
    let xi_um = readouts.xi_um.map_or(0.0, |xi| {
        whitened
            .iter()
            .zip(errors)
            .zip(k_values)
            .filter(|((value, error), _)| *value + *error >= peak)
            .map(|(_, k)| (2.0 * std::f64::consts::PI / k - xi).abs())
            .fold(0.0, f64::max)
    });
    // The slope weights the errors of the log powers by their centered log frequencies.
    let logs = k_values[..low_count]
        .iter()
        .map(|k| k.ln())
        .collect::<Vec<_>>();
    let center = logs.iter().sum::<f64>() / low_count as f64;
    let spread = logs.iter().map(|log| (log - center).powi(2)).sum::<f64>();
    let alpha = logs
        .iter()
        .zip(whitened.iter().zip(errors))
        .map(|(log, (value, error))| {
            let log_error = if value > error {
                -(-error / value).ln_1p()
            } else {
                f64::INFINITY
            };
            let arithmetic = 8.0 * f64::EPSILON * (value.ln().abs() + log.abs() + 1.0);
            ((log - center).abs() + 4.0 * f64::EPSILON) * (log_error + arithmetic)
        })
        .sum::<f64>()
        / spread;
    ReadoutErrors {
        low_k_excess,
        xi_um,
        alpha: if alpha.is_nan() { f64::INFINITY } else { alpha },
    }
}

pub(super) fn spectrum_scalar_readouts(
    k_values: &[f64],
    whitened_power: &[f64],
    low_count: usize,
    fit_low_k_alpha: bool,
) -> SpectrumScalarReadouts {
    if k_values.is_empty() || whitened_power.is_empty() {
        return SpectrumScalarReadouts {
            low_k_excess: 0.0,
            dominant_k: None,
            xi_um: None,
            xi_stability_interval_um: None,
            xi_lower_um: None,
            xi_upper_um: None,
            alpha: None,
        };
    }
    let low_count = low_count
        .min(whitened_power.len())
        .min(k_values.len())
        .max(1);
    let low_k_excess = whitened_power[..low_count].iter().sum::<f64>() / low_count as f64;
    let dominant = whitened_power
        .iter()
        .copied()
        .enumerate()
        .filter(|(index, power)| *index < k_values.len() && power.is_finite())
        .max_by(|(_, left), (_, right)| left.total_cmp(right));
    let dominant_k = dominant.map(|(index, _)| k_values[index]);
    let xi_of = |k: f64| 2.0 * std::f64::consts::PI / k;
    let xi_um = dominant_k.map(xi_of);
    let xi_lower_um = dominant.and_then(|(index, _)| k_values.get(index + 1).copied().map(xi_of));
    let xi_upper_um = dominant
        .and_then(|(index, _)| index.checked_sub(1))
        .map(|index| xi_of(k_values[index]));
    let xi_stability_interval_um = xi_stability_interval_um(k_values, whitened_power);
    let alpha = fit_low_k_alpha
        .then(|| low_k_log_slope(&k_values[..low_count], &whitened_power[..low_count]))
        .flatten();

    SpectrumScalarReadouts {
        low_k_excess,
        dominant_k,
        xi_um,
        xi_stability_interval_um,
        xi_lower_um,
        xi_upper_um,
        alpha,
    }
}

fn xi_stability_interval_um(k_values: &[f64], whitened_power: &[f64]) -> Option<[f64; 2]> {
    let peak = whitened_power
        .iter()
        .copied()
        .filter(|value| value.is_finite())
        .fold(f64::NEG_INFINITY, f64::max);
    if !peak.is_finite() || peak <= 0.0 {
        return None;
    }
    let threshold = peak * 0.95;
    let mut min_xi = f64::INFINITY;
    let mut max_xi = f64::NEG_INFINITY;
    for (k, power) in k_values.iter().copied().zip(whitened_power.iter().copied()) {
        if k > 0.0 && k.is_finite() && power.is_finite() && power >= threshold {
            let xi = 2.0 * std::f64::consts::PI / k;
            min_xi = min_xi.min(xi);
            max_xi = max_xi.max(xi);
        }
    }
    (min_xi.is_finite() && max_xi.is_finite()).then_some([min_xi, max_xi])
}

fn low_k_log_slope(k_values: &[f64], powers: &[f64]) -> Option<f64> {
    if k_values.len() != powers.len() || k_values.len() < 2 {
        return None;
    }
    let pairs = k_values
        .iter()
        .copied()
        .zip(powers.iter().copied())
        .filter(|(k, p)| *k > 0.0 && *p > 0.0 && k.is_finite() && p.is_finite())
        .map(|(k, p)| (k.ln(), p.ln()))
        .collect::<Vec<_>>();
    if pairs.len() < 2 {
        return None;
    }
    let sums = CenteredSums::new(&pairs);
    (sums.xx > 0.0).then_some(sums.xy / sums.xx)
}

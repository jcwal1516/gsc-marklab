use crate::{GraphError, GraphSpectrum};

pub(crate) fn spectral_filter(spectrum: &GraphSpectrum, response: impl Fn(f64) -> f64) -> Vec<f64> {
    let signal = linear_combination(&spectrum.eigenvectors_by_mode, &spectrum.coefficients);
    spectral_filter_signal(spectrum, &signal, response)
}

pub(crate) fn spectral_filter_signal(
    spectrum: &GraphSpectrum,
    signal: &[f64],
    response: impl Fn(f64) -> f64,
) -> Vec<f64> {
    let coefficients = matrix_vector(&spectrum.eigenvectors_by_mode, signal);
    let size = coefficients.len();
    (0..size)
        .map(|node| {
            spectrum
                .eigenvalues
                .iter()
                .zip(&spectrum.eigenvectors_by_mode)
                .zip(&coefficients)
                .map(|((eigenvalue, mode), coefficient)| {
                    response(*eigenvalue) * coefficient * mode[node]
                })
                .sum()
        })
        .collect()
}

pub(crate) fn chebyshev_apply(
    scaled_matrix: &[Vec<f64>],
    input: &[f64],
    coefficients: &[f64],
) -> Result<Vec<f64>, GraphError> {
    let size = input.len();
    if size == 0
        || scaled_matrix.len() != size
        || scaled_matrix
            .iter()
            .any(|row| row.len() != size || row.iter().any(|value| !value.is_finite()))
        || input.iter().any(|value| !value.is_finite())
        || coefficients.is_empty()
        || coefficients.iter().any(|value| !value.is_finite())
    {
        return Err(GraphError::Invalid(
            "Chebyshev apply requires finite square matrix, aligned vector, and coefficients"
                .into(),
        ));
    }
    chebyshev_recurrence(
        input,
        coefficients,
        |vector| matrix_vector(scaled_matrix, vector),
        "Chebyshev recurrence produced non-finite output",
    )
}

pub(crate) fn chebyshev_recurrence(
    input: &[f64],
    coefficients: &[f64],
    mut matrix_vector: impl FnMut(&[f64]) -> Vec<f64>,
    non_finite_message: &'static str,
) -> Result<Vec<f64>, GraphError> {
    let mut previous = input.to_vec();
    let mut output = previous
        .iter()
        .map(|value| 0.5 * coefficients[0] * value)
        .collect::<Vec<_>>();
    if coefficients.len() > 1 {
        let mut current = matrix_vector(input);
        for (target, value) in output.iter_mut().zip(&current) {
            *target += coefficients[1] * value;
        }
        for &coefficient in coefficients.iter().skip(2) {
            let product = matrix_vector(&current);
            let next = product
                .iter()
                .zip(&previous)
                .map(|(product, previous)| 2.0 * product - previous)
                .collect::<Vec<_>>();
            for (target, value) in output.iter_mut().zip(&next) {
                *target += coefficient * value;
            }
            previous = current;
            current = next;
        }
    }
    if output.iter().any(|value| !value.is_finite()) {
        return Err(GraphError::Numerical(non_finite_message.into()));
    }
    Ok(output)
}

pub(crate) fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(left, right)| left * right)
        .sum()
}

pub(crate) fn matrix_vector(matrix: &[Vec<f64>], vector: &[f64]) -> Vec<f64> {
    matrix.iter().map(|row| dot(row, vector)).collect()
}

pub(crate) fn matrix_multiply(left: &[Vec<f64>], right: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let columns = right.first().map_or(0, Vec::len);
    left.iter()
        .map(|row| {
            (0..columns)
                .map(|column| {
                    row.iter()
                        .zip(right)
                        .map(|(value, right_row)| value * right_row[column])
                        .sum()
                })
                .collect()
        })
        .collect()
}

pub(crate) fn matrix_max_abs(matrix: &[Vec<f64>]) -> f64 {
    matrix
        .iter()
        .flatten()
        .map(|value| value.abs())
        .fold(0.0_f64, f64::max)
}

pub(crate) fn linear_combination(columns: &[Vec<f64>], coefficients: &[f64]) -> Vec<f64> {
    let mut result = vec![0.0; columns[0].len()];
    for (column, coefficient) in columns.iter().zip(coefficients) {
        for (value, basis) in result.iter_mut().zip(column) {
            *value += coefficient * basis;
        }
    }
    result
}

pub(crate) struct HeatApproximation {
    pub(crate) order: usize,
    pub(crate) coefficients: Vec<f64>,
    pub(crate) estimated_tail_bound: f64,
    pub(crate) verified_grid_error: f64,
}

pub(crate) fn select_heat_approximation(
    time: f64,
    lambda_max: f64,
    maximum_order: usize,
    tolerance: f64,
) -> Option<HeatApproximation> {
    let reference_order = (maximum_order + 32).clamp(64, 512);
    let reference = heat_chebyshev_coefficients(time, lambda_max, reference_order);
    (1..=maximum_order).find_map(|order| {
        let coefficients = reference[..=order].to_vec();
        let estimated_tail_bound = reference[(order + 1)..]
            .iter()
            .map(|value| value.abs())
            .sum::<f64>();
        let verified_grid_error = heat_grid_error(time, lambda_max, &coefficients, 4_097);
        (estimated_tail_bound <= tolerance && verified_grid_error <= tolerance).then_some(
            HeatApproximation {
                order,
                coefficients,
                estimated_tail_bound,
                verified_grid_error,
            },
        )
    })
}

fn heat_chebyshev_coefficients(time: f64, lambda_max: f64, order: usize) -> Vec<f64> {
    let samples = (8 * (order + 1)).max(1_024);
    (0..=order)
        .map(|degree| {
            2.0 / samples as f64
                * (0..samples)
                    .map(|sample| {
                        let theta = std::f64::consts::PI * (sample as f64 + 0.5) / samples as f64;
                        let eigenvalue = lambda_max * (theta.cos() + 1.0) / 2.0;
                        (-time * eigenvalue).exp() * (degree as f64 * theta).cos()
                    })
                    .sum::<f64>()
        })
        .collect()
}

fn heat_grid_error(time: f64, lambda_max: f64, coefficients: &[f64], points: usize) -> f64 {
    (0..points)
        .map(|index| {
            let scaled = -1.0 + 2.0 * index as f64 / (points - 1) as f64;
            let eigenvalue = lambda_max * (scaled + 1.0) / 2.0;
            let mut previous = 1.0;
            let mut approximation = 0.5 * coefficients[0];
            if coefficients.len() > 1 {
                let mut current = scaled;
                approximation += coefficients[1] * current;
                for coefficient in coefficients.iter().skip(2) {
                    let next = 2.0 * scaled * current - previous;
                    approximation += coefficient * next;
                    previous = current;
                    current = next;
                }
            }
            (approximation - (-time * eigenvalue).exp()).abs()
        })
        .fold(0.0_f64, f64::max)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_coefficient_rejects_non_finite_output() {
        let error = chebyshev_apply(&[vec![0.0]], &[f64::MAX], &[4.0])
            .expect_err("overflowed output must be rejected");
        assert!(matches!(error, GraphError::Numerical(_)));
    }
}

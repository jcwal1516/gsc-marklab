use crate::Spatial3dError;

const IDENTITY: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

pub(crate) fn metric_or_identity(anisotropy: Option<[[f64; 3]; 3]>) -> [[f64; 3]; 3] {
    anisotropy.unwrap_or(IDENTITY)
}

pub(crate) fn validated_metric(
    anisotropy: Option<[[f64; 3]; 3]>,
) -> Result<[[f64; 3]; 3], Spatial3dError> {
    let metric = metric_or_identity(anisotropy);
    validate_spd(metric)?;
    Ok(metric)
}

pub(crate) fn metric_name(anisotropy: Option<[[f64; 3]; 3]>) -> &'static str {
    if anisotropy.is_some() {
        "anisotropic_mahalanobis_physical_um"
    } else {
        "euclidean_physical_um"
    }
}

fn validate_spd(matrix: [[f64; 3]; 3]) -> Result<(), Spatial3dError> {
    if matrix.iter().flatten().any(|value| !value.is_finite()) {
        return Err(Spatial3dError::Invalid(
            "anisotropy matrix must be finite".into(),
        ));
    }
    for (row_index, row) in matrix.iter().enumerate() {
        for (column_index, value) in row.iter().take(row_index).enumerate() {
            if (*value - matrix[column_index][row_index]).abs() > 1.0e-10 {
                return Err(Spatial3dError::Invalid(
                    "anisotropy matrix must be symmetric".into(),
                ));
            }
        }
    }
    if cholesky_diagonal(matrix)
        .iter()
        .any(|pivot| !pivot.is_finite() || *pivot <= 0.0)
    {
        return Err(Spatial3dError::Invalid(
            "anisotropy matrix must be positive definite".into(),
        ));
    }
    Ok(())
}

fn cholesky_diagonal(matrix: [[f64; 3]; 3]) -> [f64; 3] {
    let l00 = matrix[0][0].sqrt();
    let l10 = matrix[1][0] / l00;
    let l20 = matrix[2][0] / l00;
    let l11 = (matrix[1][1] - l10 * l10).sqrt();
    let l21 = (matrix[2][1] - l20 * l10) / l11;
    let l22 = (matrix[2][2] - l20 * l20 - l21 * l21).sqrt();
    [l00, l11, l22]
}

pub(crate) fn metric_ball_scale(matrix: [[f64; 3]; 3]) -> Result<f64, Spatial3dError> {
    let [l00, l11, l22] = cholesky_diagonal(matrix);
    let scale = l00 * l11 * l22;
    if !scale.is_finite() || scale <= 0.0 {
        return Err(Spatial3dError::Numerical(
            "anisotropy determinant is nonpositive or non-finite".into(),
        ));
    }
    Ok(scale)
}

pub(crate) fn metric_is_identity(matrix: [[f64; 3]; 3]) -> bool {
    matrix == IDENTITY
}

pub(crate) fn l3_um(k: f64, metric_ball_scale: f64) -> f64 {
    (3.0 * metric_ball_scale * k / (4.0 * std::f64::consts::PI)).cbrt()
}

pub(crate) fn subtract(right: [f64; 3], left: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|axis| right[axis] - left[axis])
}

pub(crate) fn distance(
    displacement: [f64; 3],
    metric: [[f64; 3]; 3],
    non_finite_message: &'static str,
) -> Result<f64, Spatial3dError> {
    let transformed = metric.map(|row| {
        row.iter()
            .zip(displacement)
            .map(|(coefficient, value)| coefficient * value)
            .sum::<f64>()
    });
    let squared = displacement
        .iter()
        .zip(transformed)
        .map(|(left, right)| left * right)
        .sum::<f64>();
    if !squared.is_finite() || squared < 0.0 {
        return Err(Spatial3dError::Numerical(non_finite_message.into()));
    }
    Ok(squared.sqrt())
}

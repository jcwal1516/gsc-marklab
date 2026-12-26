//! Scaling the tolerance by each feature's own magnitude preserves inactivity across units.
//! An inactive feature standardizes to zero even on held-out rows. Keep this rule in sync
//! with `workers/python/marklab_worker_support/standardization.py`.

pub(crate) const INACTIVE_FEATURE_TOLERANCE: f64 = 1e-12;

/// Callers must check finiteness separately. An infinite spread can pass at infinite magnitude.
pub(crate) fn is_inactive(values: impl IntoIterator<Item = f64>, centre: f64) -> bool {
    let mut spread = 0.0_f64;
    let mut magnitude = 0.0_f64;
    for value in values {
        let deviation = (value - centre).abs();
        if deviation.is_nan() {
            return false;
        }
        spread = spread.max(deviation);
        magnitude = magnitude.max(value.abs());
    }
    spread <= INACTIVE_FEATURE_TOLERANCE * magnitude
}

pub(crate) fn standardize(
    values: &[f64],
    means: &[f64],
    sds: &[f64],
    inactive: &[bool],
) -> Vec<f64> {
    values
        .iter()
        .zip(means)
        .zip(sds)
        .zip(inactive)
        .map(|(((value, mean), sd), inactive)| if *inactive { 0.0 } else { (value - mean) / sd })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::is_inactive;

    #[test]
    fn inactive_rule_threshold_table() {
        let cases: [(&str, &[f64], bool); 9] = [
            ("exactly constant", &[3.0, 3.0, 3.0], true),
            ("spread 1e-13 at magnitude 1", &[1.0, 1.0 + 1e-13], true),
            ("spread 1e-11 at magnitude 1", &[1.0, 1.0 + 1e-11], false),
            ("spread 1e-6 at magnitude 1e9", &[1e9, 1e9 + 1e-6], true),
            ("spread 1e-2 at magnitude 1e9", &[1e9, 1e9 + 1e-2], false),
            ("all zeros", &[0.0, 0.0, 0.0], true),
            (
                "relative spread 0.5 at magnitude 1e-100",
                &[1e-100, 1.5e-100],
                false,
            ),
            (
                "exactly constant at magnitude 1e-100",
                &[1e-100, 1e-100, 1e-100],
                true,
            ),
            (
                "relative spread 1e-13 at magnitude 1e-100",
                &[1e-100, 1e-100 * (1.0 + 1e-13)],
                true,
            ),
        ];
        for (label, values, expected) in cases {
            let centre = values.iter().sum::<f64>() / values.len() as f64;
            assert_eq!(
                is_inactive(values.iter().copied(), centre),
                expected,
                "{label}"
            );
        }
        assert!(!is_inactive([1.0, f64::INFINITY], f64::INFINITY));
    }
}

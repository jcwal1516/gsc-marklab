//! The one rule for a feature that does not vary on the rows a standardization is fitted to.
//!
//! A feature is inactive in a fit when every fitting value lies within
//! `INACTIVE_FEATURE_TOLERANCE × max |x|` of the centre the fit uses. The rule is relative to
//! the feature's own magnitude, so it does not depend on the unit the feature is expressed in;
//! an exactly constant feature, including an all-zero one, is inactive. An inactive feature
//! standardizes to exactly zero for every row of that fit, fitting and held-out alike, and is
//! left out of estimation. The Python workers apply the same rule from
//! `workers/python/marklab_worker_support/standardization.py`.

/// Relative tolerance of the inactive-feature rule.
pub(crate) const INACTIVE_FEATURE_TOLERANCE: f64 = 1e-12;

/// Whether `values` are all within the inactive-feature tolerance of `centre`.
///
/// A non-finite deviation is never inactive, so the caller's own finiteness checks still apply.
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

#[cfg(test)]
mod tests {
    use super::is_inactive;

    /// The same cases, with the same answers, as `tests/python/test_standardization.py`.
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

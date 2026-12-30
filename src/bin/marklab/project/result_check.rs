use std::io;

pub(super) fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

pub(super) fn positive_unit_interval(value: f64) -> bool {
    value.is_finite() && value > 0.0 && value <= 1.0
}

/// Whether `value` is `k / (permutations + 1)` for a whole `k` from 1 to `permutations + 1`.
pub(super) fn is_permutation_p_value(value: f64, permutations: usize) -> bool {
    // WHY: 1/49 * 49 is below 1 in binary floating point.
    let count = value * (permutations as f64 + 1.0);
    positive_unit_interval(value) && count >= 1.0 - 1e-9 && (count - count.round()).abs() <= 1e-9
}

/// `+0.0` equals `-0.0`, and NaN equals nothing.
pub(super) fn within_one_ulp(left: f64, right: f64) -> bool {
    left == right
        || (left.is_finite()
            && right.is_finite()
            && left.is_sign_negative() == right.is_sign_negative()
            && left.to_bits().abs_diff(right.to_bits()) <= 1)
}

#[cfg(test)]
mod tests {
    use super::{is_permutation_p_value, within_one_ulp};

    #[test]
    fn permutation_p_values_are_whole_counts_over_the_number_of_statistics() {
        for count in 1..=49 {
            assert!(
                is_permutation_p_value(f64::from(count) / 49.0, 48),
                "{count}"
            );
        }
        for value in [
            0.0,
            0.5 / 49.0,
            1.5 / 49.0,
            50.0 / 49.0,
            -1.0 / 49.0,
            f64::NAN,
        ] {
            assert!(!is_permutation_p_value(value, 48), "{value}");
        }
    }

    #[test]
    fn one_ulp_is_accepted_but_not_two() {
        let value = 0.118_797_598_885_150_87_f64;
        assert!(within_one_ulp(value, f64::from_bits(value.to_bits() - 1)));
        assert!(!within_one_ulp(value, f64::from_bits(value.to_bits() - 2)));
        assert!(within_one_ulp(0.0, -0.0));
        assert!(!within_one_ulp(f64::NAN, f64::NAN));
    }
}

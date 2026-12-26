use std::io;

pub(super) fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

pub(super) fn positive_unit_interval(value: f64) -> bool {
    value.is_finite() && value > 0.0 && value <= 1.0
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
    use super::within_one_ulp;

    #[test]
    fn one_ulp_is_accepted_but_not_two() {
        let value = 0.118_797_598_885_150_87_f64;
        assert!(within_one_ulp(value, f64::from_bits(value.to_bits() - 1)));
        assert!(!within_one_ulp(value, f64::from_bits(value.to_bits() - 2)));
        assert!(within_one_ulp(0.0, -0.0));
        assert!(!within_one_ulp(f64::NAN, f64::NAN));
    }
}

use std::io;

use marklab_data::MeasurementStatus;

pub(crate) fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

pub(crate) fn invalid_owned(error: impl std::fmt::Display) -> io::Error {
    invalid(error.to_string())
}

pub(crate) fn unit_interval(value: f64) -> bool {
    value.is_finite() && (0.0..=1.0).contains(&value)
}

pub(crate) fn nearly_equal(left: f64, right: f64) -> bool {
    left == right
        || (left.is_finite()
            && right.is_finite()
            && (left - right).abs() <= 16.0 * f64::EPSILON * left.abs().max(right.abs()).max(1.0))
}

pub(crate) fn parse_status(value: &str) -> io::Result<MeasurementStatus> {
    crate::measurement_status_wire::parse(value)
        .ok_or_else(|| invalid("invalid measurement status"))
}

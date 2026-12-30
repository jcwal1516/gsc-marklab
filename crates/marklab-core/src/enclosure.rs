/// Interval that holds the exact value of a computed statistic.
///
/// Relabelings that tie in exact arithmetic add the same terms in another order and round
/// apart, so a tail count treats statistics as tied when their intervals overlap. Derive each
/// error from the magnitudes that were summed. A small difference of large sums keeps the
/// error of the large sums.
#[derive(Clone, Copy, Debug)]
pub struct Enclosure {
    lower: f64,
    upper: f64,
}

impl Enclosure {
    /// A value computed with at most this absolute error.
    pub fn around(value: f64, error: f64) -> Self {
        Self {
            lower: value - error,
            upper: value + error,
        }
    }

    /// A squared norm whose square root has at most this absolute error.
    pub fn squared_norm(square: f64, norm_error: f64) -> Self {
        let norm = square.sqrt();
        Self {
            lower: (norm - norm_error).max(0.0).powi(2),
            upper: (norm + norm_error).powi(2),
        }
    }

    /// Quotient by a nonnegative denominator. It is unbounded if the denominator may be zero.
    pub fn quotient(
        numerator: f64,
        numerator_error: f64,
        denominator: f64,
        denominator_error: f64,
    ) -> Self {
        let least = numerator - numerator_error;
        let most = numerator + numerator_error;
        let smallest = (denominator - denominator_error).max(0.0);
        let largest = denominator + denominator_error;
        Self {
            lower: least / if least < 0.0 { smallest } else { largest },
            upper: most / if most > 0.0 { smallest } else { largest },
        }
    }

    pub fn abs(self) -> Self {
        Self {
            lower: self.lower.max(-self.upper).max(0.0),
            upper: self.upper.max(-self.lower),
        }
    }

    /// Interval of the larger of two statistics.
    pub fn max(self, other: Self) -> Self {
        Self {
            lower: self.lower.max(other.lower),
            upper: self.upper.max(other.upper),
        }
    }

    pub fn upper(self) -> f64 {
        self.upper
    }

    /// Whether this statistic exceeds or ties `observed`.
    pub fn at_least(self, observed: Self) -> bool {
        self.upper >= observed.lower
    }

    /// Whether this statistic is below or ties `observed`.
    pub fn at_most(self, observed: Self) -> bool {
        self.lower <= observed.upper
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_spread_lost_to_rounding_ties_other_exact_fits_but_no_ordinary_statistic() {
        let error = 1.0e-15;
        let exact_fit = Enclosure::quotient(2.0, error, 1.0e-16, error);
        let other_exact_fit = Enclosure::quotient(1.0, error, 0.0, error);
        let ordinary = Enclosure::quotient(2.0, error, 0.5, error);
        assert!(exact_fit.at_least(other_exact_fit) && exact_fit.at_most(other_exact_fit));
        assert!(exact_fit.at_least(ordinary) && !exact_fit.at_most(ordinary));
        assert!(!ordinary.at_least(exact_fit) && ordinary.at_most(exact_fit));

        let negative = Enclosure::quotient(-2.0, error, 1.0e-16, error);
        assert!(!negative.at_least(ordinary) && negative.abs().at_least(exact_fit));
    }
}

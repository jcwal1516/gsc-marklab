//! Shared resource and inference rules for spatial estimators.

use crate::spatial::{
    ClassicalSpatialLimits, InhomogeneousSpatialLimits, IsotropicSpatialLimits,
    PiecewiseCompartmentSpatialLimits, TranslationSpatialLimits,
};

/// Keep the positional constructor for existing callers. Internal callers can name
/// every ceiling in a struct literal and apply the same check with `checked`.
macro_rules! impl_spatial_limits {
    ($limits:ident, $error:ident, $($field:ident),+ $(,)?) => {
        impl $limits {
            /// Construct limits, requiring every resource ceiling to be positive.
            #[allow(clippy::too_many_arguments)]
            pub fn new($($field: usize),+) -> Result<Self, $error> {
                Self { $($field),+ }.checked()
            }

            pub(crate) fn checked(self) -> Result<Self, $error> {
                if [$(self.$field),+].contains(&0) {
                    return Err($error::InvalidResourceLimit);
                }
                Ok(self)
            }
        }
    };
}

pub(crate) use impl_spatial_limits;

/// Project an estimator's ceilings onto the common geometry and sampling work.
/// Callers validate the projection in their original error order.
pub(crate) trait GeometryLimits: Copy {
    fn geometry_limits(self) -> ClassicalSpatialLimits;
}

macro_rules! geometry_limits {
    ($limits:ty, $draws:ident) => {
        impl GeometryLimits for $limits {
            fn geometry_limits(self) -> ClassicalSpatialLimits {
                ClassicalSpatialLimits {
                    maximum_points: self.maximum_points,
                    maximum_radii: self.maximum_radii,
                    maximum_pair_visits: self.maximum_pair_visits,
                    maximum_csr_draws: self.$draws,
                    maximum_retained_bytes: self.maximum_retained_bytes,
                }
            }
        }
    };
}

geometry_limits!(IsotropicSpatialLimits, maximum_csr_draws);
geometry_limits!(TranslationSpatialLimits, maximum_csr_draws);
geometry_limits!(InhomogeneousSpatialLimits, maximum_null_draws);
geometry_limits!(PiecewiseCompartmentSpatialLimits, maximum_null_draws);

pub(crate) fn valid_kl_radii(radii: &[f64]) -> bool {
    radii
        .iter()
        .all(|&r| r.is_finite() && r > 0.0 && (std::f64::consts::PI * r * r).is_finite())
        && radii.windows(2).all(|pair| pair[0] < pair[1])
}

pub(crate) fn valid_pair_radii(radii: &[f64], bandwidth: f64) -> bool {
    radii.iter().all(|&r| {
        r.is_finite()
            && r > bandwidth
            && (r + bandwidth).is_finite()
            && (std::f64::consts::TAU * r).is_finite()
    }) && radii.windows(2).all(|pair| pair[0] < pair[1])
}

fn valid_controls(simulations: usize, alpha: f64) -> bool {
    simulations > 0 && alpha.is_finite() && alpha > 0.0 && alpha < 1.0
}

/// The standard-border pair, nearest-space and intensity designs use saturating
/// arithmetic for the observed curve. The checked CSR designs below reject overflow.
pub(crate) fn resolvable_inference(simulations: usize, alpha: f64) -> bool {
    valid_controls(simulations, alpha) && (simulations.saturating_add(1) as f64) * alpha >= 1.0
}

pub(crate) enum CsrCurve {
    Kl,
    PairCorrelation { bandwidth_um: f64 },
}

impl CsrCurve {
    pub(crate) fn validate<E>(
        self,
        radii_um: &[f64],
        maximum_radii: usize,
        simulations: usize,
        alpha: f64,
        invalid: impl Fn(String) -> E,
        overflow: E,
    ) -> Result<(), E> {
        if radii_um.is_empty() || radii_um.len() > maximum_radii {
            return Err(invalid(
                "radius count must be within the configured positive bound".into(),
            ));
        }
        match self {
            Self::Kl => {
                if !valid_kl_radii(radii_um) {
                    return Err(invalid("radii must be finite, positive, strictly increasing, and support finite pi-r-squared output".into()));
                }
            }
            Self::PairCorrelation { bandwidth_um } => {
                if !bandwidth_um.is_finite() || bandwidth_um <= 0.0 {
                    return Err(invalid("pair bandwidth must be positive and finite".into()));
                }
                if !valid_pair_radii(radii_um, bandwidth_um) {
                    return Err(invalid("radii must be finite, strictly increasing, greater than bandwidth, and support finite normalization".into()));
                }
            }
        }
        if !valid_controls(simulations, alpha) {
            return Err(invalid(
                "simulations must be positive and alpha must be finite in (0, 1)".into(),
            ));
        }
        let curve_count = simulations.checked_add(1).ok_or(overflow)?;
        if curve_count as f64 * alpha < 1.0 {
            return Err(invalid(
                "(simulations + 1) * alpha must be at least one".into(),
            ));
        }
        Ok(())
    }
}

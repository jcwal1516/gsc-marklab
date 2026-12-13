//! Stored JSON form of the random-labeling mark-curve results.
//!
//! The categorical pair, probability pair, continuous mark-correlation and mark-weighted K
//! nodes store their results as content-addressed JSON, so the stored field names, field order
//! and number formatting are fixed. Each public result type is mirrored by a wire struct that
//! [`mirror!`] declares, together with both conversions, from one list of its fields. Decoding
//! parses the whole artifact into the wire structs first and then rebuilds the public values in
//! stored field order through their validating constructors, so a rejected artifact fails with
//! the `InvalidData` error of its first invalid field.

use std::{io, str::FromStr};

use marklab_data::{CoordinateFrameId, MeasurementStatus};
use marklab_project::ContentDigest;
use serde::{Deserialize, Serialize};

use crate::{
    marks::{
        CategoricalPairComponentInference, CategoricalPairGeometrySummary, CategoricalPairLimits,
        ContinuousMarkCorrelationComponentInference, ContinuousMarkCorrelationGeometrySummary,
        ContinuousMarkCorrelationLimits, MarkWeightedKComponentInference, MarkWeightedKLimits,
        ProbabilityPairComponentInference, ProbabilityPairGeometrySummary, ProbabilityPairLimits,
        ScalarMarkId,
    },
    measurement_status_wire::name as status_name,
    result_vocabulary::{
        EdgeCorrection, MarkNormalization, MarkNullModel, MarkPermutationUnit,
        MultiplicityCorrection, ProbabilityContributionMode, WeightFunction,
    },
    spatial::ClassicalWindowSummary,
    workflow_codec::{invalid, invalid_owned, parse_status, unit_interval},
};

/// A public result value and the form it takes in a stored artifact.
pub(crate) trait Stored: Sized {
    /// Serde form written to and parsed from the artifact.
    type Wire;
    /// The stored form of this value.
    fn store(&self) -> Self::Wire;
    /// Rebuild the value from its parsed stored form, rejecting invalid content.
    fn load(wire: Self::Wire) -> io::Result<Self>;
}

/// Declare the wire struct `$wire` with the listed stored fields and implement [`Stored`] for
/// each listed public type through it. A result names its stored `format`, which is written
/// first and checked before any field is rebuilt.
macro_rules! mirror {
    ($wire:ident $fields:tt for $public:ident, format $format:literal else $error:literal) => {
        $crate::mark_curve_wire::mirror!(@struct $wire [format] $fields);
        $crate::mark_curve_wire::mirror!(@impl $wire $public [format $format, $error] $fields);
    };
    ($wire:ident $fields:tt for $($public:ident),+) => {
        $crate::mark_curve_wire::mirror!(@struct $wire [] $fields);
        $($crate::mark_curve_wire::mirror!(@impl $wire $public [] $fields);)+
    };
    (@struct $wire:ident [$($tag:ident)?] {
        $($(#[$attr:meta])* $field:ident: $type:ty),* $(,)?
    }) => {
        #[derive(serde::Deserialize, serde::Serialize)]
        #[serde(deny_unknown_fields)]
        pub(crate) struct $wire {
            $($tag: String,)?
            $($(#[$attr])* $field: <$type as $crate::mark_curve_wire::Stored>::Wire,)*
        }
    };
    (@impl $wire:ident $public:ident [$($tag:ident $format:literal, $error:literal)?] {
        $($(#[$attr:meta])* $field:ident: $type:ty),* $(,)?
    }) => {
        impl $crate::mark_curve_wire::Stored for $public {
            type Wire = $wire;

            fn store(&self) -> $wire {
                $wire {
                    $($tag: $format.into(),)?
                    $($field: $crate::mark_curve_wire::Stored::store(&self.$field),)*
                }
            }

            fn load(wire: $wire) -> std::io::Result<Self> {
                $(if wire.$tag != $format {
                    return Err($crate::workflow_codec::invalid($error));
                })?
                Ok(Self {
                    $($field: $crate::mark_curve_wire::Stored::load(wire.$field)?,)*
                })
            }
        }
    };
}
pub(crate) use mirror;

/// Store a fieldless enum as one of the listed names; any other name fails with `$error`.
macro_rules! stored_names {
    ($type:ident else $error:literal { $($variant:ident => $name:literal),+ $(,)? }) => {
        impl $crate::mark_curve_wire::Stored for $type {
            type Wire = String;

            fn store(&self) -> String {
                match self {
                    $(Self::$variant => $name,)+
                }
                .into()
            }

            fn load(wire: String) -> std::io::Result<Self> {
                match wire.as_str() {
                    $($name => Ok(Self::$variant),)+
                    _ => Err($crate::workflow_codec::invalid($error)),
                }
            }
        }
    };
}
pub(crate) use stored_names;

/// Values stored exactly as they are held.
macro_rules! stored_as_is {
    ($($type:ty),+ $(,)?) => {$(
        impl Stored for $type {
            type Wire = Self;

            fn store(&self) -> Self {
                self.clone()
            }

            fn load(wire: Self) -> io::Result<Self> {
                Ok(wire)
            }
        }
    )+};
}

stored_as_is!(
    bool,
    u64,
    usize,
    f64,
    String,
    ClassicalWindowSummary,
    EdgeCorrection,
    MarkNormalization,
    MarkNullModel,
    MarkPermutationUnit,
    MultiplicityCorrection,
    ProbabilityContributionMode,
    WeightFunction,
    marklab_cohort::InferenceAlternative,
);

impl<T: Stored> Stored for Option<T> {
    type Wire = Option<T::Wire>;

    fn store(&self) -> Self::Wire {
        self.as_ref().map(T::store)
    }

    fn load(wire: Self::Wire) -> io::Result<Self> {
        wire.map(T::load).transpose()
    }
}

impl<T: Stored> Stored for Vec<T> {
    type Wire = Vec<T::Wire>;

    fn store(&self) -> Self::Wire {
        self.iter().map(T::store).collect()
    }

    fn load(wire: Self::Wire) -> io::Result<Self> {
        wire.into_iter().map(T::load).collect()
    }
}

impl Stored for ScalarMarkId {
    type Wire = String;

    fn store(&self) -> String {
        self.as_str().into()
    }

    fn load(wire: String) -> io::Result<Self> {
        Self::new(wire).map_err(invalid_owned)
    }
}

impl Stored for CoordinateFrameId {
    type Wire = String;

    fn store(&self) -> String {
        self.as_str().into()
    }

    fn load(wire: String) -> io::Result<Self> {
        Self::new(wire).map_err(invalid_owned)
    }
}

impl Stored for ContentDigest {
    type Wire = String;

    fn store(&self) -> String {
        self.to_string()
    }

    fn load(wire: String) -> io::Result<Self> {
        Self::from_str(&wire).map_err(invalid_owned)
    }
}

impl Stored for MeasurementStatus {
    type Wire = String;

    fn store(&self) -> String {
        status_name(*self).into()
    }

    fn load(wire: String) -> io::Result<Self> {
        parse_status(&wire)
    }
}

/// Resource ceilings, stored alike by all four results and rebuilt through each type's
/// validating constructor.
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct LimitsWire {
    maximum_points: usize,
    maximum_radii: usize,
    maximum_directed_pairs: usize,
    maximum_permutation_pair_evaluations: usize,
    maximum_retained_bytes: usize,
}

macro_rules! stored_limits {
    ($($limits:ident),+) => {$(
        impl Stored for $limits {
            type Wire = LimitsWire;

            fn store(&self) -> LimitsWire {
                LimitsWire {
                    maximum_points: self.maximum_points,
                    maximum_radii: self.maximum_radii,
                    maximum_directed_pairs: self.maximum_directed_pairs,
                    maximum_permutation_pair_evaluations: self.maximum_permutation_pair_evaluations,
                    maximum_retained_bytes: self.maximum_retained_bytes,
                }
            }

            fn load(wire: LimitsWire) -> io::Result<Self> {
                Self {
                    maximum_points: wire.maximum_points,
                    maximum_radii: wire.maximum_radii,
                    maximum_directed_pairs: wire.maximum_directed_pairs,
                    maximum_permutation_pair_evaluations: wire.maximum_permutation_pair_evaluations,
                    maximum_retained_bytes: wire.maximum_retained_bytes,
                }
                .checked()
                .map_err(invalid_owned)
            }
        }
    )+};
}

stored_limits!(
    CategoricalPairLimits,
    ProbabilityPairLimits,
    ContinuousMarkCorrelationLimits,
    MarkWeightedKLimits
);

mirror! {
    ComponentWire {
        p_global: f64,
        erl_depth: f64,
        critical_depth: f64,
        eligible_radius_count: usize,
    } for CategoricalPairComponentInference, ProbabilityPairComponentInference,
        ContinuousMarkCorrelationComponentInference, MarkWeightedKComponentInference
}

/// Every stored component has one global p-value for its eligible radii.
pub(crate) fn validate_component<T: Stored<Wire = ComponentWire>>(
    value: Option<&T>,
    eligible: usize,
    permutations: usize,
    message: &'static str,
) -> io::Result<()> {
    match value.map(Stored::store) {
        Some(value)
            if eligible > 0
                && value.eligible_radius_count == eligible
                && unit_interval(value.p_global)
                && value.p_global >= 1.0 / permutations.saturating_add(1) as f64
                && unit_interval(value.erl_depth)
                && unit_interval(value.critical_depth) =>
        {
            Ok(())
        }
        None if eligible == 0 => Ok(()),
        _ => Err(invalid(message)),
    }
}

mirror! {
    GeometryWire {
        point_count: usize,
        directed_pair_count: usize,
        geometry_digest: ContentDigest,
        pair_plan_digest: ContentDigest,
        edge_correction: EdgeCorrection,
        estimated_storage_bytes: usize,
    } for CategoricalPairGeometrySummary, ProbabilityPairGeometrySummary,
        ContinuousMarkCorrelationGeometrySummary
}

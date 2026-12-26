use std::{fmt, sync::Arc};

use thiserror::Error;

use crate::identity::{identifier_violation, IdentifierViolation, MAX_ID_BYTES};

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum CoordinateIdentityKind {
    CoordinateFrame,
    Transform,
    Uncertainty,
}

impl fmt::Display for CoordinateIdentityKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::CoordinateFrame => "coordinate frame",
            Self::Transform => "transform",
            Self::Uncertainty => "uncertainty",
        })
    }
}

macro_rules! define_coordinate_id {
    ($name:ident, $kind:ident, $docs:literal) => {
        #[doc = $docs]
        #[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
        pub struct $name(Arc<str>);

        impl $name {
            pub fn new(value: impl AsRef<str>) -> Result<Self, CoordinateIdentityError> {
                validate_id(CoordinateIdentityKind::$kind, value.as_ref()).map(Self)
            }

            pub fn as_str(&self) -> &str {
                &self.0
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str(self.as_str())
            }
        }
    };
}

define_coordinate_id!(
    CoordinateFrameId,
    CoordinateFrame,
    "A named coordinate-frame identity."
);
define_coordinate_id!(
    TransformId,
    Transform,
    "A directed frame-transform identity."
);
define_coordinate_id!(
    UncertaintyId,
    Uncertainty,
    "A coordinate-uncertainty reference identity."
);

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum CoordinateIdentityError {
    #[error("{kind} ID must not be blank")]
    Blank { kind: CoordinateIdentityKind },
    #[error("{kind} ID has {byte_len} UTF-8 bytes, exceeding {MAX_ID_BYTES}")]
    TooLong {
        kind: CoordinateIdentityKind,
        byte_len: usize,
    },
    #[error("{kind} ID must not contain control characters")]
    ControlCharacter { kind: CoordinateIdentityKind },
    #[error("{kind} ID must not contain surrounding whitespace")]
    SurroundingWhitespace { kind: CoordinateIdentityKind },
}

fn validate_id(
    kind: CoordinateIdentityKind,
    value: &str,
) -> Result<Arc<str>, CoordinateIdentityError> {
    match identifier_violation(value) {
        None => Ok(Arc::from(value)),
        Some(IdentifierViolation::Blank) => Err(CoordinateIdentityError::Blank { kind }),
        Some(IdentifierViolation::TooLong(byte_len)) => {
            Err(CoordinateIdentityError::TooLong { kind, byte_len })
        }
        Some(IdentifierViolation::ControlCharacter) => {
            Err(CoordinateIdentityError::ControlCharacter { kind })
        }
        Some(IdentifierViolation::SurroundingWhitespace) => {
            Err(CoordinateIdentityError::SurroundingWhitespace { kind })
        }
    }
}

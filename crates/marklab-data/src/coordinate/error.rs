use marklab_core::{CoordinateFrameId, SectionId, TransformId, UncertaintyId};
use thiserror::Error;

use super::{
    frame::{CoordinateSpace, CoordinateUnit, SpatialDimension},
    serial::SerialSectionStatus,
};

#[derive(Clone, Debug, Error, PartialEq)]
#[non_exhaustive]
pub enum CoordinateError {
    #[error("coordinate frame {frame} has an invalid spatial-axis set")]
    InvalidAxisSet { frame: CoordinateFrameId },
    #[error("coordinate frame {frame} cannot use {unit:?} in {space:?} space")]
    UnitSpaceMismatch {
        frame: CoordinateFrameId,
        unit: CoordinateUnit,
        space: CoordinateSpace,
    },
    #[error("transform coefficient at index {index} must be finite")]
    NonFiniteTransformCoefficient {
        /// Zero-based row-major coefficient index.
        index: usize,
    },
    #[error("uncertainty {uncertainty} must have a finite non-negative radius when present")]
    InvalidUncertaintyRadius { uncertainty: UncertaintyId },
    #[error("coordinate frame {frame} is declared more than once")]
    DuplicateFrame { frame: CoordinateFrameId },
    #[error("uncertainty {uncertainty} is declared more than once")]
    DuplicateUncertainty { uncertainty: UncertaintyId },
    #[error("uncertainty {uncertainty} refers to missing frame {frame}")]
    MissingUncertaintyFrame {
        uncertainty: UncertaintyId,
        frame: CoordinateFrameId,
    },
    #[error("transform {transform} is declared more than once")]
    DuplicateTransform { transform: TransformId },
    #[error("transform {transform} refers to missing source frame {frame}")]
    MissingTransformSourceFrame {
        transform: TransformId,
        frame: CoordinateFrameId,
    },
    #[error("transform {transform} refers to missing target frame {frame}")]
    MissingTransformTargetFrame {
        transform: TransformId,
        frame: CoordinateFrameId,
    },
    #[error("transform {transform} maps frame {frame} to itself")]
    SelfTransform {
        transform: TransformId,
        frame: CoordinateFrameId,
    },
    #[error("transform {transform} has incompatible frame or matrix dimensions")]
    TransformDimensionMismatch { transform: TransformId },
    #[error("transform {transform} refers to missing uncertainty {uncertainty}")]
    MissingTransformUncertainty {
        transform: TransformId,
        uncertainty: UncertaintyId,
    },
    #[error(
        "transform {transform} uncertainty {uncertainty} uses frame {observed}, expected target frame {expected}"
    )]
    TransformUncertaintyFrameMismatch {
        transform: TransformId,
        uncertainty: UncertaintyId,
        expected: CoordinateFrameId,
        observed: CoordinateFrameId,
    },
    #[error("transform {transform} closes a cycle from {source_frame} to {target_frame}")]
    TransformCycle {
        /// First back-edge transform in declaration-order traversal.
        transform: TransformId,
        source_frame: CoordinateFrameId,
        target_frame: CoordinateFrameId,
    },
    #[error("coordinate frame {frame} is not registered")]
    MissingFrame { frame: CoordinateFrameId },
    #[error("coordinate frame {frame} is not a physical coordinate space")]
    SpaceMismatch { frame: CoordinateFrameId },
    #[error("coordinate frame {frame} is {observed:?}, expected {expected:?}")]
    DimensionMismatch {
        frame: CoordinateFrameId,
        expected: super::frame::SpatialDimension,
        observed: super::frame::SpatialDimension,
    },
    #[error("coordinate in frame {frame} has a non-finite value at index {index}")]
    NonFiniteCoordinate {
        frame: CoordinateFrameId,
        /// Zero-based coordinate index.
        index: usize,
    },
    #[error("transform {transform} is not registered")]
    MissingTransform { transform: TransformId },
    #[error(
        "transform {transform} starts at frame {observed}, but the chain is at frame {expected}"
    )]
    ChainSourceMismatch {
        transform: TransformId,
        expected: CoordinateFrameId,
        observed: CoordinateFrameId,
    },
    #[error("serial-section placement coefficient at index {index} must be finite")]
    NonFiniteSerialSectionPlacementCoefficient {
        /// Zero-based row-major coefficient index.
        index: usize,
    },
    #[error("serial section {section} must have a finite Z center")]
    InvalidSerialSectionZ { section: SectionId },
    #[error("serial section {section} must have a finite positive thickness")]
    InvalidSerialSectionThickness { section: SectionId },
    #[error("serial section {section} has an invalid {status:?} placement state")]
    SerialSectionStateMismatch {
        section: SectionId,
        status: SerialSectionStatus,
    },
    #[error("serial-section series for volume {volume} must not be empty")]
    EmptySerialSectionSeries { volume: CoordinateFrameId },
    #[error("serial section {section} is declared more than once")]
    DuplicateSerialSection { section: SectionId },
    #[error(
        "serial section {section} has ordinal {observed}, expected consecutive ordinal {expected}"
    )]
    NonConsecutiveSerialSectionOrdinal {
        section: SectionId,
        expected: u32,
        observed: u32,
    },
    #[error("serial section {section} has the maximum ordinal and cannot have a successor")]
    SerialSectionOrdinalOverflow { section: SectionId },
    #[error(
        "serial section {section} has Z center {observed_z}, which does not follow {previous_z}"
    )]
    NonIncreasingSerialSectionZ {
        section: SectionId,
        previous_z: f64,
        observed_z: f64,
    },
    #[error("serial-section series refers to missing volume frame {volume}")]
    MissingSerialSectionVolumeFrame { volume: CoordinateFrameId },
    #[error("serial-section volume frame {volume} is {observed:?}, expected Three")]
    SerialSectionVolumeDimensionMismatch {
        volume: CoordinateFrameId,
        observed: SpatialDimension,
    },
    #[error("serial-section volume frame {volume} must be physical")]
    SerialSectionVolumeSpaceMismatch { volume: CoordinateFrameId },
    #[error("volume frame {volume} has more than one serial-section series")]
    DuplicateSerialSectionSeries { volume: CoordinateFrameId },
    #[error("serial section {section} refers to missing source frame {frame}")]
    MissingSerialSectionSourceFrame {
        section: SectionId,
        frame: CoordinateFrameId,
    },
    #[error("serial section {section} source frame {frame} is {observed:?}, expected Two")]
    SerialSectionSourceDimensionMismatch {
        section: SectionId,
        frame: CoordinateFrameId,
        observed: SpatialDimension,
    },
    #[error("serial section {section} source frame {frame} must be physical")]
    SerialSectionSourceSpaceMismatch {
        section: SectionId,
        frame: CoordinateFrameId,
    },
    #[error(
        "serial section {section} source frame {source_frame} uses {source_unit:?}, but volume {volume} uses {volume_unit:?}"
    )]
    SerialSectionUnitMismatch {
        section: SectionId,
        source_frame: CoordinateFrameId,
        volume: CoordinateFrameId,
        source_unit: CoordinateUnit,
        volume_unit: CoordinateUnit,
    },
    #[error("serial section {section} refers to missing uncertainty {uncertainty}")]
    MissingSerialSectionUncertainty {
        section: SectionId,
        uncertainty: UncertaintyId,
    },
    #[error(
        "serial section {section} uncertainty {uncertainty} uses frame {observed}, expected volume {expected}"
    )]
    SerialSectionUncertaintyFrameMismatch {
        section: SectionId,
        uncertainty: UncertaintyId,
        expected: CoordinateFrameId,
        observed: CoordinateFrameId,
    },
    #[error("serial section {section} is not registered")]
    MissingSerialSection { section: SectionId },
    #[error("serial section {section} has no placement")]
    SerialSectionNotPlaced { section: SectionId },
    #[error("serial section {section} requires coordinate frame {expected}, observed {observed}")]
    SerialSectionCoordinateFrameMismatch {
        section: SectionId,
        expected: CoordinateFrameId,
        observed: CoordinateFrameId,
    },
}

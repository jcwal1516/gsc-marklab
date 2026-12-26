mod compartment;
mod construction;
mod model;
mod offset;
mod queries;
mod rings;
mod study_clip;
mod topology;
mod translation;
mod visible_arc;

pub use compartment::{
    BinaryCompartmentPartition2D, CompartmentPartitionDescriptor, CompartmentPartitionError,
    CompartmentPartitionLimits,
};
pub(crate) use construction::single_frame_registry;
pub use model::{
    ObservationWindow2D, ObservationWindowDescriptor, ObservationWindowError,
    ObservationWindowLimits,
};
pub(crate) use model::{TranslationOverlap2D, VisibleCircleArc2D};
pub(crate) use offset::{buffer_chord_error_bound_um, PROFILE_BUFFER_ANGLE};
pub(crate) use rings::{
    bounded_vertices, line_length, overlay_area_error, polygon_rings, polygon_vertices,
};
pub(crate) use study_clip::StudyTile;
pub(crate) use topology::segment_envelope;

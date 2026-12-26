use geo::MultiPolygon as GeoMultiPolygon;
use marklab_data::CoordinateFrameId;
use marklab_project::ContentDigest;
use rstar::RTree;
use thiserror::Error;

use super::topology::{BoundarySegment, Polygon};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ObservationWindowLimits {
    pub maximum_input_bytes: usize,
    pub maximum_components: usize,
    pub maximum_rings: usize,
    /// Maximum positions across all rings, including closing positions.
    pub maximum_vertices: usize,
    /// Maximum segment-pair candidates inspected during topology validation.
    pub maximum_topology_candidates: usize,
}

impl ObservationWindowLimits {
    pub fn new(
        maximum_input_bytes: usize,
        maximum_components: usize,
        maximum_rings: usize,
        maximum_vertices: usize,
        maximum_topology_candidates: usize,
    ) -> Result<Self, ObservationWindowError> {
        let limits = Self {
            maximum_input_bytes,
            maximum_components,
            maximum_rings,
            maximum_vertices,
            maximum_topology_candidates,
        };
        if [
            maximum_input_bytes,
            maximum_components,
            maximum_rings,
            maximum_vertices,
            maximum_topology_candidates,
        ]
        .contains(&0)
        {
            return Err(ObservationWindowError::InvalidResourceLimit);
        }
        Ok(limits)
    }
}

impl Default for ObservationWindowLimits {
    fn default() -> Self {
        Self {
            maximum_input_bytes: 16 * 1024 * 1024,
            maximum_components: 4_096,
            maximum_rings: 65_536,
            maximum_vertices: 1_000_000,
            maximum_topology_candidates: 8_000_000,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ObservationWindowDescriptor {
    /// Exact installed physical coordinate frame, absent when the window was built without one.
    pub coordinate_frame_id: Option<CoordinateFrameId>,
    pub area_um2: f64,
    /// Exterior-plus-hole boundary length in micrometres.
    pub perimeter_um: f64,
    /// Axis-aligned [min_x, min_y, max_x, max_y] bounds in micrometres.
    pub bounds_um: [f64; 4],
    pub component_count: usize,
    pub hole_count: usize,
    pub ring_count: usize,
    /// Total positions including one closing position per ring.
    pub vertex_count: usize,
    /// Canonical orientation- and signed-zero-normalized geometry identity.
    pub logical_digest: ContentDigest,
}

#[derive(Clone, Debug)]
pub struct ObservationWindow2D {
    pub(super) polygons: Vec<Polygon>,
    pub(super) translation_geometry: GeoMultiPolygon<f64>,
    pub(super) boundary: RTree<BoundarySegment>,
    pub(super) geometry_digest: ContentDigest,
    pub(super) descriptor: ObservationWindowDescriptor,
}

impl PartialEq for ObservationWindow2D {
    fn eq(&self, other: &Self) -> bool {
        self.polygons == other.polygons && self.descriptor == other.descriptor
    }
}

pub(crate) struct TranslationOverlap2D {
    pub(crate) area_um2: f64,
    pub(crate) output_vertices: usize,
}

pub(crate) struct VisibleCircleArc2D {
    pub(crate) fraction: f64,
    pub(crate) boundary_intersection_angles: usize,
    pub(crate) membership_queries: usize,
}

#[derive(Debug, Error, PartialEq)]
pub enum ObservationWindowError {
    #[error("observation-window resource limits must be positive")]
    InvalidResourceLimit,
    #[error("window GeoJSON has {observed} bytes; maximum is {maximum}")]
    InputByteLimitExceeded { observed: usize, maximum: usize },
    #[error("window has {observed} components; maximum is {maximum}")]
    ComponentLimitExceeded { observed: usize, maximum: usize },
    #[error("window has {observed} rings; maximum is {maximum}")]
    RingLimitExceeded { observed: usize, maximum: usize },
    #[error("window has {observed} positions; maximum is {maximum}")]
    VertexLimitExceeded { observed: usize, maximum: usize },
    #[error("window topology requires more than {maximum} segment candidates")]
    TopologyCandidateLimitExceeded { maximum: usize },
    #[error("invalid observation-window GeoJSON: {reason}")]
    InvalidGeoJson { reason: String },
    #[error("invalid observation-window topology: {reason}")]
    InvalidTopology { reason: String },
    #[error("observation-window coordinate frame {frame} is not installed")]
    UnknownCoordinateFrame { frame: CoordinateFrameId },
    #[error("observation-window coordinate frame {frame} is not physical [X,Y] micrometres")]
    InvalidCoordinateFrame { frame: CoordinateFrameId },
    #[error(
        "observation-window coordinate frame mismatch: expected {expected}, observed {observed}"
    )]
    CoordinateFrameMismatch {
        expected: CoordinateFrameId,
        observed: CoordinateFrameId,
    },
    #[error("observation-window query point must be finite")]
    NonFiniteQueryPoint,
    #[error("observation-window translation displacement must be finite")]
    NonFiniteTranslation,
    #[error("observation-window translated coordinate is non-finite")]
    TranslationCoordinateOverflow,
    #[error("translation overlap produced {observed} positions; maximum is {maximum}")]
    TranslationOutputVertexLimitExceeded { observed: usize, maximum: usize },
    #[error("translation overlap area is non-finite")]
    NonFiniteTranslationOverlap,
    #[error("visible-circle center must be finite and radius must be finite and positive")]
    InvalidVisibleCircle,
    #[error("visible-circle center is outside the observation window")]
    VisibleCircleCenterOutsideWindow,
    #[error("visible-circle angular partition allocation failed")]
    VisibleCircleAllocationFailed,
    #[error(
        "visible-circle partition requires {required} membership queries; maximum is {maximum}"
    )]
    VisibleArcMembershipQueryLimitExceeded { required: usize, maximum: usize },
    #[error("visible-circle arc fraction is non-finite or outside [0, 1]")]
    NonFiniteVisibleArcFraction,
    #[error("observation-window size arithmetic overflow")]
    SizeOverflow,
}

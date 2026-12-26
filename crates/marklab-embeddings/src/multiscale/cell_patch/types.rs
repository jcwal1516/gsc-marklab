use std::fmt;

use marklab_data::{CellId, CoordinateFrameId, PatchId};
use marklab_numerics::canonical_zero;
use marklab_project::{ArtifactId, ContentDigest};

use super::super::error::MultiscaleEmbeddingError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CellPatchAssignmentMode {
    /// Assign every anchor to every containing half-open patch footprint.
    ContainedShared,
    DeclaredWeightedInterpolation,
}

impl CellPatchAssignmentMode {
    pub(crate) fn wire_name(self) -> &'static str {
        match self {
            Self::ContainedShared => "contained_shared",
            Self::DeclaredWeightedInterpolation => "declared_weighted_interpolation",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CellPatchAssignmentStatus {
    Assigned,
    /// No sampled half-open patch footprint contains the anchor.
    OutsideSampledSupport,
    InterpolationUnavailable,
}

impl CellPatchAssignmentStatus {
    pub(crate) fn wire_name(self) -> &'static str {
        match self {
            Self::Assigned => "assigned",
            Self::OutsideSampledSupport => "outside_sampled_support",
            Self::InterpolationUnavailable => "interpolation_unavailable",
        }
    }
}

#[derive(Clone, PartialEq)]
pub struct CellPatchAnchor {
    pub(super) cell_id: CellId,
    pub(super) anchor_px: [f64; 2],
}

impl fmt::Debug for CellPatchAnchor {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CellPatchAnchor")
            .finish_non_exhaustive()
    }
}

impl CellPatchAnchor {
    /// Validate finite X/Y values and canonicalize signed zero.
    pub fn new(cell_id: CellId, anchor_px: [f64; 2]) -> Result<Self, MultiscaleEmbeddingError> {
        if anchor_px.iter().any(|value| !value.is_finite()) {
            return Err(MultiscaleEmbeddingError::InvalidCellPatchAnchor);
        }
        Ok(Self {
            cell_id,
            anchor_px: anchor_px.map(canonical_zero),
        })
    }

    pub fn cell_id(&self) -> &CellId {
        &self.cell_id
    }

    /// Finite signed-zero-canonical X/Y anchor coordinates.
    pub fn anchor_px(&self) -> [f64; 2] {
        self.anchor_px
    }
}

#[derive(Clone, Eq, PartialEq)]
pub struct CellPatchContributor {
    pub(super) patch_id: PatchId,
    pub(super) numerator: u64,
    pub(super) denominator: u64,
}

impl fmt::Debug for CellPatchContributor {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CellPatchContributor")
            .finish_non_exhaustive()
    }
}

impl CellPatchContributor {
    pub fn new(
        patch_id: PatchId,
        numerator: u64,
        denominator: u64,
    ) -> Result<Self, MultiscaleEmbeddingError> {
        if numerator == 0 || denominator == 0 {
            return Err(MultiscaleEmbeddingError::InvalidCellPatchContributor);
        }
        Ok(Self {
            patch_id,
            numerator,
            denominator,
        })
    }

    pub fn patch_id(&self) -> &PatchId {
        &self.patch_id
    }

    pub fn numerator(&self) -> u64 {
        self.numerator
    }

    pub fn denominator(&self) -> u64 {
        self.denominator
    }
}

#[derive(Clone, PartialEq)]
pub struct DeclaredCellPatchAssignment {
    pub(super) anchor: CellPatchAnchor,
    pub(super) contributors: Vec<CellPatchContributor>,
}

impl fmt::Debug for DeclaredCellPatchAssignment {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DeclaredCellPatchAssignment")
            .field("contributor_count", &self.contributors.len())
            .finish()
    }
}

impl DeclaredCellPatchAssignment {
    pub fn new(anchor: CellPatchAnchor, contributors: Vec<CellPatchContributor>) -> Self {
        Self {
            anchor,
            contributors,
        }
    }

    pub fn anchor(&self) -> &CellPatchAnchor {
        &self.anchor
    }

    pub fn contributors(&self) -> &[CellPatchContributor] {
        &self.contributors
    }
}

#[derive(Clone, Eq, PartialEq)]
pub struct CellPatchLinkBindings {
    pub(super) expected_cells_artifact_id: ArtifactId,
    pub(super) patch_footprints_artifact_id: ArtifactId,
    pub(super) producer_artifact_id: ArtifactId,
    pub(super) producer_content_digest: ContentDigest,
    pub(super) anchor_frame_id: CoordinateFrameId,
}

impl fmt::Debug for CellPatchLinkBindings {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CellPatchLinkBindings")
            .finish_non_exhaustive()
    }
}

impl CellPatchLinkBindings {
    pub fn new(
        expected_cells_artifact_id: ArtifactId,
        patch_footprints_artifact_id: ArtifactId,
        producer_artifact_id: ArtifactId,
        producer_content_digest: ContentDigest,
        anchor_frame_id: CoordinateFrameId,
    ) -> Self {
        Self {
            expected_cells_artifact_id,
            patch_footprints_artifact_id,
            producer_artifact_id,
            producer_content_digest,
            anchor_frame_id,
        }
    }

    pub fn expected_cells_artifact_id(&self) -> ArtifactId {
        self.expected_cells_artifact_id
    }

    pub fn patch_footprints_artifact_id(&self) -> ArtifactId {
        self.patch_footprints_artifact_id
    }

    pub fn producer_artifact_id(&self) -> ArtifactId {
        self.producer_artifact_id
    }

    pub fn producer_content_digest(&self) -> ContentDigest {
        self.producer_content_digest
    }

    pub fn anchor_frame_id(&self) -> &CoordinateFrameId {
        &self.anchor_frame_id
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub struct CellPatchWeight {
    numerator: u64,
    denominator: u64,
}

impl fmt::Debug for CellPatchWeight {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CellPatchWeight")
            .finish_non_exhaustive()
    }
}

impl CellPatchWeight {
    pub(super) fn new(numerator: u64, denominator: u64) -> Self {
        Self {
            numerator,
            denominator,
        }
    }

    pub fn numerator(self) -> u64 {
        self.numerator
    }

    pub fn denominator(self) -> u64 {
        self.denominator
    }
}

#[derive(Clone, PartialEq)]
pub struct CellPatchAssignment {
    pub(super) cell_id: CellId,
    pub(super) status: CellPatchAssignmentStatus,
    pub(super) anchor_px: [f64; 2],
    pub(super) edge_start: u64,
    pub(super) edge_count: u64,
}

impl fmt::Debug for CellPatchAssignment {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CellPatchAssignment")
            .field("status", &self.status)
            .field("edge_start", &self.edge_start)
            .field("edge_count", &self.edge_count)
            .finish()
    }
}

impl CellPatchAssignment {
    pub fn cell_id(&self) -> &CellId {
        &self.cell_id
    }

    pub fn status(&self) -> CellPatchAssignmentStatus {
        self.status
    }

    pub fn anchor_px(&self) -> [f64; 2] {
        self.anchor_px
    }

    /// Zero-based first edge row for this assignment.
    pub fn edge_start(&self) -> u64 {
        self.edge_start
    }

    pub fn edge_count(&self) -> u64 {
        self.edge_count
    }
}

#[derive(Clone, PartialEq)]
pub struct CellPatchEdge {
    pub(super) assignment_row: u64,
    pub(super) patch_id: PatchId,
    pub(super) weight: Option<CellPatchWeight>,
}

impl fmt::Debug for CellPatchEdge {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CellPatchEdge")
            .field("assignment_row", &self.assignment_row)
            .field("weighted", &self.weight.is_some())
            .finish()
    }
}

impl CellPatchEdge {
    /// Owning zero-based assignment row.
    pub fn assignment_row(&self) -> u64 {
        self.assignment_row
    }

    pub fn patch_id(&self) -> &PatchId {
        &self.patch_id
    }

    pub fn weight(&self) -> Option<CellPatchWeight> {
        self.weight
    }
}

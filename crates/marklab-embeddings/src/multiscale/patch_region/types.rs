use std::fmt;

use marklab_data::{PatchId, RegionId};
use marklab_project::{ArtifactId, ContentDigest};

use crate::{multiscale::error::MultiscaleEmbeddingError, rational::greatest_common_divisor};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PatchRegionRelation {
    /// Producer declares the full patch footprint contained by the region.
    FullyContained,
    /// Producer declares a strict positive fraction of patch area overlapping the region.
    PartialOverlap,
}

impl PatchRegionRelation {
    pub(crate) fn wire_name(self) -> &'static str {
        match self {
            Self::FullyContained => "fully_contained",
            Self::PartialOverlap => "partial_overlap",
        }
    }
}

#[derive(Clone, Eq, PartialEq)]
pub struct PatchRegionDeclaration {
    pub(super) patch_id: PatchId,
    pub(super) region_id: RegionId,
    pub(super) relation: PatchRegionRelation,
    pub(super) numerator: u64,
    pub(super) denominator: u64,
}

impl fmt::Debug for PatchRegionDeclaration {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PatchRegionDeclaration")
            .field("relation", &self.relation)
            .finish()
    }
}

impl PatchRegionDeclaration {
    pub fn fully_contained(patch_id: PatchId, region_id: RegionId) -> Self {
        Self {
            patch_id,
            region_id,
            relation: PatchRegionRelation::FullyContained,
            numerator: 1,
            denominator: 1,
        }
    }

    pub fn partial_overlap(
        patch_id: PatchId,
        region_id: RegionId,
        numerator: u64,
        denominator: u64,
    ) -> Result<Self, MultiscaleEmbeddingError> {
        if numerator == 0
            || denominator == 0
            || numerator >= denominator
            || greatest_common_divisor(numerator, denominator) != 1
        {
            return Err(MultiscaleEmbeddingError::InvalidPatchRegionFraction);
        }
        Ok(Self {
            patch_id,
            region_id,
            relation: PatchRegionRelation::PartialOverlap,
            numerator,
            denominator,
        })
    }

    pub fn patch_id(&self) -> &PatchId {
        &self.patch_id
    }

    pub fn region_id(&self) -> &RegionId {
        &self.region_id
    }

    pub fn relation(&self) -> PatchRegionRelation {
        self.relation
    }

    pub fn numerator(&self) -> u64 {
        self.numerator
    }

    pub fn denominator(&self) -> u64 {
        self.denominator
    }

    /// Both terms are cast before the division.
    pub(in crate::multiscale) fn weight(&self) -> f64 {
        (self.numerator as f64) / (self.denominator as f64)
    }
}

#[derive(Clone, Eq, PartialEq)]
pub struct PatchRegionAssessmentBindings {
    pub(super) expected_regions_artifact_id: ArtifactId,
    pub(super) patch_footprints_artifact_id: ArtifactId,
    pub(super) converter_artifact_id: ArtifactId,
    pub(super) converter_content_digest: ContentDigest,
}

impl fmt::Debug for PatchRegionAssessmentBindings {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PatchRegionAssessmentBindings")
            .finish_non_exhaustive()
    }
}

impl PatchRegionAssessmentBindings {
    pub fn new(
        expected_regions_artifact_id: ArtifactId,
        patch_footprints_artifact_id: ArtifactId,
        converter_artifact_id: ArtifactId,
        converter_content_digest: ContentDigest,
    ) -> Self {
        Self {
            expected_regions_artifact_id,
            patch_footprints_artifact_id,
            converter_artifact_id,
            converter_content_digest,
        }
    }

    pub fn expected_regions_artifact_id(&self) -> ArtifactId {
        self.expected_regions_artifact_id
    }

    pub fn patch_footprints_artifact_id(&self) -> ArtifactId {
        self.patch_footprints_artifact_id
    }

    pub fn converter_artifact_id(&self) -> ArtifactId {
        self.converter_artifact_id
    }

    pub fn converter_content_digest(&self) -> ContentDigest {
        self.converter_content_digest
    }
}

pub(super) fn valid_relation(row: &PatchRegionDeclaration) -> bool {
    match row.relation {
        PatchRegionRelation::FullyContained => row.numerator == 1 && row.denominator == 1,
        PatchRegionRelation::PartialOverlap => {
            row.numerator > 0
                && row.numerator < row.denominator
                && greatest_common_divisor(row.numerator, row.denominator) == 1
        }
    }
}

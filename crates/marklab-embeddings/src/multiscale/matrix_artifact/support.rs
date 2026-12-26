use super::*;

#[derive(Clone, Copy, Eq, PartialEq)]
pub struct VerifiedPatchEmbeddingSupportArtifact {
    pub(in crate::multiscale) artifact_id: ArtifactId,
    pub(in crate::multiscale) logical_digest: ContentDigest,
    pub(in crate::multiscale) expected_patches_artifact_id: ArtifactId,
    pub(in crate::multiscale) expected_patches_logical_digest: ContentDigest,
    pub(in crate::multiscale) patch_context_artifact_id: ArtifactId,
    pub(in crate::multiscale) patch_footprints_artifact_id: ArtifactId,
    pub(in crate::multiscale) patch_overlap_artifact_id: ArtifactId,
    pub(in crate::multiscale) row_count: u64,
}

impl fmt::Debug for VerifiedPatchEmbeddingSupportArtifact {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("VerifiedPatchEmbeddingSupportArtifact")
            .field("row_count", &self.row_count)
            .finish_non_exhaustive()
    }
}

impl VerifiedPatchEmbeddingSupportArtifact {
    /// Compose exact structural, footprint, and overlap proofs without imposing one physical
    /// format on both table artifacts.
    #[cfg(feature = "parquet")]
    pub fn from_verified_components(
        graph: VerifiedDirectPatchEmbeddingArtifactGraph,
        footprints: VerifiedPatchFootprintArtifact,
        overlap: VerifiedPatchOverlapArtifact,
    ) -> Result<Self, crate::columnar::ColumnarError> {
        if footprints.artifact_id != graph.patch_footprints_artifact_id
            || footprints.expected_patches_artifact_id != graph.expected_patches_artifact_id
            || footprints.patch_context_artifact_id != graph.patch_context_artifact_id
            || footprints.logical_digest != graph.patch_footprints_logical_digest
            || overlap.artifact_id != graph.patch_overlap_artifact_id
            || overlap.expected_patches_artifact_id != graph.expected_patches_artifact_id
            || overlap.patch_context_artifact_id != graph.patch_context_artifact_id
            || overlap.footprint_artifact_id != graph.patch_footprints_artifact_id
            || overlap.logical_digest != graph.patch_overlap_logical_digest
        {
            return Err(crate::columnar::ColumnarError::ArtifactBindingMismatch);
        }
        Ok(Self {
            artifact_id: graph.patch_support_artifact_id,
            logical_digest: graph.patch_support_logical_digest,
            expected_patches_artifact_id: graph.expected_patches_artifact_id,
            expected_patches_logical_digest: graph.expected_patches_logical_digest,
            patch_context_artifact_id: graph.patch_context_artifact_id,
            patch_footprints_artifact_id: footprints.artifact_id,
            patch_overlap_artifact_id: overlap.artifact_id,
            row_count: footprints.row_count,
        })
    }

    pub fn artifact_id(self) -> ArtifactId {
        self.artifact_id
    }

    pub fn logical_digest(self) -> ContentDigest {
        self.logical_digest
    }

    pub fn row_count(self) -> u64 {
        self.row_count
    }
}

/// Runtime-only proof of one exact managed `region_from_patches` support artifact.
///
/// The receipt carries producer-declared transitive support only. It does not establish region
/// geometry, a tissue mask, or a full observation window.
#[derive(Clone, Copy, Eq, PartialEq)]
pub struct VerifiedRegionEmbeddingSupportArtifact {
    pub(in crate::multiscale) artifact_id: ArtifactId,
    pub(in crate::multiscale) logical_digest: ContentDigest,
    pub(in crate::multiscale) patch_support_artifact_id: ArtifactId,
    pub(in crate::multiscale) patch_support_logical_digest: ContentDigest,
    pub(in crate::multiscale) expected_patches_artifact_id: ArtifactId,
    pub(in crate::multiscale) expected_patches_logical_digest: ContentDigest,
    pub(in crate::multiscale) patch_context_artifact_id: ArtifactId,
    pub(in crate::multiscale) patch_footprints_artifact_id: ArtifactId,
    pub(in crate::multiscale) patch_overlap_artifact_id: ArtifactId,
    pub(in crate::multiscale) patch_region_link_artifact_id: ArtifactId,
    pub(in crate::multiscale) patch_region_link_logical_digest: ContentDigest,
    pub(in crate::multiscale) expected_regions_artifact_id: ArtifactId,
    pub(in crate::multiscale) expected_regions_logical_digest: ContentDigest,
    pub(in crate::multiscale) link_converter_artifact_id: ArtifactId,
    pub(in crate::multiscale) link_assessment_artifact_id: ArtifactId,
    pub(in crate::multiscale) assessed_pair_count: u64,
    pub(in crate::multiscale) nonzero_relation_count: u64,
}

impl fmt::Debug for VerifiedRegionEmbeddingSupportArtifact {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("VerifiedRegionEmbeddingSupportArtifact")
            .field("assessed_pair_count", &self.assessed_pair_count)
            .field("nonzero_relation_count", &self.nonzero_relation_count)
            .finish_non_exhaustive()
    }
}

impl VerifiedRegionEmbeddingSupportArtifact {
    #[cfg(feature = "parquet")]
    pub(in crate::multiscale) fn new(
        artifact_id: ArtifactId,
        logical_digest: ContentDigest,
        patch_support: VerifiedPatchEmbeddingSupportArtifact,
        patch_region_link_artifact_id: ArtifactId,
        link: &super::PatchRegionLink,
        nonzero_relation_count: u64,
    ) -> Self {
        Self {
            artifact_id,
            logical_digest,
            patch_support_artifact_id: patch_support.artifact_id,
            patch_support_logical_digest: patch_support.logical_digest,
            expected_patches_artifact_id: patch_support.expected_patches_artifact_id,
            expected_patches_logical_digest: patch_support.expected_patches_logical_digest,
            patch_context_artifact_id: patch_support.patch_context_artifact_id,
            patch_footprints_artifact_id: patch_support.patch_footprints_artifact_id,
            patch_overlap_artifact_id: patch_support.patch_overlap_artifact_id,
            patch_region_link_artifact_id,
            patch_region_link_logical_digest: link.logical_digest(),
            expected_regions_artifact_id: link.expected_regions_artifact_id(),
            expected_regions_logical_digest: link.expected_regions_logical_digest(),
            link_converter_artifact_id: link.converter_artifact_id(),
            link_assessment_artifact_id: link.assessment_artifact_id(),
            assessed_pair_count: link.assessed_pair_count(),
            nonzero_relation_count,
        }
    }

    pub fn artifact_id(self) -> ArtifactId {
        self.artifact_id
    }

    pub fn logical_digest(self) -> ContentDigest {
        self.logical_digest
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub struct VerifiedSlideEmbeddingSupportArtifact {
    pub(in crate::multiscale) artifact_id: ArtifactId,
    pub(in crate::multiscale) logical_digest: ContentDigest,
    pub(in crate::multiscale) owning_slide_binding_digest: ContentDigest,
    pub(in crate::multiscale) source_entity_kind: super::super::EmbeddingEntityKind,
    pub(in crate::multiscale) source_support_artifact_id: ArtifactId,
    pub(in crate::multiscale) source_support_logical_digest: ContentDigest,
    pub(in crate::multiscale) source_table_artifact_id: ArtifactId,
    pub(in crate::multiscale) source_table_logical_digest: ContentDigest,
    pub(in crate::multiscale) source_expected_artifact_id: ArtifactId,
    pub(in crate::multiscale) source_provenance_artifact_id: ArtifactId,
    pub(in crate::multiscale) source_row_count: u64,
    pub(in crate::multiscale) source_dimension: u32,
}

impl fmt::Debug for VerifiedSlideEmbeddingSupportArtifact {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("VerifiedSlideEmbeddingSupportArtifact")
            .field("source_entity_kind", &self.source_entity_kind)
            .field("source_row_count", &self.source_row_count)
            .field("source_dimension", &self.source_dimension)
            .finish_non_exhaustive()
    }
}

impl VerifiedSlideEmbeddingSupportArtifact {
    pub fn artifact_id(self) -> ArtifactId {
        self.artifact_id
    }

    pub fn logical_digest(self) -> ContentDigest {
        self.logical_digest
    }
}

pub(in crate::multiscale) fn slide_lineage_digest(slide_id: &SlideId) -> ContentDigest {
    let mut digest = LogicalDigest::new(b"marklab-slide-lineage-binding-v1");
    digest.text(slide_id.as_str());
    digest.finish()
}

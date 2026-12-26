use std::fmt;

use marklab_project::{ArtifactId, ContentDigest};
use thiserror::Error;

use crate::ArtifactAvailabilityFailure;
use crate::EmbeddingEntityKind;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
#[non_exhaustive]
pub enum MultiscaleEmbeddingArtifactRole {
    Provenance,
    Checkpoint,
    SourceSnapshot,
    LicenseRecord,
    InputNormalization,
    Preprocessing,
    RunConfig,
    Environment,
    Converter,
    SourceEntities,
    /// The opaque source-vector bytes.
    SourceVectors,
    ExpectedPatches,
    IdentityMap,
    SourceRowLink,
    PatchContext,
    PatchFootprints,
    PatchOverlapGraph,
    PatchSupport,
    SourcePatchTable,
    PatchRegionLink,
    ExpectedRegions,
    RegionSupport,
    Derivation,
    SourceRegionTable,
    ExpectedSlides,
    SlideSupport,
}

impl fmt::Display for MultiscaleEmbeddingArtifactRole {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Provenance => "provenance",
            Self::Checkpoint => "checkpoint",
            Self::SourceSnapshot => "source snapshot",
            Self::LicenseRecord => "license record",
            Self::InputNormalization => "input normalization",
            Self::Preprocessing => "preprocessing",
            Self::RunConfig => "run config",
            Self::Environment => "environment",
            Self::Converter => "converter",
            Self::SourceEntities => "source entities",
            Self::SourceVectors => "source vectors",
            Self::ExpectedPatches => "expected patches",
            Self::IdentityMap => "identity map",
            Self::SourceRowLink => "source row link",
            Self::PatchContext => "patch context",
            Self::PatchFootprints => "patch footprints",
            Self::PatchOverlapGraph => "patch overlap graph",
            Self::PatchSupport => "patch support",
            Self::SourcePatchTable => "source patch table",
            Self::PatchRegionLink => "patch-region link",
            Self::ExpectedRegions => "expected regions",
            Self::RegionSupport => "region support",
            Self::Derivation => "derivation",
            Self::SourceRegionTable => "source region table",
            Self::ExpectedSlides => "expected slides",
            Self::SlideSupport => "slide support",
        })
    }
}

#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum MultiscaleEmbeddingArtifactGraphError {
    #[error("direct-patch artifact graph validation requires direct-patch provenance")]
    UnsupportedProvenanceVariant,
    #[error("derived-region artifact graph validation requires derived-region provenance")]
    UnsupportedDerivedRegionProvenanceVariant,
    #[error(
        "derived-slide artifact graph validation requires the selected derived-slide provenance"
    )]
    UnsupportedDerivedSlideProvenanceVariant,
    #[error("required {role} artifact is absent from the catalog")]
    MissingRecord {
        role: MultiscaleEmbeddingArtifactRole,
    },
    #[error("required {role} artifact has the wrong schema or version")]
    SchemaMismatch {
        role: MultiscaleEmbeddingArtifactRole,
    },
    #[error("required {role} artifact has the wrong content kind")]
    ContentKindMismatch {
        role: MultiscaleEmbeddingArtifactRole,
    },
    #[error("required {role} artifact has an unexpected table manifest")]
    UnexpectedTableManifest {
        role: MultiscaleEmbeddingArtifactRole,
    },
    #[error("required {role} artifact has the wrong table manifest")]
    TableManifestMismatch {
        role: MultiscaleEmbeddingArtifactRole,
    },
    #[error("required {role} artifact semantic metadata must be empty")]
    SemanticMetadataMismatch {
        role: MultiscaleEmbeddingArtifactRole,
    },
    #[error("required {role} artifact has the wrong direct dependencies")]
    DependencyMismatch {
        role: MultiscaleEmbeddingArtifactRole,
    },
    #[error("multiscale embedding artifact graph roles must be distinct")]
    RoleAlias,
    #[error("decoded domain values disagree about the {role} binding")]
    DomainBindingMismatch {
        role: MultiscaleEmbeddingArtifactRole,
    },
    #[error("required {role} artifact does not match the canonical domain payload")]
    PayloadIdentityMismatch {
        role: MultiscaleEmbeddingArtifactRole,
    },
    #[error("checkpoint content digest does not match provenance")]
    CheckpointDigestMismatch,
    #[error("required {role} artifact is unavailable from the managed store: {reason:?}")]
    Unavailable {
        role: MultiscaleEmbeddingArtifactRole,
        reason: ArtifactAvailabilityFailure,
    },
}

/// Runtime-only proof of the exact direct-patch structural artifact graph.
///
/// This proves record schemas, kinds, table manifests, dependencies, canonical JSON payloads,
/// cross-value bindings, and managed content integrity. It does not prove that footprint or
/// overlap bytes decode, that source vectors follow an adapter grammar, or that any physical
/// embedding table is promotable.
#[derive(Clone, Copy, Eq, PartialEq)]
pub struct VerifiedDirectPatchEmbeddingArtifactGraph {
    pub(crate) provenance_artifact_id: ArtifactId,
    pub(crate) provenance_logical_digest: ContentDigest,
    pub(crate) provenance_dependency_count: u8,
    pub(crate) source_entities_artifact_id: ArtifactId,
    pub(crate) source_vectors_artifact_id: ArtifactId,
    pub(crate) expected_patches_artifact_id: ArtifactId,
    pub(crate) expected_patches_logical_digest: ContentDigest,
    pub(crate) patch_context_artifact_id: ArtifactId,
    pub(crate) patch_context_logical_digest: ContentDigest,
    pub(crate) patch_footprints_artifact_id: ArtifactId,
    pub(crate) patch_footprints_logical_digest: ContentDigest,
    pub(crate) patch_overlap_artifact_id: ArtifactId,
    pub(crate) patch_overlap_logical_digest: ContentDigest,
    pub(crate) identity_map_artifact_id: ArtifactId,
    pub(crate) source_row_link_artifact_id: ArtifactId,
    pub(crate) source_row_link_logical_digest: ContentDigest,
    pub(crate) patch_support_artifact_id: ArtifactId,
    pub(crate) patch_support_logical_digest: ContentDigest,
    pub(crate) converter_artifact_id: ArtifactId,
    pub(crate) output_dimension: u32,
}

impl fmt::Debug for VerifiedDirectPatchEmbeddingArtifactGraph {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("VerifiedDirectPatchEmbeddingArtifactGraph")
            .field(
                "provenance_dependency_count",
                &self.provenance_dependency_count,
            )
            .field("output_dimension", &self.output_dimension)
            .finish_non_exhaustive()
    }
}

impl VerifiedDirectPatchEmbeddingArtifactGraph {
    pub fn provenance_artifact_id(self) -> ArtifactId {
        self.provenance_artifact_id
    }

    pub fn provenance_dependency_count(self) -> u8 {
        self.provenance_dependency_count
    }

    pub fn output_dimension(self) -> u32 {
        self.output_dimension
    }
}

/// Runtime-only proof of the exact derived-region provenance graph.
///
/// This proves the eight direct provenance roles and their receipt-backed lower-level artifacts.
/// It contains no output region table and does not prove producer-declared region geometry.
#[derive(Clone, Copy, Eq, PartialEq)]
pub struct VerifiedDerivedRegionEmbeddingArtifactGraph {
    pub(crate) provenance_artifact_id: ArtifactId,
    pub(crate) provenance_logical_digest: ContentDigest,
    pub(crate) provenance_dependency_count: u8,
    pub(crate) source_patch_table_artifact_id: ArtifactId,
    pub(crate) source_patch_table_logical_digest: ContentDigest,
    pub(crate) source_patch_provenance_logical_digest: ContentDigest,
    pub(crate) source_patch_table_row_count: u64,
    pub(crate) source_expected_patches_artifact_id: ArtifactId,
    pub(crate) source_patch_support_artifact_id: ArtifactId,
    pub(crate) patch_region_link_artifact_id: ArtifactId,
    pub(crate) patch_region_link_logical_digest: ContentDigest,
    pub(crate) expected_regions_artifact_id: ArtifactId,
    pub(crate) expected_regions_logical_digest: ContentDigest,
    pub(crate) region_support_artifact_id: ArtifactId,
    pub(crate) region_support_logical_digest: ContentDigest,
    pub(crate) derivation_artifact_id: ArtifactId,
    pub(crate) derivation_logical_digest: ContentDigest,
    pub(crate) output_dimension: u32,
}

impl fmt::Debug for VerifiedDerivedRegionEmbeddingArtifactGraph {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("VerifiedDerivedRegionEmbeddingArtifactGraph")
            .field(
                "provenance_dependency_count",
                &self.provenance_dependency_count,
            )
            .field(
                "source_patch_table_row_count",
                &self.source_patch_table_row_count,
            )
            .field("output_dimension", &self.output_dimension)
            .finish_non_exhaustive()
    }
}

impl VerifiedDerivedRegionEmbeddingArtifactGraph {
    pub fn provenance_artifact_id(self) -> ArtifactId {
        self.provenance_artifact_id
    }

    pub fn dependency_count(self) -> u8 {
        self.provenance_dependency_count
    }

    pub fn output_dimension(self) -> u32 {
        self.output_dimension
    }
}

/// Runtime-only proof of one selected derived-slide provenance graph.
///
/// This proves the seven direct provenance dependencies and the receipt-backed lower-level
/// table/support chain. It contains no output slide table.
#[derive(Clone, Copy, Eq, PartialEq)]
pub struct VerifiedDerivedSlideEmbeddingArtifactGraph {
    pub(crate) provenance_artifact_id: ArtifactId,
    pub(crate) provenance_logical_digest: ContentDigest,
    pub(crate) provenance_dependency_count: u8,
    pub(crate) owning_slide_binding_digest: ContentDigest,
    pub(crate) source_entity_kind: EmbeddingEntityKind,
    pub(crate) source_table_artifact_id: ArtifactId,
    pub(crate) source_table_logical_digest: ContentDigest,
    pub(crate) source_table_row_count: u64,
    pub(crate) source_support_artifact_id: ArtifactId,
    pub(crate) source_support_logical_digest: ContentDigest,
    pub(crate) expected_slides_artifact_id: ArtifactId,
    pub(crate) expected_slides_logical_digest: ContentDigest,
    pub(crate) slide_support_artifact_id: ArtifactId,
    pub(crate) slide_support_logical_digest: ContentDigest,
    pub(crate) derivation_artifact_id: ArtifactId,
    pub(crate) derivation_logical_digest: ContentDigest,
    pub(crate) output_dimension: u32,
}

impl fmt::Debug for VerifiedDerivedSlideEmbeddingArtifactGraph {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("VerifiedDerivedSlideEmbeddingArtifactGraph")
            .field(
                "provenance_dependency_count",
                &self.provenance_dependency_count,
            )
            .field("source_entity_kind", &self.source_entity_kind)
            .field("source_table_row_count", &self.source_table_row_count)
            .field("output_dimension", &self.output_dimension)
            .finish_non_exhaustive()
    }
}

impl VerifiedDerivedSlideEmbeddingArtifactGraph {
    pub fn provenance_artifact_id(self) -> ArtifactId {
        self.provenance_artifact_id
    }

    pub fn dependency_count(self) -> u8 {
        self.provenance_dependency_count
    }

    pub fn output_dimension(self) -> u32 {
        self.output_dimension
    }
}

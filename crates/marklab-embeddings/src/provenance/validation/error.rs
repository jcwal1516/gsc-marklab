use std::fmt;

use marklab_project::{ArtifactId, ArtifactStoreError, ContentDigest};
use thiserror::Error;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum CellEmbeddingArtifactRole {
    Provenance,
    Checkpoint,
    SourceSnapshot,
    LicenseRecord,
    Preprocessing,
    RunConfig,
    Environment,
    Converter,
    SourceCells,
    SourceVectors,
    ExpectedCells,
    IdentityMap,
    SpatialContext,
    RowLink,
}

impl fmt::Display for CellEmbeddingArtifactRole {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Provenance => "provenance",
            Self::Checkpoint => "checkpoint",
            Self::SourceSnapshot => "source snapshot",
            Self::LicenseRecord => "license record",
            Self::Preprocessing => "preprocessing",
            Self::RunConfig => "run config",
            Self::Environment => "environment",
            Self::Converter => "converter",
            Self::SourceCells => "source cells",
            Self::SourceVectors => "source vectors",
            Self::ExpectedCells => "expected cells",
            Self::IdentityMap => "identity map",
            Self::SpatialContext => "spatial context",
            Self::RowLink => "row link",
        })
    }
}

/// Privacy-safe category for one failed managed-store verification.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ArtifactAvailabilityFailure {
    LocatorMissing,
    ObjectMissing,
    Integrity,
    /// The object crosses a symlink or is not a supported regular file.
    UnsupportedFileType,
    StoreAccess,
    StoreInvariant,
}

pub(crate) fn artifact_availability_failure(
    error: &ArtifactStoreError,
) -> ArtifactAvailabilityFailure {
    match error {
        ArtifactStoreError::LocatorNotFound { .. } | ArtifactStoreError::WrongStore { .. } => {
            ArtifactAvailabilityFailure::LocatorMissing
        }
        ArtifactStoreError::MissingObject { .. } => ArtifactAvailabilityFailure::ObjectMissing,
        ArtifactStoreError::ContentIntegrity { .. }
        | ArtifactStoreError::ImmutableConflict { .. } => ArtifactAvailabilityFailure::Integrity,
        ArtifactStoreError::SymlinkBoundary { .. }
        | ArtifactStoreError::UnsupportedFileType { .. } => {
            ArtifactAvailabilityFailure::UnsupportedFileType
        }
        ArtifactStoreError::Root { .. } | ArtifactStoreError::Io { .. } => {
            ArtifactAvailabilityFailure::StoreAccess
        }
        ArtifactStoreError::InvalidRecord(_)
        | ArtifactStoreError::WriteCallback { .. }
        | ArtifactStoreError::PublishedButCleanupFailed { .. }
        | ArtifactStoreError::StagingNameExhausted => ArtifactAvailabilityFailure::StoreInvariant,
    }
}

#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum EmbeddingArtifactGraphError {
    #[error("required {role} artifact is absent from the catalog")]
    MissingRecord { role: CellEmbeddingArtifactRole },
    #[error("required {role} artifact has the wrong schema or version")]
    SchemaMismatch { role: CellEmbeddingArtifactRole },
    #[error("required {role} artifact has the wrong content kind")]
    ContentKindMismatch { role: CellEmbeddingArtifactRole },
    #[error("required {role} artifact has an unexpected table manifest")]
    UnexpectedTableManifest { role: CellEmbeddingArtifactRole },
    #[error("row-link artifact has the wrong table manifest")]
    RowLinkManifestMismatch,
    #[error("required {role} artifact semantic metadata must be empty")]
    SemanticMetadataMismatch { role: CellEmbeddingArtifactRole },
    #[error("required {role} artifact has the wrong direct dependencies")]
    DependencyMismatch { role: CellEmbeddingArtifactRole },
    #[error("embedding domain values disagree about artifact linkage")]
    LinkageMismatch,
    #[error("required {role} artifact does not match the canonical domain payload")]
    PayloadIdentityMismatch { role: CellEmbeddingArtifactRole },
    #[error("checkpoint content digest does not match provenance")]
    CheckpointDigestMismatch,
    #[error("required {role} artifact is unavailable from the managed store: {reason:?}")]
    Unavailable {
        role: CellEmbeddingArtifactRole,
        reason: ArtifactAvailabilityFailure,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VerifiedCellEmbeddingArtifactGraph {
    pub(crate) provenance_artifact_id: ArtifactId,
    pub(crate) dependency_count: u8,
    pub(crate) source_cells_artifact_id: ArtifactId,
    pub(crate) source_vectors_artifact_id: ArtifactId,
    pub(crate) expected_cells_artifact_id: ArtifactId,
    pub(crate) identity_map_artifact_id: ArtifactId,
    pub(crate) converter_artifact_id: ArtifactId,
    pub(crate) row_link_artifact_id: ArtifactId,
    pub(crate) expected_cells_logical_digest: ContentDigest,
    pub(crate) row_link_logical_digest: ContentDigest,
    pub(crate) output_dimension: u32,
}

impl VerifiedCellEmbeddingArtifactGraph {
    pub fn provenance_artifact_id(self) -> ArtifactId {
        self.provenance_artifact_id
    }

    pub fn dependency_count(self) -> u8 {
        self.dependency_count
    }

    pub fn output_dimension(self) -> u32 {
        self.output_dimension
    }
}

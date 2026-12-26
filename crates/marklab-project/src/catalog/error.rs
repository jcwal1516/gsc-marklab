use super::*;

#[derive(Debug, Error)]
pub enum ArtifactCatalogError {
    #[error("artifact catalog has {observed} bytes; maximum is {maximum}")]
    CatalogTooLarge { observed: usize, maximum: usize },
    #[error("artifact catalog has {observed} artifacts; maximum is {maximum}")]
    TooManyArtifacts { observed: usize, maximum: usize },
    /// JSON is malformed, contains an unknown/duplicate field, or cannot encode.
    #[error("invalid artifact catalog JSON: {reason}")]
    Json { reason: String },
    #[error("unsupported artifact catalog format {observed:?}")]
    InvalidCatalogFormat { observed: String },
    #[error("unsupported artifact catalog version {observed}")]
    UnsupportedCatalogVersion { observed: u32 },
    #[error("invalid digest {value:?}: {source}")]
    InvalidDigest {
        value: String,
        #[source]
        source: crate::ContentDigestParseError,
    },
    #[error(transparent)]
    InvalidContent(Box<ProjectError>),
    #[error(transparent)]
    InvalidTable(#[from] TableManifestError),
    #[error(transparent)]
    InvalidRecord(#[from] ArtifactRecordError),
    #[error("duplicate artifact ID {artifact}")]
    DuplicateArtifact { artifact: ArtifactId },
    #[error("artifact {artifact} depends on itself")]
    SelfDependency { artifact: ArtifactId },
    #[error("artifact {artifact} depends on missing artifact {dependency}")]
    MissingDependency {
        artifact: ArtifactId,
        dependency: ArtifactId,
    },
    #[error("artifact dependency cycle involves {artifacts:?}")]
    Cycle { artifacts: Vec<ArtifactId> },
    #[error(
        "artifact {artifact} semantic digest mismatch: expected {expected}, observed {observed}"
    )]
    SemanticDigestMismatch {
        artifact: ArtifactId,
        /// Claimed digest.
        expected: ContentDigest,
        /// Recomputed digest.
        observed: ContentDigest,
    },
    #[error("artifact ID mismatch: expected {expected}, observed {observed}")]
    ArtifactIdMismatch {
        /// Claimed ID.
        expected: ArtifactId,
        /// Recomputed ID.
        observed: ArtifactId,
    },
    /// Same artifact ID arrived with distinct non-location semantics.
    #[error("artifact {artifact} conflicts with its existing semantic declaration")]
    ConflictingArtifact { artifact: ArtifactId },
    #[error("duplicate semantic metadata key {key:?}")]
    DuplicateMetadataKey { key: String },
    #[error("artifact catalog JSON is not canonical")]
    NonCanonicalCatalog,
}

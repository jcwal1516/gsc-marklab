use thiserror::Error;

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum MultiscaleEmbeddingError {
    #[error("multiscale embedding dimensions and required extents must be positive")]
    ZeroDimension,
    #[error("multiscale embedding dimension {observed} exceeds maximum {maximum}")]
    DimensionExceeded { observed: u32, maximum: u32 },
    #[error("multiscale embedding rows {observed} exceed maximum {maximum}")]
    RowCountExceeded { observed: usize, maximum: usize },
    #[error("multiscale embedding size or coordinate calculation overflowed")]
    SizeOverflow,
    #[error("multiscale embedding retained bytes {required} exceed budget {maximum}")]
    RetainedByteBudgetExceeded { required: usize, maximum: usize },
    #[error("multiscale embedding working bytes {required} exceed budget {maximum}")]
    WorkingByteBudgetExceeded { required: usize, maximum: usize },
    #[error("multiscale embedding allocation failed for {requested} bytes")]
    AllocationFailed { requested: usize },
    /// Encoded input exceeds the lower of caller and hard limits.
    #[error("multiscale encoded input bytes {observed} exceed budget {maximum}")]
    EncodedByteBudgetExceeded { observed: usize, maximum: usize },
    #[error("multiscale decoded bytes {required} exceed budget {maximum}")]
    DecodedByteBudgetExceeded { required: usize, maximum: usize },
    #[error("multiscale embedding JSON is invalid or noncanonical")]
    InvalidCanonicalJson,
    #[error("multiscale expected-set selection rule is invalid")]
    InvalidSelectionRule,
    #[error("multiscale expected IDs must be strictly increasing and unique")]
    NonCanonicalExpectedOrder,
    #[error("multiscale expected-set cardinality is invalid")]
    InvalidExpectedSetCardinality,
    #[error("multiscale entity hierarchy ownership is invalid")]
    HierarchyOwnershipMismatch,
    #[error("patch embedding context is inconsistent")]
    InvalidPatchContext,
    #[error("patch footprints must exactly match expected patches in canonical order")]
    FootprintSetMismatch,
    #[error("patch footprint violates the declared boundary policy")]
    InvalidPatchFootprint,
    #[error("patch overlap inputs do not share one exact expected set and context")]
    OverlapInputMismatch,
    #[error("patch overlap edges {observed} exceed maximum {maximum}")]
    OverlapEdgeCountExceeded {
        /// Observed edge count at the first rejected edge.
        observed: usize,
        maximum: usize,
    },
    #[error("cell-patch anchor coordinates must be finite")]
    InvalidCellPatchAnchor,
    #[error("cell-patch assignments must exactly match expected cells in canonical order")]
    CellPatchSetMismatch,
    #[error("cell-patch anchor frame does not match the patch context")]
    CellPatchFrameMismatch,
    #[error("cell-patch hierarchy ownership is invalid at assignment row {row}")]
    CellPatchHierarchyMismatch { row: usize },
    #[error("cell-patch inputs do not share one exact support binding")]
    CellPatchInputMismatch,
    #[error("cell-patch artifact dependency roles must be distinct")]
    DuplicateCellPatchArtifactDependency,
    #[error("cell-patch contributor numerator and denominator must be positive")]
    InvalidCellPatchContributor,
    #[error("cell-patch contributors are invalid at assignment row {row}")]
    InvalidCellPatchContributors { row: usize },
    #[error("cell-patch edges {observed} exceed maximum {maximum}")]
    CellPatchEdgeCountExceeded {
        /// Observed edge count at the first rejected edge.
        observed: usize,
        maximum: usize,
    },
    #[error("cell-patch candidate checks {required} exceed budget {maximum}")]
    CellPatchCandidateCheckBudgetExceeded { required: usize, maximum: usize },
    #[error("patch-region overlap fraction is invalid")]
    InvalidPatchRegionFraction,
    #[error("patch-region inputs do not share one exact support binding")]
    PatchRegionInputMismatch,
    #[error("patch-region artifact dependency roles must be distinct")]
    DuplicatePatchRegionArtifactDependency,
    #[error("patch-region declarations are invalid at nonzero row {row}")]
    InvalidPatchRegionDeclarations { row: usize },
    #[error("patch-region assessed Cartesian pair count overflowed")]
    PatchRegionPairCountOverflow,
    #[error("patch-region nonzero rows {observed} exceed maximum {maximum}")]
    PatchRegionRowCountExceeded { observed: usize, maximum: usize },
    #[error("patch source identity {}", marklab_core::IDENTIFIER_RULE)]
    InvalidPatchSourceKey,
    #[error("patch source profile is invalid")]
    InvalidPatchSourceProfile,
    #[error("patch source entities are noncanonical")]
    NonCanonicalPatchSourceEntities,
    #[error("patch identity map does not match its exact source and expected sets")]
    PatchIdentityMapMismatch,
    #[error("patch source-row link is inconsistent")]
    PatchSourceRowLinkMismatch,
    #[error("patch source-row status and vector-row presence disagree")]
    PatchSourceRowStatusMismatch,
    #[error("patch source artifact dependency roles must be distinct")]
    DuplicatePatchSourceArtifactDependency,
    #[error("patch input normalization decimal is invalid")]
    InvalidPatchNormalizationDecimal,
    #[error("patch input normalization is invalid")]
    InvalidPatchInputNormalization,
    #[error("multiscale embedding derivation is invalid")]
    InvalidMultiscaleEmbeddingDerivation,
    #[error("multiscale embedding support is invalid")]
    InvalidMultiscaleEmbeddingSupport,
    #[error("multiscale support artifact dependency roles must be distinct")]
    DuplicateMultiscaleSupportArtifactDependency,
    #[error("cell-patch link producer is invalid")]
    InvalidCellPatchLinkProducer,
    #[error("cell-patch producer artifact dependency roles must be distinct")]
    DuplicateCellPatchProducerArtifactDependency,
    #[error("patch-region assessment record does not match the complete assessment")]
    PatchRegionAssessmentRecordMismatch,
    #[error("multiscale embedding provenance is invalid")]
    InvalidMultiscaleEmbeddingProvenance,
    #[error("multiscale provenance artifact dependency roles must be distinct")]
    DuplicateMultiscaleProvenanceArtifactDependency,
    #[error("multiscale provenance support does not match its closed variant")]
    MultiscaleProvenanceSupportMismatch,
    #[error("multiscale provenance derivation does not match its closed variant")]
    MultiscaleProvenanceDerivationMismatch,
    #[error("derived embedding finalization inputs do not match the verified graph")]
    DerivedEmbeddingFinalizationBindingMismatch,
    #[error("derived embedding contributor rows {required} exceed budget {maximum}")]
    DerivedEmbeddingContributorBudgetExceeded { required: u64, maximum: u64 },
    #[error("derived embedding component accumulations {required} exceed budget {maximum}")]
    DerivedEmbeddingComponentBudgetExceeded { required: u64, maximum: u64 },
    #[error("multiscale table artifact dependency roles must be distinct")]
    DuplicateMultiscaleTableArtifactDependency,
    #[error("multiscale embedding rows must exactly match the expected set")]
    RowSetMismatch,
    #[error("multiscale embedding row vector is inconsistent with its status")]
    StatusVectorMismatch,
    #[error("multiscale embedding dimension mismatch: expected {expected}, observed {observed}")]
    DimensionMismatch { expected: usize, observed: usize },
    #[error("multiscale embedding component at row {row}, column {column} is non-finite")]
    NonFiniteComponent { row: usize, column: usize },
    #[error("multiscale embedding row index {index} is outside row count {row_count}")]
    RowOutOfBounds { index: usize, row_count: usize },
    #[error(
        "multiscale row block start {start} with count {row_count} is outside table rows {table_row_count}"
    )]
    RowBlockOutOfBounds {
        start: usize,
        row_count: usize,
        table_row_count: usize,
    },
    #[error("multiscale QC scan maximum block rows must be positive")]
    ZeroScanBlockRows,
}

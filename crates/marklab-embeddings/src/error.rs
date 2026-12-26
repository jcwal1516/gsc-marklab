use thiserror::Error;

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum EmbeddingError {
    #[error("embedding dimension and required pixel extents must be positive")]
    ZeroDimension,
    #[error("embedding size calculation overflowed")]
    SizeOverflow,
    #[error("embedding retained bytes {required} exceed budget {maximum}")]
    RetainedByteBudgetExceeded { required: usize, maximum: usize },
    #[error("embedding allocation failed for {requested} bytes")]
    AllocationFailed { requested: usize },
    #[error("expected cells must be strictly increasing and unique")]
    NonCanonicalCellOrder,
    #[error("expected-cell selection rule is invalid")]
    InvalidSelectionRule,
    #[error("embedding binary encoding is malformed or noncanonical")]
    InvalidBinaryEncoding,
    #[error("encoded input bytes {observed} exceed budget {maximum}")]
    EncodedByteBudgetExceeded { observed: usize, maximum: usize },
    #[error("source-local cell identifier {}", marklab_core::IDENTIFIER_RULE)]
    InvalidSourceCellId,
    #[error("source-local identity-map keys must be strictly increasing and unique")]
    NonCanonicalSourceOrder,
    #[error("identity-map range must be a one-to-one match for the expected cell set")]
    IdentityMapRangeMismatch,
    #[error("embedding rows must exactly match expected cells in canonical order")]
    RowSetMismatch,
    #[error("embedding row vector is inconsistent with its status")]
    StatusVectorMismatch,
    #[error("embedding row dimension mismatch: expected {expected}, observed {observed}")]
    DimensionMismatch { expected: usize, observed: usize },
    #[error("embedding component at row {row}, column {column} is non-finite")]
    NonFiniteComponent { row: usize, column: usize },
    #[error("embedding row index {index} is outside row count {row_count}")]
    RowOutOfBounds { index: usize, row_count: usize },
    #[error(
        "embedding row block start {start} with count {row_count} is outside table rows {table_row_count}"
    )]
    RowBlockOutOfBounds {
        start: usize,
        row_count: usize,
        table_row_count: usize,
    },
    #[error("embedding QC scan maximum block rows must be positive")]
    ZeroScanBlockRows,
    #[error("positive rational must be nonzero, reduced, and have a nonzero denominator")]
    InvalidPositiveRational,
    #[error("embedding spatial context is inconsistent with the coordinate registry")]
    InvalidSpatialContext,
    #[error("embedding spatial-context JSON is invalid or noncanonical")]
    InvalidCanonicalJson,
    #[error("embedding row link must exactly match expected cells in canonical order")]
    RowLinkSetMismatch,
    #[error("embedding row-link cell is absent from the hierarchy")]
    RowLinkCellMissingFromHierarchy,
    #[error("source-cell rows must be unique, gap-free, and zero-based")]
    InvalidSourceCellRows,
    #[error("source-embedding rows must be unique, gap-free, and zero-based")]
    InvalidSourceEmbeddingRows,
    #[error("embedding row-link rows {observed} exceed maximum {maximum}")]
    RowCountExceeded { observed: usize, maximum: usize },
    #[error("embedding row-link status is inconsistent with source-embedding-row presence")]
    StatusEmbeddingRowMismatch,
    #[error("embedding artifact dependencies must be distinct")]
    DuplicateArtifactDependency,
    #[error("cell-embedding artifact records, shape, or logical identity do not match")]
    ArtifactBindingMismatch,
    #[error("embedding canonical decimal is invalid")]
    InvalidCanonicalDecimal,
    #[error("cell-embedding provenance is invalid or incomplete")]
    InvalidProvenance,
    #[error("cell-embedding provenance is incomplete")]
    ProvenanceIncomplete,
    #[error("cell-embedding provenance JSON is invalid or noncanonical")]
    InvalidProvenanceJson,
}

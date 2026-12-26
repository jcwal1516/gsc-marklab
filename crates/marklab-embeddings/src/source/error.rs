use thiserror::Error;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SourceFileKind {
    Npy,
    Csv,
    Manifest,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CellVitCsvField {
    CellId,
    CaseId,
    SpecimenId,
    Timepoint,
    FragmentId,
    RoiId,
    NativeRow,
    EmbeddingRow,
    XPx,
    YPx,
    XUm,
    YUm,
    CellTypeId,
    CellTypeLabel,
    TypeProbability,
    NucleusAreaUm2,
    NucleusPerimeterUm,
    Eccentricity,
    Solidity,
    Circularity,
    QcPass,
    Block500Id,
    Split,
}

impl CellVitCsvField {
    #[cfg(feature = "csv")]
    pub(crate) fn index(self) -> usize {
        match self {
            Self::CellId => 0,
            Self::CaseId => 1,
            Self::SpecimenId => 2,
            Self::Timepoint => 3,
            Self::FragmentId => 4,
            Self::RoiId => 5,
            Self::NativeRow => 6,
            Self::EmbeddingRow => 7,
            Self::XPx => 8,
            Self::YPx => 9,
            Self::XUm => 10,
            Self::YUm => 11,
            Self::CellTypeId => 12,
            Self::CellTypeLabel => 13,
            Self::TypeProbability => 14,
            Self::NucleusAreaUm2 => 15,
            Self::NucleusPerimeterUm => 16,
            Self::Eccentricity => 17,
            Self::Solidity => 18,
            Self::Circularity => 19,
            Self::QcPass => 20,
            Self::Block500Id => 21,
            Self::Split => 22,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CsvFailure {
    /// RFC 4180 quote or record-termination syntax is malformed.
    InvalidRecordSyntax,
    WrongHeader,
    WrongFieldCount,
    EmptyField,
    InvalidUtf8,
    InvalidIdentifier,
    DuplicateSourceCellId,
    InvalidUnsigned,
    InvalidDecimal,
    OutOfRange,
    InvalidQcPass,
    InvalidToken,
    SourceRowMismatch,
    EmptySource,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NpyFailure {
    InvalidMagic,
    UnsupportedVersion,
    InvalidHeaderLength,
    InvalidHeaderEncoding,
    InvalidHeaderAlignment,
    InvalidHeaderGrammar,
    DuplicateHeaderKey,
    UnknownHeaderKey,
    UnsupportedDescriptor,
    FortranOrder,
    InvalidShape,
    WrongDimension,
    RowLimitExceeded,
    InvalidPadding,
    PayloadLengthMismatch,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ImportFailure {
    EmptyExpectedCells,
    ArtifactBindingMismatch,
    ArtifactUnavailable,
    IdentityMapMismatch,
    VerifiedGraphMismatch,
    HierarchyMismatch,
    DomainConstruction,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ManifestFailure {
    InvalidJson,
    InvalidProfile,
    InvalidHash,
    InvalidSensitiveString,
    RowCountMismatch,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReconciliationFailure {
    Empty,
    BundleLimitExceeded,
    DuplicateBundle,
    DimensionMismatch,
}

/// Bounded reader operation that failed without exposing a path or source value.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SourceIoOperation {
    InspectLength,
    Seek,
    Read,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SourceIoFailure {
    UnexpectedEnd,
    Other,
}

#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum SourceBundleError {
    #[error("{file:?} bytes {observed} exceed file budget {maximum}")]
    FileByteBudgetExceeded {
        file: SourceFileKind,
        observed: u64,
        maximum: u64,
    },
    #[error("NPY header bytes {observed} exceed maximum {maximum}")]
    HeaderByteBudgetExceeded { observed: u64, maximum: u64 },
    #[error("CSV record {record} bytes {observed} exceed maximum {maximum}")]
    CsvRecordByteBudgetExceeded {
        /// Zero-based logical record, including header record zero.
        record: u64,
        observed: u64,
        maximum: u64,
    },
    #[error("source retained bytes {required} exceed budget {maximum}")]
    RetainedByteBudgetExceeded { required: usize, maximum: usize },
    #[error("decoded source bytes {required} exceed budget {maximum}")]
    DecodedByteBudgetExceeded { required: u64, maximum: u64 },
    #[error("source-bundle size calculation overflowed")]
    SizeOverflow,
    #[error("source-bundle allocation failed for {requested} bytes")]
    AllocationFailed { requested: usize },
    #[error("NPY source violates the frozen profile: {reason:?}")]
    Npy { reason: NpyFailure },
    #[error("CSV source violates the frozen profile at row {row:?}, field {field:?}: {reason:?}")]
    Csv {
        /// Zero-based data row, excluding the header, when available.
        row: Option<u64>,
        field: Option<CellVitCsvField>,
        reason: CsvFailure,
    },
    #[error("source row count mismatch: NPY {npy}, CSV {csv}")]
    RowCountMismatch { npy: u64, csv: u64 },
    #[error("source promotion import failed: {reason:?}")]
    Import { reason: ImportFailure },
    #[error("source reconciliation manifest failed: {reason:?}")]
    Manifest { reason: ManifestFailure },
    #[error("source-bundle reconciliation failed: {reason:?}")]
    Reconciliation { reason: ReconciliationFailure },
    #[error("NPY source component is non-finite at row {row}, column {column}")]
    NonFiniteSourceComponent { row: u64, column: u32 },
    #[error("NPY source component index is outside the validated matrix")]
    SourceValueOutOfBounds,
    /// A reader failed without exposing implementation text or an ambient path.
    #[error("source reader failed during {operation:?}: {reason:?}")]
    Io {
        operation: SourceIoOperation,
        reason: SourceIoFailure,
    },
}

use thiserror::Error;

use super::EmbeddingColumnarBudgets;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ArrowIpcFailure {
    InvalidMagic,
    InvalidFooterLength,
    InvalidFooter,
    UnsupportedVersion,
    DictionaryBatch,
    ForbiddenFeature,
    InvalidCanonicalRows,
    FileCustomMetadata,
    InvalidSchema,
    InvalidApplicationMetadata,
    InvalidBlock,
    InvalidMessage,
    InvalidRowCount,
    InvalidFieldNodes,
    InvalidBuffers,
    /// A bounded seek or read failed without exposing the underlying artifact path.
    ArtifactRead,
    /// The stock Arrow decoder rejected bytes that passed raw preflight.
    StockDecode,
    InvalidCellOrder,
    InvalidStatus,
    InvalidComponent,
    LogicalDigestMismatch,
}

/// Closed, privacy-safe rejection code for canonical Parquet inputs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ParquetFailure {
    InvalidMagic,
    InvalidFooterLength,
    InvalidFooter,
    InvalidSchema,
    InvalidMetadata,
    InvalidRowCount,
    InvalidRowGroup,
    InvalidColumnChunk,
    InvalidPageHeader,
    InvalidPage,
    UnsupportedEncoding,
    UnsupportedCompression,
    ForbiddenAuxiliaryData,
    ForbiddenFeature,
    InvalidCanonicalRows,
    InvalidCellOrder,
    InvalidStatus,
    InvalidComponent,
    LogicalDigestMismatch,
    StockDecode,
    ArtifactRead,
}

/// Bounded, redacted embedding physical-format failure.
#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum ColumnarError {
    #[error("columnar file bytes {observed} exceed budget {maximum}")]
    FileByteBudgetExceeded { observed: u64, maximum: u64 },
    #[error("columnar retained bytes {required} exceed budget {maximum}")]
    RetainedByteBudgetExceeded { required: usize, maximum: usize },
    #[error("columnar row-group bytes {required} exceed budget {maximum}")]
    RowGroupByteBudgetExceeded { required: usize, maximum: usize },
    #[error("columnar decoded bytes {required} exceed budget {maximum}")]
    DecodedByteBudgetExceeded { required: u64, maximum: u64 },
    /// The index at the end of a Parquet file has no room for this many rows.
    #[error("a Parquet embedding file holds at most {maximum} rows of this table, not {rows}")]
    RowLimitExceeded { rows: usize, maximum: usize },
    /// A checked physical offset, length, row, or component calculation overflowed.
    #[error("columnar size calculation overflowed")]
    SizeOverflow,
    #[error("columnar artifact binding mismatch")]
    ArtifactBindingMismatch,
    #[error("columnar allocation failed for {requested} bytes")]
    AllocationFailed { requested: usize },
    /// Canonical Arrow writer construction or output failed without exposing library text.
    #[error("canonical Arrow writer failed")]
    ArrowWriter,
    /// Canonical Parquet writer construction or output failed without exposing library text.
    #[error("canonical Parquet writer failed")]
    ParquetWriter,
    #[error("Arrow IPC file violates the canonical profile: {reason:?}")]
    Arrow { reason: ArrowIpcFailure },
    #[error("Parquet file violates the canonical profile: {reason:?}")]
    Parquet { reason: ParquetFailure },
}

pub(crate) fn enforce_file_budget(
    observed: u64,
    budgets: EmbeddingColumnarBudgets,
) -> Result<(), ColumnarError> {
    if observed > budgets.maximum_file_bytes() {
        return Err(ColumnarError::FileByteBudgetExceeded {
            observed,
            maximum: budgets.maximum_file_bytes(),
        });
    }
    Ok(())
}

pub(crate) fn enforce_retained_budget(
    required: usize,
    budgets: EmbeddingColumnarBudgets,
) -> Result<(), ColumnarError> {
    if required > budgets.maximum_retained_bytes() {
        return Err(ColumnarError::RetainedByteBudgetExceeded {
            required,
            maximum: budgets.maximum_retained_bytes(),
        });
    }
    Ok(())
}

pub(crate) fn enforce_row_group_budget(
    required: usize,
    budgets: EmbeddingColumnarBudgets,
) -> Result<(), ColumnarError> {
    if required > budgets.maximum_row_group_bytes() {
        return Err(ColumnarError::RowGroupByteBudgetExceeded {
            required,
            maximum: budgets.maximum_row_group_bytes(),
        });
    }
    Ok(())
}

pub(crate) fn enforce_decoded_budget(
    required: u64,
    budgets: EmbeddingColumnarBudgets,
) -> Result<(), ColumnarError> {
    if required > budgets.maximum_decoded_bytes() {
        return Err(ColumnarError::DecodedByteBudgetExceeded {
            required,
            maximum: budgets.maximum_decoded_bytes(),
        });
    }
    Ok(())
}

#[derive(Debug, Error)]
pub enum ColumnarPublicationError {
    #[error(transparent)]
    Columnar(#[from] ColumnarError),
    #[error("canonical columnar artifact declaration failed")]
    Declaration,
    #[error(transparent)]
    Store(#[from] marklab_project::ArtifactStoreError),
}

impl ColumnarPublicationError {
    pub(crate) fn declaration<T>(_: T) -> Self {
        Self::Declaration
    }
}

#[cfg(feature = "csv")]
mod csv;
mod error;
#[cfg(feature = "csv")]
mod import;
#[cfg(feature = "csv")]
mod manifest;
mod npy;
#[cfg(feature = "csv")]
mod reconciliation;

#[cfg(feature = "csv")]
pub use csv::CellVitCsvSummary;
pub use error::{
    CellVitCsvField, CsvFailure, ImportFailure, ManifestFailure, NpyFailure, ReconciliationFailure,
    SourceBundleError, SourceFileKind, SourceIoFailure, SourceIoOperation,
};
#[cfg(feature = "csv")]
pub use import::{
    import_cellvit_he_bundle_bytes, import_cellvit_he_bundle_from_store,
    import_cellvit_he_bundle_readers, CellVitHeArtifactBindings, CellVitHeImportCandidate,
    CellVitHeImportRequest, ImportedCellVitHeBundle,
};
pub use npy::{
    CellVitNpyMatrix, CellVitNpySummary, EmbeddingNpyMatrix, EmbeddingNpySummary, NpyVersion,
};
#[cfg(feature = "csv")]
pub use reconciliation::{
    MissingPromotionField, SourceBundleReconciler, SourceBundleReconciliation,
};

use std::io::{ErrorKind, Read, SeekFrom};

use marklab_project::ArtifactReadSeek;

fn require_file_bytes(
    file: SourceFileKind,
    observed: u64,
    maximum: u64,
) -> Result<(), SourceBundleError> {
    if observed > maximum {
        return Err(SourceBundleError::FileByteBudgetExceeded {
            file,
            observed,
            maximum,
        });
    }
    Ok(())
}

fn bounded_length(
    reader: &mut dyn ArtifactReadSeek,
    file: SourceFileKind,
    maximum: u64,
) -> Result<u64, SourceBundleError> {
    let observed = reader
        .seek(SeekFrom::End(0))
        .map_err(|error| io_error(SourceIoOperation::InspectLength, &error))?;
    require_file_bytes(file, observed, maximum)?;
    Ok(observed)
}

fn rewind(reader: &mut dyn ArtifactReadSeek) -> Result<(), SourceBundleError> {
    reader
        .seek(SeekFrom::Start(0))
        .map_err(|error| io_error(SourceIoOperation::Seek, &error))?;
    Ok(())
}

fn read_exact(
    reader: &mut dyn ArtifactReadSeek,
    bytes: &mut [u8],
) -> Result<(), SourceBundleError> {
    reader
        .read_exact(bytes)
        .map_err(|error| io_error(SourceIoOperation::Read, &error))
}

/// Retries `Interrupted`, which a single `read` and the CSV parser both report as a failure.
struct RetryingReader<'a>(&'a mut dyn ArtifactReadSeek);

impl Read for RetryingReader<'_> {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        loop {
            match self.0.read(buffer) {
                Err(error) if error.kind() == ErrorKind::Interrupted => {}
                result => return result,
            }
        }
    }
}

fn enforce_retained(
    required: usize,
    budgets: SourceBundleBudgets,
) -> Result<(), SourceBundleError> {
    if required > budgets.maximum_retained_bytes() {
        return Err(SourceBundleError::RetainedByteBudgetExceeded {
            required,
            maximum: budgets.maximum_retained_bytes(),
        });
    }
    Ok(())
}

fn io_error(operation: SourceIoOperation, error: &std::io::Error) -> SourceBundleError {
    SourceBundleError::Io {
        operation,
        reason: if error.kind() == ErrorKind::UnexpectedEof {
            SourceIoFailure::UnexpectedEnd
        } else {
            SourceIoFailure::Other
        },
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SourceBundleBudgets {
    maximum_npy_file_bytes: u64,
    maximum_csv_file_bytes: u64,
    maximum_manifest_file_bytes: u64,
    maximum_retained_bytes: usize,
    maximum_decoded_bytes: u64,
}

impl SourceBundleBudgets {
    pub fn new(
        maximum_npy_file_bytes: u64,
        maximum_csv_file_bytes: u64,
        maximum_manifest_file_bytes: u64,
        maximum_retained_bytes: usize,
        maximum_decoded_bytes: u64,
    ) -> Self {
        Self {
            maximum_npy_file_bytes,
            maximum_csv_file_bytes,
            maximum_manifest_file_bytes,
            maximum_retained_bytes,
            maximum_decoded_bytes,
        }
    }

    pub fn maximum_npy_file_bytes(self) -> u64 {
        self.maximum_npy_file_bytes
    }

    pub fn maximum_csv_file_bytes(self) -> u64 {
        self.maximum_csv_file_bytes
    }

    pub fn maximum_manifest_file_bytes(self) -> u64 {
        self.maximum_manifest_file_bytes
    }

    pub fn maximum_retained_bytes(self) -> usize {
        self.maximum_retained_bytes
    }

    pub fn maximum_decoded_bytes(self) -> u64 {
        self.maximum_decoded_bytes
    }

    #[cfg(feature = "csv")]
    pub(crate) fn with_maximum_retained_bytes(self, maximum_retained_bytes: usize) -> Self {
        Self {
            maximum_retained_bytes,
            ..self
        }
    }
}

use std::{fs::File, io::Write, path::Path, sync::Arc};

use arrow::{array::RecordBatch, datatypes::Schema};
use parquet::arrow::arrow_writer::ArrowWriter;

use crate::errors::{MarklabError, Result};

/// Write one record batch as a Parquet file at `path`. `encode_error` builds the caller's error
/// variant from an Arrow or Parquet failure message.
pub(crate) fn write_record_batch(
    path: &Path,
    schema: Arc<Schema>,
    batch: &RecordBatch,
    encode_error: fn(String) -> MarklabError,
) -> Result<()> {
    let file = File::create(path).map_err(|source| MarklabError::io(path, source))?;
    encode_record_batch(file, schema, batch, encode_error)
}

/// Encode one record batch as a Parquet file into `output`.
pub(crate) fn encode_record_batch(
    output: impl Write + Send,
    schema: Arc<Schema>,
    batch: &RecordBatch,
    encode_error: fn(String) -> MarklabError,
) -> Result<()> {
    let mut writer =
        ArrowWriter::try_new(output, schema, None).map_err(|err| encode_error(err.to_string()))?;
    writer
        .write(batch)
        .map_err(|err| encode_error(err.to_string()))?;
    writer
        .close()
        .map_err(|err| encode_error(err.to_string()))?;
    Ok(())
}

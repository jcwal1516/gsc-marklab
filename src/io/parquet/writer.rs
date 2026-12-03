use std::{fs::File, path::Path, sync::Arc};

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
    let mut writer =
        ArrowWriter::try_new(file, schema, None).map_err(|err| encode_error(err.to_string()))?;
    writer
        .write(batch)
        .map_err(|err| encode_error(err.to_string()))?;
    writer
        .close()
        .map_err(|err| encode_error(err.to_string()))?;
    Ok(())
}

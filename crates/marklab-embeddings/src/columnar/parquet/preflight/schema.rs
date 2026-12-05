use crate::columnar::parquet::format::SchemaElement;

use crate::columnar::parquet::schema::is_embedding_schema;
use crate::columnar::{ColumnarError, ParquetFailure};

use super::super::profile::ROOT_NAME;
use super::parquet_failure;

pub(super) fn validate_schema(schema: &[SchemaElement]) -> Result<(), ColumnarError> {
    if !is_embedding_schema(schema, ROOT_NAME, "cell_id") {
        return Err(parquet_failure(ParquetFailure::InvalidSchema));
    }
    Ok(())
}

use arrow::datatypes::Schema;
use marklab_parquet::WriterProperties;

use crate::columnar::{
    multiscale::matrix::{matrix_metadata, validate_matrix_domain, MultiscaleMatrixTable},
    parquet::profile::profile_properties,
    ColumnarError,
};
use crate::multiscale::physical::SpatialPhysicalEncoding;

pub(in crate::columnar::parquet) const COLUMN_COUNT: usize = 3;

pub(in crate::columnar::parquet) fn schema(
    table: &dyn MultiscaleMatrixTable,
) -> Result<Schema, ColumnarError> {
    Ok(Schema::new(
        crate::columnar::multiscale::matrix_schema_fields(
            table.profile(),
            table.dimension(),
            SpatialPhysicalEncoding::Parquet,
        )?,
    ))
}

pub(in crate::columnar::parquet) fn writer_properties(
    table: &dyn MultiscaleMatrixTable,
) -> Result<WriterProperties, ColumnarError> {
    validate_matrix_domain(table)?;
    let metadata = matrix_metadata(SpatialPhysicalEncoding::Parquet, table)?;
    Ok(profile_properties(table.profile().parquet_root(), metadata))
}

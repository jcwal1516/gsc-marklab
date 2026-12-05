use crate::columnar::parquet::format::{ConvertedType, FieldRepetitionType, SchemaElement, Type};

use crate::columnar::parquet::schema::{is_group, is_required_utf8 as is_utf8};
use crate::columnar::{ColumnarError, ParquetFailure};

use super::super::profile::ROOT_NAME;
use super::parquet_failure;

pub(super) fn validate_schema(schema: &[SchemaElement]) -> Result<(), ColumnarError> {
    if schema.len() != 6
        || !is_group(&schema[0], ROOT_NAME, None, 3, None, false)
        || !is_utf8(&schema[1], "cell_id")
        || !is_group(
            &schema[2],
            "embedding",
            Some(FieldRepetitionType::REQUIRED),
            1,
            Some(ConvertedType::LIST),
            true,
        )
        || !is_group(
            &schema[3],
            "list",
            Some(FieldRepetitionType::REPEATED),
            1,
            None,
            false,
        )
        || schema[4].type_ != Some(Type::FLOAT)
        || schema[4].type_length.is_some()
        || schema[4].repetition_type != Some(FieldRepetitionType::REQUIRED)
        || schema[4].name != "element"
        || schema[4].num_children.is_some()
        || schema[4].converted_type.is_some()
        || schema[4].scale.is_some()
        || schema[4].precision.is_some()
        || schema[4].field_id.is_some()
        || schema[4].logical_type.is_some()
        || !is_utf8(&schema[5], "embedding_status")
    {
        return Err(parquet_failure(ParquetFailure::InvalidSchema));
    }
    Ok(())
}

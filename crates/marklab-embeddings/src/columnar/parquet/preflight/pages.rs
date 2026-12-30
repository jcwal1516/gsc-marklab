use crate::columnar::{ColumnarError, ParquetFailure};

use super::super::{
    columns::validate_page_sequence,
    levels::LevelPattern,
    physical::{validate_fixed_width, validate_level_stream, visit_plain_strings},
    profile::ROW_GROUP_ROWS,
};
use super::parquet_failure;

#[derive(Clone, Copy)]
pub(super) struct ValidatedPages {
    pub(super) page_count: usize,
    pub(super) string_payload_bytes: usize,
}

pub(super) fn validate_pages(
    chunk: &[u8],
    column_index: usize,
    rows: usize,
    dimension: u32,
) -> Result<ValidatedPages, ColumnarError> {
    let dimension = usize::try_from(dimension).map_err(|_| ColumnarError::SizeOverflow)?;
    let mut string_payload_bytes = 0_usize;
    let page_count = validate_page_sequence(
        chunk,
        rows,
        ParquetFailure::InvalidPageHeader,
        |physical, _| {
            let invalid = || parquet_failure(ParquetFailure::InvalidPage);
            let page = physical
                .header
                .data_page_header_v2
                .as_ref()
                .ok_or_else(invalid)?;
            let page_rows = usize::try_from(page.num_rows).map_err(|_| invalid())?;
            let page_values = usize::try_from(page.num_values).map_err(|_| invalid())?;
            let definition_bytes =
                usize::try_from(page.definition_levels_byte_length).map_err(|_| invalid())?;
            let repetition_bytes =
                usize::try_from(page.repetition_levels_byte_length).map_err(|_| invalid())?;
            let level_bytes = definition_bytes
                .checked_add(repetition_bytes)
                .ok_or(ColumnarError::SizeOverflow)?;
            let expected_page_values = if column_index == 1 {
                page_rows
                    .checked_mul(dimension)
                    .ok_or(ColumnarError::SizeOverflow)?
            } else {
                page_rows
            };
            let body = physical.body;
            if page_rows == 0
                || page_rows > ROW_GROUP_ROWS
                || page_values != expected_page_values
                || page.num_nulls != 0
                || level_bytes > body.len()
                || (column_index == 1 && (definition_bytes == 0 || repetition_bytes == 0))
                || (column_index != 1 && level_bytes != 0)
            {
                return Err(invalid());
            }
            let values = &body[level_bytes..];
            if column_index == 1 {
                validate_level_stream(
                    &body[..repetition_bytes],
                    page_values,
                    LevelPattern::FixedListRepetition { dimension },
                )?;
                validate_level_stream(
                    &body[repetition_bytes..level_bytes],
                    page_values,
                    LevelPattern::AllOne,
                )?;
                validate_fixed_width(values, page_values, size_of::<f32>())?;
            } else {
                visit_plain_strings(values, page_values, |_, value| {
                    string_payload_bytes = string_payload_bytes
                        .checked_add(value.ok_or_else(invalid)?.len())
                        .ok_or(ColumnarError::SizeOverflow)?;
                    Ok(())
                })?;
            }
            Ok(page_rows)
        },
    )?;
    Ok(ValidatedPages {
        page_count,
        string_payload_bytes,
    })
}

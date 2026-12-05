use std::io::{Cursor, Read, Seek};

use marklab_project::ContentDigest;
use parquet::file::metadata::ParquetMetaData;

use crate::columnar::parquet::{
    columns::{
        footer_compact_limits, prepare_profile, read_column_chunk, validate_application_metadata,
        validate_column_chunk, validate_page_sequence, validate_row_counts, FooterLimits,
        PreparedProfile, MAXIMUM_PROFILE_COLUMNS,
    },
    format::{FieldRepetitionType, SchemaElement, Type},
    levels::check_level_stream,
    multiscale::preflight::preflight_summary,
    physical::{decode_stock_metadata, read_footer, RawFooter},
    profile::{PAGE_ROWS, ROW_GROUP_ROWS},
    schema::{is_flat_group, is_required_utf8, is_unsigned_u64},
};
use crate::{CellPatchAssignment, CellPatchAssignmentMode, CellPatchLink};

pub(super) use super::super::super::physical::parquet_failure;
use super::super::super::physical::{
    level_error, validate_fixed_width, validate_plain_strings, validate_plain_u64,
    validate_row_group_tree, validate_strings,
};
use super::profile::{CellPatchParquetProfile, ASSIGNMENT_ROOT, EDGE_COLUMNS, EDGE_ROOT};
use crate::columnar::{
    logical::{aggregate_decoded_bytes, sum_blocks},
    multiscale::{
        cell_patch_metadata, edge_decoded_bytes, enforce_decoded_budget, enforce_file_budget,
        validate_cell_patch_domain,
    },
    ColumnarError, EmbeddingColumnarBudgets, ParquetFailure,
};
use crate::multiscale::physical::SpatialPhysicalEncoding;

preflight_summary!(
    CellPatchAssignmentParquetPreflight,
    "Validated structural declaration for one canonical cell-patch Parquet table."
);
preflight_summary!(
    CellPatchEdgeParquetPreflight,
    "Validated structural declaration for one canonical cell-patch Parquet table."
);

pub(super) struct CommonParquetPreflight {
    pub(super) row_count: u64,
    pub(super) row_group_count: u32,
    pub(super) encoded_byte_len: u64,
    pub(super) content_digest: ContentDigest,
    pub(super) retained_preflight_bytes: usize,
    pub(super) metadata: ParquetMetaData,
}

/// Raw-preflight borrowed canonical cell-patch assignment Parquet bytes.
pub fn preflight_cell_patch_assignment_table_parquet_bytes(
    bytes: &[u8],
    link: &CellPatchLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<CellPatchAssignmentParquetPreflight, ColumnarError> {
    preflight_bytes(bytes, CellPatchParquetProfile::Assignment, link, budgets)
        .map(|common| CellPatchAssignmentParquetPreflight::from_common(&common))
}

/// Raw-preflight borrowed canonical cell-patch edge Parquet bytes.
pub fn preflight_cell_patch_edge_table_parquet_bytes(
    bytes: &[u8],
    link: &CellPatchLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<CellPatchEdgeParquetPreflight, ColumnarError> {
    preflight_bytes(bytes, CellPatchParquetProfile::Edge, link, budgets)
        .map(|common| CellPatchEdgeParquetPreflight::from_common(&common))
}

fn preflight_bytes(
    bytes: &[u8],
    profile: CellPatchParquetProfile,
    link: &CellPatchLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<CommonParquetPreflight, ColumnarError> {
    let encoded = u64::try_from(bytes.len()).map_err(|_| ColumnarError::SizeOverflow)?;
    enforce_file_budget(encoded, budgets)?;
    prepare_reader(
        &mut Cursor::new(bytes),
        encoded,
        ContentDigest::from_bytes(bytes),
        profile,
        link,
        budgets,
    )
}

pub(super) fn prepare_reader<R: Read + Seek + ?Sized>(
    reader: &mut R,
    encoded_byte_len: u64,
    content_digest: ContentDigest,
    profile: CellPatchParquetProfile,
    link: &CellPatchLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<CommonParquetPreflight, ColumnarError> {
    enforce_file_budget(encoded_byte_len, budgets)?;
    validate_cell_patch_domain(link)?;
    let row_count = profile.row_count(link);
    enforce_decoded_budget(decoded_bytes(profile, link)?, budgets)?;
    let metadata = cell_patch_metadata(profile.role(), SpatialPhysicalEncoding::Parquet, link);
    let prepared = match profile {
        CellPatchParquetProfile::Assignment => prepare_profile(
            reader,
            encoded_byte_len,
            link.assignments(),
            ASSIGNMENT_ROOT,
            &metadata,
            FooterLimits::PerColumn,
            budgets,
        )?,
        CellPatchParquetProfile::Edge => {
            prepare_edges(reader, encoded_byte_len, link, &metadata, budgets)?
        }
    };
    Ok(CommonParquetPreflight {
        row_count: u64::try_from(row_count).map_err(|_| ColumnarError::SizeOverflow)?,
        row_group_count: u32::try_from(prepared.row_group_count)
            .map_err(|_| ColumnarError::SizeOverflow)?,
        encoded_byte_len,
        content_digest,
        retained_preflight_bytes: prepared.retained_preflight_bytes,
        metadata: prepared.metadata,
    })
}

/// Preflight the edge footer, row groups and pages; the optional weight columns keep their own
/// schema, definition-level and null-count checks.
fn prepare_edges<R: Read + Seek + ?Sized>(
    reader: &mut R,
    encoded_byte_len: u64,
    link: &CellPatchLink,
    expected_metadata: &[(String, String)],
    budgets: EmbeddingColumnarBudgets,
) -> Result<PreparedProfile, ColumnarError> {
    let row_count = link.edge_count();
    let RawFooter {
        footer,
        raw,
        footer_start,
        raw_retained,
        stock_retained,
    } = read_footer(
        reader,
        encoded_byte_len,
        || {
            footer_compact_limits(
                row_count.div_ceil(ROW_GROUP_ROWS),
                EDGE_COLUMNS,
                expected_metadata.len(),
            )
        },
        budgets,
    )?;
    let mut retained = raw_retained.max(stock_retained);
    validate_row_counts(&raw, row_count)?;
    validate_edge_schema(&raw.schema)?;
    validate_application_metadata(&raw, expected_metadata)?;
    validate_row_group_tree::<MAXIMUM_PROFILE_COLUMNS, _, _>(
        footer_start,
        &raw,
        row_count,
        EDGE_COLUMNS,
        budgets,
        |column, rows, chunk| {
            let (expected_type, expected_path) = edge_column_profile(column)?;
            validate_column_chunk(chunk, expected_type, expected_path, rows)
        },
        |start, end, column, group_start, rows| {
            let chunk =
                read_column_chunk(reader, start, end, raw_retained, &mut retained, budgets)?;
            validate_edge_pages(
                &chunk,
                start,
                start,
                end,
                column,
                group_start,
                rows,
                link.mode(),
                Some(link),
            )
        },
    )?;
    let row_group_count = raw.row_groups.len();
    drop(raw);
    let metadata = decode_stock_metadata(&footer, row_count, stock_retained)?;
    Ok(PreparedProfile {
        metadata,
        retained_preflight_bytes: retained,
        row_group_count,
    })
}

/// Validate the Data Page V2 sequence of one edge column chunk. The weight columns are optional:
/// all null or all present by mode, with definition levels to match.
#[allow(clippy::too_many_arguments)]
pub(in crate::columnar::parquet) fn validate_edge_pages(
    bytes: &[u8],
    base_offset: usize,
    start: usize,
    end: usize,
    column_index: usize,
    group_start_row: usize,
    group_rows: usize,
    mode: CellPatchAssignmentMode,
    link: Option<&CellPatchLink>,
) -> Result<usize, ColumnarError> {
    let optional = column_index >= 2;
    let present = mode == CellPatchAssignmentMode::DeclaredWeightedInterpolation;
    validate_page_sequence(
        bytes,
        base_offset,
        start,
        end,
        group_rows,
        |physical, page_start_row| {
            let page = physical
                .header
                .data_page_header_v2
                .as_ref()
                .ok_or_else(|| parquet_failure(ParquetFailure::InvalidPage))?;
            let rows = usize::try_from(page.num_rows)
                .map_err(|_| parquet_failure(ParquetFailure::InvalidPage))?;
            let values = usize::try_from(page.num_values)
                .map_err(|_| parquet_failure(ParquetFailure::InvalidPage))?;
            let nulls = usize::try_from(page.num_nulls)
                .map_err(|_| parquet_failure(ParquetFailure::InvalidPage))?;
            let definitions = usize::try_from(page.definition_levels_byte_length)
                .map_err(|_| parquet_failure(ParquetFailure::InvalidPage))?;
            let repetitions = usize::try_from(page.repetition_levels_byte_length)
                .map_err(|_| parquet_failure(ParquetFailure::InvalidPage))?;
            let expected_nulls = if optional && !present { rows } else { 0 };
            if rows == 0
                || rows != group_rows.saturating_sub(page_start_row).min(PAGE_ROWS)
                || values != rows
                || nulls != expected_nulls
                || repetitions != 0
                || (optional && definitions == 0)
                || (!optional && definitions != 0)
                || page_start_row
                    .checked_add(rows)
                    .is_none_or(|value| value > group_rows)
            {
                return Err(parquet_failure(ParquetFailure::InvalidPage));
            }
            let body = physical.body;
            if optional {
                validate_optional_levels(
                    body.get(..definitions)
                        .ok_or_else(|| parquet_failure(ParquetFailure::InvalidPage))?,
                    rows,
                    present,
                )?;
            }
            let data = body
                .get(definitions..)
                .ok_or_else(|| parquet_failure(ParquetFailure::InvalidPage))?;
            let absolute_start = group_start_row
                .checked_add(page_start_row)
                .ok_or(ColumnarError::SizeOverflow)?;
            if let Some(link) = link {
                validate_edge_values(data, column_index, absolute_start, rows, link)?;
            } else if column_index == 1 {
                validate_strings(data, rows)?;
            } else {
                validate_fixed_width(data, rows - expected_nulls, 8)?;
            }
            Ok(rows)
        },
    )
}

fn validate_edge_values(
    bytes: &[u8],
    column: usize,
    start: usize,
    rows: usize,
    link: &CellPatchLink,
) -> Result<(), ColumnarError> {
    let end = start.checked_add(rows).ok_or(ColumnarError::SizeOverflow)?;
    let selected = link
        .edges()
        .get(start..end)
        .ok_or_else(|| parquet_failure(ParquetFailure::InvalidPage))?;
    match column {
        0 => validate_plain_u64(bytes, selected.iter().map(|row| row.assignment_row())),
        1 => validate_plain_strings(bytes, selected.iter().map(|row| row.patch_id().as_str())),
        2 => validate_plain_u64(
            bytes,
            selected
                .iter()
                .filter_map(|row| row.weight().map(|weight| weight.numerator())),
        ),
        3 => validate_plain_u64(
            bytes,
            selected
                .iter()
                .filter_map(|row| row.weight().map(|weight| weight.denominator())),
        ),
        _ => Err(parquet_failure(ParquetFailure::InvalidPage)),
    }
}

fn validate_optional_levels(
    bytes: &[u8],
    expected_rows: usize,
    expected_present: bool,
) -> Result<(), ColumnarError> {
    check_level_stream(bytes, expected_rows, |_| Some(u8::from(expected_present)))
        .map_err(level_error)
}

/// Require the edge schema: two required leaves, then the two optional weight leaves.
pub(in crate::columnar::parquet) fn validate_edge_schema(
    schema: &[SchemaElement],
) -> Result<(), ColumnarError> {
    if schema.len() != EDGE_COLUMNS + 1
        || !is_flat_group(&schema[0], EDGE_ROOT, EDGE_COLUMNS as i32)
        || !is_unsigned_u64(&schema[1], "assignment_row", FieldRepetitionType::REQUIRED)
        || !is_required_utf8(&schema[2], "patch_id")
        || !is_unsigned_u64(
            &schema[3],
            "weight_numerator",
            FieldRepetitionType::OPTIONAL,
        )
        || !is_unsigned_u64(
            &schema[4],
            "weight_denominator",
            FieldRepetitionType::OPTIONAL,
        )
    {
        return Err(parquet_failure(ParquetFailure::InvalidSchema));
    }
    Ok(())
}

/// Physical type and path of one edge column chunk.
pub(in crate::columnar::parquet) fn edge_column_profile(
    index: usize,
) -> Result<(Type, &'static str), ColumnarError> {
    match index {
        0 => Ok((Type::INT64, "assignment_row")),
        1 => Ok((Type::BYTE_ARRAY, "patch_id")),
        2 => Ok((Type::INT64, "weight_numerator")),
        3 => Ok((Type::INT64, "weight_denominator")),
        _ => Err(parquet_failure(ParquetFailure::InvalidRowGroup)),
    }
}

fn decoded_bytes(
    profile: CellPatchParquetProfile,
    link: &CellPatchLink,
) -> Result<u64, ColumnarError> {
    match profile {
        CellPatchParquetProfile::Assignment => {
            aggregate_decoded_bytes::<CellPatchAssignment>(link.assignments(), ROW_GROUP_ROWS)
        }
        CellPatchParquetProfile::Edge => {
            sum_blocks(link.edges(), ROW_GROUP_ROWS, edge_decoded_bytes)
        }
    }
}

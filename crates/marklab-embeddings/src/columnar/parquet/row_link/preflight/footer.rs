use super::{pages::validate_pages_profile, *};

pub(in crate::columnar::parquet::row_link) fn preflight_cell_embedding_row_link_parquet_reader<
    R: Read + Seek + ?Sized,
>(
    reader: &mut R,
    encoded_byte_len: u64,
    content_digest: ContentDigest,
    expected: &ExpectedCellSet,
    row_link: &CellEmbeddingRowLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<CellEmbeddingRowLinkParquetPreflight, ColumnarError> {
    prepare_cell_embedding_row_link_parquet_reader(
        reader,
        encoded_byte_len,
        content_digest,
        expected,
        row_link,
        budgets,
    )
    .map(|prepared| prepared.summary)
}

pub(in crate::columnar::parquet::row_link) fn prepare_cell_embedding_row_link_parquet_reader<
    R: Read + Seek + ?Sized,
>(
    reader: &mut R,
    encoded_byte_len: u64,
    content_digest: ContentDigest,
    expected: &ExpectedCellSet,
    row_link: &CellEmbeddingRowLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<PreparedCellEmbeddingRowLinkParquet, ColumnarError> {
    enforce_file_budget(encoded_byte_len, budgets)?;
    if row_link.entries().len() > MAXIMUM_ROWS
        || row_link.entries().len() != expected.cells().len()
        || row_link.expected_cells_logical_digest() != expected.logical_digest()
        || row_link
            .entries()
            .iter()
            .zip(expected.cells())
            .any(|(entry, cell)| entry.cell_id() != cell)
    {
        return Err(ColumnarError::ArtifactBindingMismatch);
    }
    enforce_decoded_budget(estimate_decoded_bytes(row_link)?, budgets)?;
    let expected_groups = row_link.entries().len().div_ceil(ROW_GROUP_ROWS);
    let RawFooter {
        raw,
        footer_start,
        raw_retained,
    } = read_footer(
        reader,
        encoded_byte_len,
        || footer_compact_limits_with_metadata(expected_groups, ROW_LINK_METADATA_KEYS.len()),
        budgets,
    )?;
    let mut retained = raw_retained;
    let expected_rows = row_link.entries().len();
    validate_row_counts(&raw, expected_rows)?;
    validate_schema::<CellEmbeddingRowLinkEntry>(&raw.schema, ROOT_NAME)?;
    validate_application_metadata(
        &raw,
        &row_link_metadata(row_link, SpatialPhysicalEncoding::Parquet),
    )?;
    validate_cell_row_groups(
        &raw,
        footer_start,
        expected_rows,
        budgets,
        |column_index, rows, column| {
            let (expected_type, expected_path) =
                column_profile::<CellEmbeddingRowLinkEntry>(column_index)?;
            Ok(column.type_ == expected_type
                && column.path_in_schema == [expected_path]
                && usize::try_from(column.num_values).ok() == Some(rows))
        },
        |start, end, column_index, group_start_row, rows| {
            let chunk =
                read_column_chunk(reader, start, end, raw_retained, &mut retained, budgets)?;
            validate_pages_profile(
                &chunk,
                column_index,
                group_start_row,
                rows,
                Some(row_link),
                None,
            )
        },
    )?;
    let row_group_count = raw.row_groups.len();
    let metadata = decode_metadata(raw)?;
    Ok(PreparedCellEmbeddingRowLinkParquet {
        summary: CellEmbeddingRowLinkParquetPreflight {
            row_count: row_link.row_count(),
            row_group_count: u32::try_from(row_group_count)
                .map_err(|_| ColumnarError::SizeOverflow)?,
            encoded_byte_len,
            content_digest,
            retained_preflight_bytes: retained,
        },
        metadata,
    })
}

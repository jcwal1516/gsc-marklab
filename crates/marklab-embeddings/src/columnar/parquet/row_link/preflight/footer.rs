use super::{file_metadata::validate_metadata_tree, pages::validate_pages, *};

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
        footer,
        raw,
        footer_start,
        raw_retained,
        stock_retained,
    } = read_footer(
        reader,
        encoded_byte_len,
        || footer_compact_limits_with_metadata(expected_groups, ROW_LINK_METADATA_KEYS.len()),
        budgets,
    )?;
    let mut retained_preflight_bytes = raw_retained.max(stock_retained);
    validate_metadata_tree(
        footer_start,
        &raw,
        expected,
        row_link,
        budgets,
        |start, end, column_index, group_start_row, rows, row_link| {
            let chunk = read_column_chunk(
                reader,
                start,
                end,
                raw_retained,
                &mut retained_preflight_bytes,
                budgets,
            )?;
            validate_pages(
                &chunk,
                start,
                start,
                end,
                column_index,
                group_start_row,
                rows,
                row_link,
            )
        },
    )?;
    let row_group_count = raw.row_groups.len();
    drop(raw);
    let stock = decode_stock_metadata(&footer, row_link.entries().len(), stock_retained)?;
    Ok(PreparedCellEmbeddingRowLinkParquet {
        summary: CellEmbeddingRowLinkParquetPreflight {
            row_count: row_link.row_count(),
            row_group_count: u32::try_from(row_group_count)
                .map_err(|_| ColumnarError::SizeOverflow)?,
            encoded_byte_len,
            content_digest,
            retained_preflight_bytes,
        },
        metadata: stock,
    })
}

//! Upper bounds on the memory that reading and writing need, for comparison with the caller's
//! budgets.

use std::mem::size_of;

use arrow::datatypes::{DataType, Field, Schema};
use marklab_parquet::{ParquetMetaData, RowGroupMetaData};

use super::{
    format::{ColumnChunk, ColumnMetaData, Encoding, FileMetaData, PageEncodingStats, RowGroup},
    physical::{parquet_failure, validated_group_range},
    profile::{
        MAXIMUM_APPLICATION_METADATA_BYTES, MAXIMUM_DIMENSION, MAXIMUM_FOOTER_BYTES, MAXIMUM_ROWS,
        PAGE_BYTES, PAGE_ROWS, ROW_GROUP_ROWS,
    },
};
use crate::columnar::{
    enforce_decoded_budget, enforce_retained_budget, enforce_row_group_budget, ColumnarError,
    EmbeddingColumnarBudgets, ParquetFailure,
};

/// Encoded footer without its row groups.
const MAXIMUM_FOOTER_BASE_BYTES: usize = 64 * 1024;
/// Allowance for one row group's encoded footer entry and its small allocations.
const FOOTER_BYTES_PER_ROW_GROUP: usize = 2 * 1024;
/// Level buffers, page headers and other small allocations.
const WORKSPACE_BYTES: usize = 64 * 1024;
/// A page ends with the step that reaches `PAGE_BYTES`. A step is one vector, or as many as hold
/// `PAGE_ROWS` numbers.
const MAXIMUM_VECTOR_PAGE_BYTES: usize =
    PAGE_BYTES + (MAXIMUM_DIMENSION as usize + PAGE_ROWS) * size_of::<f32>();

/// Encoded bytes of a row group next to the Arrow arrays decoded from them.
///
/// Numbers are decoded into exact space. A nullable column is copied once more to make room for
/// its nulls, which are tracked in one bit per row. Text and those bits grow by doubling, which
/// briefly takes three times their size.
pub(super) fn group_peak(
    group: &RowGroupMetaData,
    schema: &Schema,
) -> Result<usize, ColumnarError> {
    let (_, encoded) = validated_group_range(group, schema.fields().len())?;
    let rows = usize::try_from(group.num_rows())
        .map_err(|_| parquet_failure(ParquetFailure::StockDecode))?;
    group
        .columns()
        .iter()
        .zip(schema.fields())
        .try_fold(encoded, |total, (column, field)| {
            let bytes = usize::try_from(column.compressed_size()).ok()?;
            total.checked_add(match field.data_type() {
                DataType::Utf8 => bytes.checked_mul(3)?,
                _ if field.is_nullable() => bytes.checked_add(rows.checked_mul(9)?)?,
                _ => bytes,
            })
        })
        .ok_or(ColumnarError::SizeOverflow)
}

/// Peak while row groups are decoded one at a time and the caller holds `held` bytes.
pub(super) fn decode_peak(
    metadata: &ParquetMetaData,
    schema: &Schema,
    held: usize,
) -> Result<usize, ColumnarError> {
    let group = metadata.row_groups().iter().try_fold(0, |maximum, group| {
        Ok(group_peak(group, schema)?.max(maximum))
    })?;
    metadata
        .memory_size()
        .checked_add(group)
        .and_then(|value| value.checked_add(held))
        .and_then(|value| value.checked_add(WORKSPACE_BYTES))
        .ok_or(ColumnarError::SizeOverflow)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct WriterEstimates {
    pub(super) decoded_bytes: u64,
    pub(super) row_group_bytes: usize,
    pub(super) retained_bytes: usize,
}

impl WriterEstimates {
    pub(super) fn enforce(self, budgets: EmbeddingColumnarBudgets) -> Result<(), ColumnarError> {
        enforce_decoded_budget(self.decoded_bytes, budgets)?;
        self.enforce_working_memory(budgets)
    }

    pub(super) fn enforce_working_memory(
        self,
        budgets: EmbeddingColumnarBudgets,
    ) -> Result<(), ColumnarError> {
        enforce_row_group_budget(self.row_group_bytes, budgets)?;
        enforce_retained_budget(self.retained_bytes, budgets)
    }
}

/// Arrow arrays that are written as one row group.
#[derive(Clone, Copy)]
pub(super) struct GroupInput {
    pub(super) bytes: usize,
    /// Part of `bytes` that belongs to embedding vectors.
    pub(super) vector_bytes: usize,
}

impl GroupInput {
    /// The input, the space that `ArrowWriter` reserves for the finished pages, and the open page
    /// of every column. An open page grows by doubling, which briefly takes three times its size,
    /// and holds at most the whole column.
    fn peak(self, columns: usize) -> Option<usize> {
        let finished = self
            .bytes
            .checked_add(self.bytes / 8)?
            .checked_add(columns.checked_mul(1024)?)?;
        let open = self
            .bytes
            .checked_sub(self.vector_bytes)?
            .checked_add(self.vector_bytes.min(MAXIMUM_VECTOR_PAGE_BYTES))?;
        self.bytes
            .checked_add(finished)?
            .checked_add(open.checked_mul(3)?)?
            .checked_add(WORKSPACE_BYTES)
    }
}

/// One row group is in memory at a time, next to the footer of all of them.
pub(super) fn estimate_writer(
    schema: &Schema,
    row_count: usize,
    groups: impl Iterator<Item = Result<GroupInput, ColumnarError>>,
) -> Result<WriterEstimates, ColumnarError> {
    let maximum = maximum_rows(schema);
    if row_count > maximum {
        return Err(ColumnarError::RowLimitExceeded {
            rows: row_count,
            maximum,
        });
    }
    let columns = schema.fields().len();
    let mut decoded_bytes = 0_u64;
    let mut row_group_bytes = WORKSPACE_BYTES;
    for group in groups {
        let group = group?;
        decoded_bytes = u64::try_from(group.bytes)
            .ok()
            .and_then(|bytes| decoded_bytes.checked_add(bytes))
            .ok_or(ColumnarError::SizeOverflow)?;
        row_group_bytes =
            row_group_bytes.max(group.peak(columns).ok_or(ColumnarError::SizeOverflow)?);
    }
    let retained_bytes = estimate_footer_bytes(row_count.div_ceil(ROW_GROUP_ROWS), columns)
        .and_then(|footer| footer.checked_add(row_group_bytes))
        .ok_or(ColumnarError::SizeOverflow)?;
    Ok(WriterEstimates {
        decoded_bytes,
        row_group_bytes,
        retained_bytes,
    })
}

/// The footer's structures and their encoded form, each with room to grow by doubling.
fn estimate_footer_bytes(row_groups: usize, columns: usize) -> Option<usize> {
    let column = size_of::<ColumnChunk>()
        + size_of::<ColumnMetaData>()
        + 2 * size_of::<Encoding>()
        + size_of::<String>()
        + size_of::<PageEncodingStats>();
    let group = columns
        .checked_mul(column)?
        .checked_add(size_of::<RowGroup>() + 2 * size_of::<String>() + 128)?
        .checked_add(FOOTER_BYTES_PER_ROW_GROUP)?
        .checked_mul(2)?;
    row_groups.checked_mul(group)?.checked_add(
        MAXIMUM_APPLICATION_METADATA_BYTES + MAXIMUM_FOOTER_BASE_BYTES + size_of::<FileMetaData>(),
    )
}

/// Every row group adds an entry to the footer, whose size readers limit.
fn maximum_rows(schema: &Schema) -> usize {
    let row_groups =
        (MAXIMUM_FOOTER_BYTES - MAXIMUM_FOOTER_BASE_BYTES) / maximum_group_entry_bytes(schema);
    (row_groups * ROW_GROUP_ROWS).min(MAXIMUM_ROWS)
}

/// Compact Thrift stores numbers in seven bits per byte. In a group of at most `ROW_GROUP_ROWS`
/// rows, sizes and value counts take at most five bytes, and offsets seven in files below 2^48
/// bytes. The rest of an entry are the column names and bytes that do not vary.
fn maximum_group_entry_bytes(schema: &Schema) -> usize {
    let names = |field: &Field| match field.data_type() {
        DataType::FixedSizeList(item, _) => {
            [field.name().as_str(), "list", item.name()].map(|name| name.len() + 1)
        }
        _ => [field.name().len() + 1, 0, 0],
    };
    let names = schema.fields().iter().flat_map(|field| names(field));
    31 + 52 * schema.fields().len() + names.sum::<usize>()
}

#[cfg(test)]
mod tests {
    use marklab_parquet::format::{CompressionCodec, PageType, TSerializable, Type};
    use thrift::protocol::TCompactOutputProtocol;

    use super::*;
    use crate::columnar::parquet::profile::embedding_schema;

    #[test]
    fn row_limit_follows_from_the_largest_footer_entry() {
        const SIZE: i64 = (1 << 34) - 1;
        const OFFSET: i64 = (1 << 48) - 1;
        let paths: [&[&str]; 3] = [
            &["cell_id"],
            &["embedding", "list", "element"],
            &["embedding_status"],
        ];
        let columns = paths.map(|path| ColumnChunk {
            file_path: None,
            file_offset: 0,
            meta_data: Some(ColumnMetaData {
                type_: Type::BYTE_ARRAY,
                encodings: vec![Encoding::PLAIN, Encoding::RLE],
                path_in_schema: path.iter().map(|name| (*name).to_owned()).collect(),
                codec: CompressionCodec::UNCOMPRESSED,
                num_values: SIZE,
                total_uncompressed_size: SIZE,
                total_compressed_size: SIZE,
                key_value_metadata: None,
                data_page_offset: OFFSET,
                index_page_offset: None,
                dictionary_page_offset: None,
                statistics: None,
                encoding_stats: Some(vec![PageEncodingStats {
                    page_type: PageType::DATA_PAGE_V2,
                    encoding: Encoding::PLAIN,
                    count: ROW_GROUP_ROWS as i32,
                }]),
                bloom_filter_offset: None,
                bloom_filter_length: None,
                size_statistics: None,
                geospatial_statistics: None,
            }),
            offset_index_offset: None,
            offset_index_length: None,
            column_index_offset: None,
            column_index_length: None,
            crypto_metadata: None,
            encrypted_column_metadata: None,
        });
        let group = RowGroup {
            columns: columns.to_vec(),
            total_byte_size: SIZE,
            num_rows: ROW_GROUP_ROWS as i64,
            sorting_columns: None,
            file_offset: Some(OFFSET),
            total_compressed_size: Some(SIZE),
            ordinal: Some(i16::MAX),
        };
        let mut encoded = Vec::new();
        group
            .write_to_out_protocol(&mut TCompactOutputProtocol::new(&mut encoded))
            .expect("encode");
        let schema = embedding_schema(65_536).expect("schema");
        assert_eq!(encoded.len(), maximum_group_entry_bytes(&schema));

        let maximum = 4_183 * 8_192;
        let estimate = |rows| estimate_writer(&schema, rows, std::iter::empty());
        assert!(estimate(maximum).is_ok());
        assert_eq!(
            estimate(maximum + 1),
            Err(ColumnarError::RowLimitExceeded {
                rows: maximum + 1,
                maximum,
            })
        );
    }

    #[test]
    fn writer_estimate_counts_input_finished_pages_and_open_pages() {
        let small = GroupInput {
            bytes: 1_000,
            vector_bytes: 400,
        };
        // Input, reserved pages with an eighth and 1 KiB per column to spare, three open copies.
        let expected = 1_000 + (1_000 + 125 + 3 * 1_024) + 3 * 1_000 + 65_536;
        assert_eq!(small.peak(3), Some(expected));

        // The open page of a long vector column ends after one MiB and one more vector.
        let large = GroupInput {
            bytes: 40_000_000,
            vector_bytes: 39_000_000,
        };
        let open = 1_000_000 + 1_048_576 + (65_536 + 1_024) * 4;
        assert_eq!(
            large.peak(3),
            Some(40_000_000 + (45_000_000 + 3 * 1_024) + 3 * open + 65_536)
        );

        let schema = embedding_schema(1).expect("schema");
        let estimates = estimate_writer(&schema, 8_193, [Ok(large), Ok(small)].into_iter())
            .expect("writer estimates");
        assert_eq!(estimates.decoded_bytes, 40_001_000);
        assert_eq!(Some(estimates.row_group_bytes), large.peak(3));
        assert_eq!(
            Some(estimates.retained_bytes - estimates.row_group_bytes),
            estimate_footer_bytes(2, 3)
        );
    }

    #[test]
    fn writer_budgets_have_exact_edges() {
        let estimates = WriterEstimates {
            decoded_bytes: 10,
            row_group_bytes: 20,
            retained_bytes: 30,
        };
        let enforce = |decoded, group, retained| {
            estimates.enforce(EmbeddingColumnarBudgets::new(
                u64::MAX,
                retained,
                group,
                decoded,
            ))
        };
        assert_eq!(enforce(10, 20, 30), Ok(()));
        assert!(matches!(
            enforce(9, 20, 30),
            Err(ColumnarError::DecodedByteBudgetExceeded { .. })
        ));
        assert!(matches!(
            enforce(10, 19, 30),
            Err(ColumnarError::RowGroupByteBudgetExceeded { .. })
        ));
        assert!(matches!(
            enforce(10, 20, 29),
            Err(ColumnarError::RetainedByteBudgetExceeded { .. })
        ));
    }
}

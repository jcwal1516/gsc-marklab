//! Computed here instead of read back from production, so that a changed charge fails the tests.
#![allow(dead_code, reason = "each test binary uses a different part")]

use arrow::datatypes::DataType;
use marklab::embeddings::{ColumnarError, EmbeddingColumnarBudgets};
use marklab_parquet::format::{
    ColumnChunk, ColumnMetaData, ColumnOrder, Encoding, FileMetaData, KeyValue, PageEncodingStats,
    RowGroup, SchemaElement,
};

use super::{
    arrow_ipc::{footer_bounds, record_batch, record_block},
    parquet_file::{parquet_footer_start, trusted_parquet_file},
};

pub(crate) const BATCH_ROWS: usize = 8_192;
const WORKSPACE: usize = 64 * 1024;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Requirements {
    pub(crate) decoded: u64,
    pub(crate) group: usize,
    pub(crate) retained: usize,
}

fn total(decoded_groups: impl IntoIterator<Item = usize>) -> u64 {
    decoded_groups
        .into_iter()
        .map(|bytes| u64::try_from(bytes).expect("decoded bytes"))
        .sum()
}

pub(crate) fn arrow_writer_requirements(
    decoded_groups: &[usize],
    buffer_count: usize,
) -> Requirements {
    const ALIGNMENT: usize = 64;
    let maximum_batch = decoded_groups
        .iter()
        .map(|decoded| decoded + buffer_count * (ALIGNMENT - 1) + WORKSPACE)
        .max()
        .unwrap_or(0);
    let record_blocks = decoded_groups.len() * size_of::<arrow::ipc::Block>();
    let block_capacity = record_blocks * 2 + size_of::<Vec<arrow::ipc::Block>>();
    let batch_peak = maximum_batch * 2 + block_capacity;
    let footer_peak = (record_blocks + WORKSPACE) * 2 + block_capacity + WORKSPACE;
    Requirements {
        decoded: total(decoded_groups.iter().copied()),
        group: maximum_batch,
        retained: batch_peak.max(footer_peak),
    }
}

pub(crate) struct WrittenGroup {
    pub(crate) decoded: usize,
    /// Part of `decoded` that belongs to embedding vectors.
    pub(crate) vectors: usize,
}

pub(crate) fn parquet_writer_requirements(columns: usize, groups: &[WrittenGroup]) -> Requirements {
    /// One MiB, then one more of the longest vectors.
    const VECTOR_PAGE: usize = 1024 * 1024 + (65_536 + 1024) * 4;
    let group = groups
        .iter()
        .map(|group| {
            let finished_pages = group.decoded + group.decoded / 8 + columns * 1024;
            let open_pages = group.decoded - group.vectors + group.vectors.min(VECTOR_PAGE);
            group.decoded + finished_pages + 3 * open_pages + WORKSPACE
        })
        .max()
        .unwrap_or(WORKSPACE);
    Requirements {
        decoded: total(groups.iter().map(|group| group.decoded)),
        group,
        retained: group + parquet_footer_writer_bytes(groups.len(), columns),
    }
}

fn parquet_footer_writer_bytes(row_groups: usize, columns: usize) -> usize {
    const APPLICATION_METADATA: usize = 64 * 1024;
    const FOOTER_BASE: usize = 64 * 1024;
    const FOOTER_PER_GROUP: usize = 2 * 1024;
    let group = size_of::<RowGroup>()
        + columns * size_of::<ColumnChunk>()
        + columns * size_of::<ColumnMetaData>()
        + columns * 2 * size_of::<Encoding>()
        + (columns + 2) * size_of::<String>()
        + columns * size_of::<PageEncodingStats>()
        + 128;
    APPLICATION_METADATA
        + FOOTER_BASE
        + size_of::<FileMetaData>()
        + row_groups * (group + FOOTER_PER_GROUP) * 2
}

pub(crate) fn arrow_reader_requirements(bytes: &[u8]) -> Requirements {
    let (footer_start, footer_length) = footer_bounds(bytes);
    let footer = arrow::ipc::root_as_footer(&bytes[footer_start..footer_start + footer_length])
        .expect("trusted Arrow footer");
    let batch_count = footer.recordBatches().expect("record batches").len();
    let mut maximum_group = 0_usize;
    let mut maximum_decoded = 0_usize;
    let mut aggregate_decoded = 0_u64;
    for index in 0..batch_count {
        let (_, metadata, body) = record_block(bytes, index);
        maximum_group = maximum_group.max(metadata + body);
        let batch = record_batch(bytes, index);
        let decoded = batch
            .buffers()
            .expect("buffers")
            .iter()
            .map(|buffer| usize::try_from(buffer.length()).expect("buffer length"))
            .sum::<usize>()
            // Decoded budgets include the all-valid bitmap Arrow 60 omits.
            + batch
                .nodes()
                .expect("nodes")
                .iter()
                .filter(|node| node.null_count() == 0)
                .map(|node| usize::try_from(node.length()).expect("node length").div_ceil(8))
                .sum::<usize>();
        maximum_decoded = maximum_decoded.max(decoded);
        aggregate_decoded += u64::try_from(decoded).expect("decoded length");
    }
    let retained_preflight = footer_length * 2 + maximum_group + WORKSPACE;
    Requirements {
        decoded: aggregate_decoded,
        group: maximum_group,
        retained: retained_preflight + maximum_decoded + WORKSPACE,
    }
}

#[derive(Clone, Copy)]
pub(crate) struct ParquetFooterShape {
    pub(crate) elements_per_group: usize,
    pub(crate) elements_per_file: usize,
}

pub(crate) fn parquet_reader_requirements(
    bytes: &[u8],
    shape: ParquetFooterShape,
    decoded: u64,
) -> Requirements {
    const MAXIMUM_PAGE_HEADER_BYTES: usize = 64 * 1024;

    let file = trusted_parquet_file(bytes);
    let (schema, metadata) = (file.schema(), file.metadata());
    let footer_length = bytes.len() - 8 - parquet_footer_start(bytes);
    let maximum_inline_element = [
        size_of::<SchemaElement>(),
        size_of::<RowGroup>(),
        size_of::<ColumnChunk>(),
        size_of::<ColumnMetaData>(),
        size_of::<KeyValue>(),
        size_of::<PageEncodingStats>(),
        size_of::<ColumnOrder>(),
        size_of::<Encoding>(),
        size_of::<String>(),
    ]
    .into_iter()
    .max()
    .expect("nonempty size list");
    let total_elements =
        metadata.row_groups().len() * shape.elements_per_group + shape.elements_per_file;
    let estimate_raw = |footer: usize| {
        let protocol_state = 16 * 64;
        let metadata_tree =
            total_elements * maximum_inline_element * 2 + footer + size_of::<FileMetaData>();
        let page_workspace =
            MAXIMUM_PAGE_HEADER_BYTES * 2 + 64 * maximum_inline_element + protocol_state;
        metadata_tree + protocol_state + footer + page_workspace
    };
    let raw_retained = estimate_raw(footer_length);
    let maximum_chunk = metadata
        .row_groups()
        .iter()
        .flat_map(|group| group.columns())
        .map(|column| usize::try_from(column.compressed_size()).expect("chunk bytes"))
        .max()
        .unwrap_or(0);
    // The footer is encoded again before the first chunk is read.
    let retained_preflight = raw_retained + maximum_chunk.max(2 * footer_length);
    let group = metadata
        .row_groups()
        .iter()
        .map(|group| {
            let rows = usize::try_from(group.num_rows()).expect("group rows");
            group
                .columns()
                .iter()
                .zip(schema.fields())
                .map(|(column, field)| {
                    let encoded = usize::try_from(column.compressed_size()).expect("chunk bytes");
                    encoded
                        + match field.data_type() {
                            DataType::Utf8 => 3 * encoded,
                            DataType::UInt64 if field.is_nullable() => encoded + 9 * rows,
                            _ => encoded,
                        }
                })
                .sum::<usize>()
        })
        .max()
        .unwrap_or(0);
    Requirements {
        decoded,
        group,
        retained: retained_preflight.max(metadata.memory_size() + group + WORKSPACE),
    }
}

pub(crate) const ALL_BUDGETS: [&str; 4] = ["file", "decoded", "group", "retained"];

#[track_caller]
pub(crate) fn assert_budget_edges<T>(
    encoded_len: usize,
    requirements: Requirements,
    kinds: &[&str],
    mut run: impl FnMut(EmbeddingColumnarBudgets) -> Result<T, ColumnarError>,
) {
    let mut run_with_short = |kind: &str| {
        let short = |name: &str| usize::from(name == kind);
        run(EmbeddingColumnarBudgets::new(
            (encoded_len - short("file")) as u64,
            requirements.retained - short("retained"),
            requirements.group - short("group"),
            requirements.decoded - short("decoded") as u64,
        ))
    };
    if let Err(error) = run_with_short("none") {
        panic!("exact budgets failed: {error:?}");
    }
    let file = encoded_len as u64;
    let Requirements {
        decoded,
        group,
        retained,
    } = requirements;
    for &kind in kinds {
        let expected = match kind {
            "file" => ColumnarError::FileByteBudgetExceeded {
                observed: file,
                maximum: file - 1,
            },
            "decoded" => ColumnarError::DecodedByteBudgetExceeded {
                required: decoded,
                maximum: decoded - 1,
            },
            "group" => ColumnarError::RowGroupByteBudgetExceeded {
                required: group,
                maximum: group - 1,
            },
            "retained" => ColumnarError::RetainedByteBudgetExceeded {
                required: retained,
                maximum: retained - 1,
            },
            _ => unreachable!("unknown budget {kind}"),
        };
        assert_eq!(
            run_with_short(kind).err(),
            Some(expected),
            "one-short {kind}"
        );
    }
}

/// What `run` asks for when it has no decoded, group or retained budget and gets them one by one
/// in that order.
#[track_caller]
pub(crate) fn discovered_requirements<T: std::fmt::Debug>(
    file_bytes: usize,
    mut run: impl FnMut(EmbeddingColumnarBudgets) -> Result<T, ColumnarError>,
) -> Requirements {
    let mut run = |retained, group, decoded| {
        run(EmbeddingColumnarBudgets::new(
            file_bytes as u64,
            retained,
            group,
            decoded,
        ))
    };
    let decoded = match run(0, 0, 0) {
        Err(ColumnarError::DecodedByteBudgetExceeded {
            required,
            maximum: 0,
        }) => required,
        observed => panic!("expected decoded budget failure, got {observed:?}"),
    };
    let group = match run(0, 0, decoded) {
        Err(ColumnarError::RowGroupByteBudgetExceeded {
            required,
            maximum: 0,
        }) => required,
        observed => panic!("expected row-group budget failure, got {observed:?}"),
    };
    let retained = match run(0, group, decoded) {
        Err(ColumnarError::RetainedByteBudgetExceeded {
            required,
            maximum: 0,
        }) => required,
        observed => panic!("expected retained budget failure, got {observed:?}"),
    };
    Requirements {
        decoded,
        group,
        retained,
    }
}

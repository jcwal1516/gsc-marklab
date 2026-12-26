#![cfg(feature = "parquet")]

use crate::support::{
    columnar_budgets::{
        arrow_reader_requirements, arrow_writer_requirements, assert_budget_edges,
        parquet_reader_requirements, parquet_writer_requirements, ParquetFooterShape, Requirements,
        WrittenGroup, ALL_BUDGETS, BATCH_ROWS,
    },
    multiscale_matrix_columnar as support,
};

use marklab::{
    embeddings::{
        preflight_patch_embedding_table_arrow_bytes, preflight_patch_embedding_table_parquet_bytes,
        publish_patch_embedding_table_arrow, publish_patch_embedding_table_parquet,
        validate_patch_embedding_table_arrow_bytes,
        validate_patch_embedding_table_arrow_from_store,
        validate_patch_embedding_table_parquet_bytes,
        validate_patch_embedding_table_parquet_from_store, write_patch_embedding_table_arrow,
        write_patch_embedding_table_parquet, EmbeddingColumnarBudgets, EmbeddingStatus,
        PatchEmbeddingTable,
    },
    workflow::{LocalArtifactStore, StoreId},
};
use tempfile::TempDir;

use support::{patch_table_with_rows, LARGE};

const COLUMN_COUNT: usize = 3;

fn generous() -> EmbeddingColumnarBudgets {
    EmbeddingColumnarBudgets::new(LARGE as u64, LARGE, LARGE, LARGE as u64)
}

fn status_len(status: EmbeddingStatus) -> usize {
    match status {
        EmbeddingStatus::Present => "present".len(),
        EmbeddingStatus::MissingVector => "missing_vector".len(),
        EmbeddingStatus::ExtractionFailed => "extraction_failed".len(),
        EmbeddingStatus::QcRejected => "qc_rejected".len(),
    }
}

fn text_bytes(table: &PatchEmbeddingTable, start: usize, end: usize) -> (usize, usize) {
    (start..end).fold((0, 0), |(ids, statuses), index| {
        let row = table.row(index).expect("resource row");
        (
            ids + row.patch_id().as_str().len(),
            statuses + status_len(row.status()),
        )
    })
}

fn decoded(table: &PatchEmbeddingTable, start: usize, end: usize) -> usize {
    let rows = end - start;
    if rows == 0 {
        return 0;
    }
    let components = rows * table.dimension() as usize;
    let (ids, statuses) = text_bytes(table, start, end);
    3 * rows.div_ceil(8)
        + components.div_ceil(8)
        + 2 * (rows + 1) * size_of::<i32>()
        + ids
        + statuses
        + components * size_of::<f32>()
}

fn decoded_groups(table: &PatchEmbeddingTable) -> Vec<usize> {
    (0..table.row_count())
        .step_by(BATCH_ROWS)
        .map(|start| decoded(table, start, (start + BATCH_ROWS).min(table.row_count())))
        .collect()
}

fn parquet_table_writer_requirements(table: &PatchEmbeddingTable) -> Requirements {
    let groups = (0..table.row_count())
        .step_by(BATCH_ROWS)
        .map(|start| {
            let end = (start + BATCH_ROWS).min(table.row_count());
            WrittenGroup {
                decoded: decoded(table, start, end),
                vectors: (end - start) * table.dimension() as usize * size_of::<f32>(),
            }
        })
        .collect::<Vec<_>>();
    parquet_writer_requirements(COLUMN_COUNT, &groups)
}

fn footer_shape() -> ParquetFooterShape {
    const METADATA_ENTRIES: usize = 9;
    ParquetFooterShape {
        elements_per_group: COLUMN_COUNT * 5 + 3,
        elements_per_file: (COLUMN_COUNT + 3) + COLUMN_COUNT + METADATA_ENTRIES,
    }
}

#[test]
fn matrix_writers_enforce_independent_exact_and_one_short_budgets() {
    let table = patch_table_with_rows(BATCH_ROWS + 1, 3);
    let mut arrow = Vec::new();
    write_patch_embedding_table_arrow(&mut arrow, &table, generous())
        .expect("generous Arrow writer");
    assert_budget_edges(
        arrow.len(),
        arrow_writer_requirements(&decoded_groups(&table), 9),
        &ALL_BUDGETS,
        |limits| write_patch_embedding_table_arrow(&mut Vec::new(), &table, limits),
    );

    let mut parquet = Vec::new();
    write_patch_embedding_table_parquet(&mut parquet, &table, generous())
        .expect("generous Parquet writer");
    assert_budget_edges(
        parquet.len(),
        parquet_table_writer_requirements(&table),
        &ALL_BUDGETS,
        |limits| write_patch_embedding_table_parquet(&mut Vec::new(), &table, limits),
    );
}

#[test]
fn matrix_full_readers_enforce_independent_exact_and_one_short_budgets() {
    let table = patch_table_with_rows(3, 3);
    let root = TempDir::new().expect("store root");
    let store = LocalArtifactStore::open(
        root.path(),
        StoreId::new("matrix-budget").expect("store ID"),
    )
    .expect("store");
    let arrow_record = publish_patch_embedding_table_arrow(&store, &table, generous())
        .expect("publish Arrow")
        .into_record();
    let parquet_record = publish_patch_embedding_table_parquet(&store, &table, generous())
        .expect("publish Parquet")
        .into_record();
    let mut arrow = Vec::new();
    write_patch_embedding_table_arrow(&mut arrow, &table, generous()).expect("Arrow bytes");
    let mut parquet = Vec::new();
    write_patch_embedding_table_parquet(&mut parquet, &table, generous()).expect("Parquet bytes");

    let expected_groups = decoded_groups(&table);
    let requirements = arrow_reader_requirements(&arrow);
    let decoded = expected_groups.iter().map(|v| *v as u64).sum::<u64>();
    assert_eq!(requirements.decoded, decoded);
    assert_budget_edges(arrow.len(), requirements, &ALL_BUDGETS, |limits| {
        validate_patch_embedding_table_arrow_bytes(&arrow, &arrow_record, &table, limits)
    });

    assert_budget_edges(
        parquet.len(),
        parquet_reader_requirements(&parquet, footer_shape(), decoded),
        &ALL_BUDGETS,
        |limits| {
            validate_patch_embedding_table_parquet_bytes(&parquet, &parquet_record, &table, limits)
        },
    );
}

#[test]
fn matrix_profiles_full_decode_batch_boundaries_and_three_groups() {
    for (rows, expected_groups) in [
        (BATCH_ROWS, 1),
        (BATCH_ROWS + 1, 2),
        (BATCH_ROWS * 2 + 2, 3),
    ] {
        let table = patch_table_with_rows(rows, 3);
        let root = TempDir::new().expect("store root");
        let store = LocalArtifactStore::open(
            root.path(),
            StoreId::new(format!("matrix-groups-{expected_groups}")).expect("store ID"),
        )
        .expect("store");
        let arrow = publish_patch_embedding_table_arrow(&store, &table, generous())
            .expect("publish Arrow")
            .into_record();
        let parquet = publish_patch_embedding_table_parquet(&store, &table, generous())
            .expect("publish Parquet")
            .into_record();
        assert_eq!(
            validate_patch_embedding_table_arrow_from_store(&store, &arrow, &table, generous())
                .expect("full Arrow decode")
                .record_batch_count(),
            expected_groups
        );
        assert_eq!(
            validate_patch_embedding_table_parquet_from_store(
                &store,
                &parquet,
                &table,
                generous(),
            )
            .expect("full Parquet decode")
            .row_group_count(),
            expected_groups
        );

        let mut arrow_bytes = Vec::new();
        write_patch_embedding_table_arrow(&mut arrow_bytes, &table, generous())
            .expect("boundary Arrow");
        let mut parquet_bytes = Vec::new();
        write_patch_embedding_table_parquet(&mut parquet_bytes, &table, generous())
            .expect("boundary Parquet");
        assert_eq!(
            preflight_patch_embedding_table_arrow_bytes(&arrow_bytes, &table, generous())
                .expect("Arrow preflight")
                .record_batch_count(),
            expected_groups
        );
        assert_eq!(
            preflight_patch_embedding_table_parquet_bytes(&parquet_bytes, &table, generous())
                .expect("Parquet preflight")
                .row_group_count(),
            expected_groups
        );
    }
}

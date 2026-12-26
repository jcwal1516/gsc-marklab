#![cfg(feature = "parquet")]

use crate::support::{
    columnar_budgets::{
        arrow_reader_requirements, arrow_writer_requirements, assert_budget_edges,
        parquet_reader_requirements, parquet_writer_requirements, ParquetFooterShape, Requirements,
        WrittenGroup, ALL_BUDGETS, BATCH_ROWS,
    },
    patch_region_columnar as support,
};

use marklab::{
    embeddings::{
        preflight_patch_region_link_arrow_bytes, preflight_patch_region_link_parquet_bytes,
        publish_patch_region_link_arrow, publish_patch_region_link_parquet,
        validate_patch_region_link_arrow_bytes, validate_patch_region_link_arrow_from_store,
        validate_patch_region_link_parquet_bytes, validate_patch_region_link_parquet_from_store,
        write_patch_region_link_arrow, write_patch_region_link_parquet, EmbeddingColumnarBudgets,
        PatchRegionDeclaration, PatchRegionLink,
    },
    workflow::{LocalArtifactStore, StoreId},
};
use tempfile::TempDir;

const LARGE: usize = 512 * 1024 * 1024;

fn generous() -> EmbeddingColumnarBudgets {
    EmbeddingColumnarBudgets::new(LARGE as u64, LARGE, LARGE, LARGE as u64)
}

fn text_bytes(rows: &[PatchRegionDeclaration]) -> usize {
    rows.iter()
        .map(|row| {
            row.patch_id().as_str().len()
                + row.region_id().as_str().len()
                + match row.relation() {
                    marklab::embeddings::PatchRegionRelation::FullyContained => {
                        "fully_contained".len()
                    }
                    marklab::embeddings::PatchRegionRelation::PartialOverlap => {
                        "partial_overlap".len()
                    }
                }
        })
        .sum()
}

fn decoded(rows: &[PatchRegionDeclaration]) -> usize {
    5 * rows.len().div_ceil(8)
        + 3 * (rows.len() + 1) * size_of::<i32>()
        + text_bytes(rows)
        + 2 * rows.len() * size_of::<u64>()
}

const COLUMNS: usize = 5;

fn arrow_link_writer_requirements(link: &PatchRegionLink) -> Requirements {
    let groups = link
        .nonzero_relations()
        .chunks(BATCH_ROWS)
        .map(decoded)
        .collect::<Vec<_>>();
    arrow_writer_requirements(&groups, 13)
}

fn parquet_link_writer_requirements(link: &PatchRegionLink) -> Requirements {
    let groups = link
        .nonzero_relations()
        .chunks(BATCH_ROWS)
        .map(|rows| WrittenGroup {
            decoded: decoded(rows),
            vectors: 0,
        })
        .collect::<Vec<_>>();
    parquet_writer_requirements(COLUMNS, &groups)
}

fn footer_shape() -> ParquetFooterShape {
    const METADATA_ENTRIES: usize = 13;
    ParquetFooterShape {
        elements_per_group: 1 + 5 * COLUMNS,
        elements_per_file: 2 * COLUMNS + 1 + METADATA_ENTRIES,
    }
}

#[test]
fn patch_region_writers_enforce_independent_exact_and_one_short_budgets() {
    let link = support::patch_region_scale_link(BATCH_ROWS + 1);
    let mut arrow = Vec::new();
    write_patch_region_link_arrow(&mut arrow, &link, generous()).expect("generous Arrow writer");
    assert_budget_edges(
        arrow.len(),
        arrow_link_writer_requirements(&link),
        &ALL_BUDGETS,
        |limits| write_patch_region_link_arrow(&mut Vec::new(), &link, limits),
    );
    let mut parquet = Vec::new();
    write_patch_region_link_parquet(&mut parquet, &link, generous())
        .expect("generous Parquet writer");
    assert_budget_edges(
        parquet.len(),
        parquet_link_writer_requirements(&link),
        &ALL_BUDGETS,
        |limits| write_patch_region_link_parquet(&mut Vec::new(), &link, limits),
    );
}

#[test]
fn patch_region_full_readers_enforce_independent_exact_and_one_short_budgets() {
    let link = support::patch_region_scale_link(3);
    let root = TempDir::new().expect("store root");
    let store = LocalArtifactStore::open(
        root.path(),
        StoreId::new("patch-region-budget").expect("store ID"),
    )
    .expect("store");
    let arrow_record = publish_patch_region_link_arrow(&store, &link, generous())
        .expect("publish Arrow")
        .into_record();
    let parquet_record = publish_patch_region_link_parquet(&store, &link, generous())
        .expect("publish Parquet")
        .into_record();
    let mut arrow = Vec::new();
    write_patch_region_link_arrow(&mut arrow, &link, generous()).expect("Arrow bytes");
    let mut parquet = Vec::new();
    write_patch_region_link_parquet(&mut parquet, &link, generous()).expect("Parquet bytes");
    let decoded_group = decoded(link.nonzero_relations());
    let requirements = arrow_reader_requirements(&arrow);
    assert_eq!(requirements.decoded, decoded_group as u64);
    assert_budget_edges(arrow.len(), requirements, &ALL_BUDGETS, |limits| {
        validate_patch_region_link_arrow_bytes(&arrow, &arrow_record, &link, limits)
    });
    assert_budget_edges(
        parquet.len(),
        parquet_reader_requirements(&parquet, footer_shape(), decoded_group as u64),
        &ALL_BUDGETS,
        |limits| validate_patch_region_link_parquet_bytes(&parquet, &parquet_record, &link, limits),
    );
}

#[test]
fn patch_region_profiles_cover_batch_boundaries_and_three_group_full_decode() {
    for (rows, expected_groups) in [(BATCH_ROWS, 1), (BATCH_ROWS + 1, 2)] {
        let link = support::patch_region_scale_link(rows);
        let mut arrow = Vec::new();
        write_patch_region_link_arrow(&mut arrow, &link, generous()).expect("boundary Arrow");
        let mut parquet = Vec::new();
        write_patch_region_link_parquet(&mut parquet, &link, generous()).expect("boundary Parquet");
        assert_eq!(
            preflight_patch_region_link_arrow_bytes(&arrow, &link, generous())
                .expect("Arrow preflight")
                .record_batch_count(),
            expected_groups
        );
        assert_eq!(
            preflight_patch_region_link_parquet_bytes(&parquet, &link, generous())
                .expect("Parquet preflight")
                .row_group_count(),
            expected_groups
        );
    }

    let link = support::patch_region_scale_link(BATCH_ROWS * 2 + 2);
    let root = TempDir::new().expect("store root");
    let store = LocalArtifactStore::open(
        root.path(),
        StoreId::new("patch-region-three-groups").expect("store ID"),
    )
    .expect("store");
    let arrow = publish_patch_region_link_arrow(&store, &link, generous())
        .expect("publish Arrow")
        .into_record();
    let parquet = publish_patch_region_link_parquet(&store, &link, generous())
        .expect("publish Parquet")
        .into_record();
    assert_eq!(
        validate_patch_region_link_arrow_from_store(&store, &arrow, &link, generous())
            .expect("three-batch Arrow")
            .record_batch_count(),
        3
    );
    assert_eq!(
        validate_patch_region_link_parquet_from_store(&store, &parquet, &link, generous())
            .expect("three-group Parquet")
            .row_group_count(),
        3
    );
}

#![cfg(feature = "parquet")]

use crate::support::{
    cell_patch_columnar as support,
    columnar_budgets::{
        arrow_reader_requirements, arrow_writer_requirements, assert_budget_edges,
        parquet_reader_requirements, parquet_writer_requirements, ParquetFooterShape, Requirements,
        WrittenGroup, ALL_BUDGETS, BATCH_ROWS,
    },
};

use marklab::{
    embeddings::{
        preflight_cell_patch_assignment_table_arrow_bytes,
        preflight_cell_patch_assignment_table_parquet_bytes,
        preflight_cell_patch_edge_table_arrow_bytes, preflight_cell_patch_edge_table_parquet_bytes,
        publish_cell_patch_assignment_table_arrow, publish_cell_patch_assignment_table_parquet,
        publish_cell_patch_edge_table_arrow, publish_cell_patch_edge_table_parquet,
        validate_cell_patch_assignment_table_arrow_bytes,
        validate_cell_patch_assignment_table_arrow_from_store,
        validate_cell_patch_assignment_table_parquet_bytes,
        validate_cell_patch_assignment_table_parquet_from_store,
        validate_cell_patch_edge_table_arrow_bytes,
        validate_cell_patch_edge_table_arrow_from_store,
        validate_cell_patch_edge_table_parquet_bytes,
        validate_cell_patch_edge_table_parquet_from_store, write_cell_patch_assignment_table_arrow,
        write_cell_patch_assignment_table_parquet, write_cell_patch_edge_table_arrow,
        write_cell_patch_edge_table_parquet, CellPatchAssignment, CellPatchAssignmentStatus,
        CellPatchEdge, CellPatchLink, ColumnarError, EmbeddingColumnarBudgets,
        SpatialColumnarWriteSummary,
    },
    workflow::{LocalArtifactStore, StoreId},
};
use support::{cell_patch_fixture, interpolation_scale_fixture, CellPatchFixtureMode};
use tempfile::TempDir;

const LARGE: usize = 512 * 1024 * 1024;

fn generous() -> EmbeddingColumnarBudgets {
    EmbeddingColumnarBudgets::new(LARGE as u64, LARGE, LARGE, LARGE as u64)
}

fn assignment_decoded(rows: &[CellPatchAssignment]) -> usize {
    let validity = rows.len().div_ceil(8) * 6;
    let offsets = (rows.len() + 1) * size_of::<i32>() * 2;
    let text = assignment_text_bytes(rows);
    validity + offsets + text + rows.len() * size_of::<u64>() * 4
}

fn assignment_text_bytes(rows: &[CellPatchAssignment]) -> usize {
    rows.iter()
        .map(|row| {
            row.cell_id().as_str().len()
                + match row.status() {
                    CellPatchAssignmentStatus::Assigned => "assigned".len(),
                    CellPatchAssignmentStatus::OutsideSampledSupport => {
                        "outside_sampled_support".len()
                    }
                    CellPatchAssignmentStatus::InterpolationUnavailable => {
                        "interpolation_unavailable".len()
                    }
                }
        })
        .sum()
}

fn edge_decoded(rows: &[CellPatchEdge]) -> usize {
    let validity = rows.len().div_ceil(8) * 4;
    let offsets = (rows.len() + 1) * size_of::<i32>();
    let text = edge_text_bytes(rows);
    validity + offsets + text + rows.len() * size_of::<u64>() * 3
}

fn edge_text_bytes(rows: &[CellPatchEdge]) -> usize {
    rows.iter().map(|row| row.patch_id().as_str().len()).sum()
}

fn footer_shape(columns: usize) -> ParquetFooterShape {
    const METADATA_ENTRIES: usize = 11;
    ParquetFooterShape {
        elements_per_group: 1 + 5 * columns,
        elements_per_file: 2 * columns + 1 + METADATA_ENTRIES,
    }
}

fn assignment_arrow_writer_requirements(link: &CellPatchLink) -> Requirements {
    let chunks = link
        .assignments()
        .chunks(BATCH_ROWS)
        .map(assignment_decoded)
        .collect::<Vec<_>>();
    arrow_writer_requirements(&chunks, 14)
}

fn edge_arrow_writer_requirements(link: &CellPatchLink) -> Requirements {
    let chunks = link
        .edges()
        .chunks(BATCH_ROWS)
        .map(edge_decoded)
        .collect::<Vec<_>>();
    arrow_writer_requirements(&chunks, 9)
}

fn assignment_parquet_writer_requirements(link: &CellPatchLink) -> Requirements {
    let groups = link
        .assignments()
        .chunks(BATCH_ROWS)
        .map(|rows| WrittenGroup {
            decoded: assignment_decoded(rows),
            vectors: 0,
        })
        .collect::<Vec<_>>();
    parquet_writer_requirements(6, &groups)
}

fn edge_parquet_writer_requirements(link: &CellPatchLink) -> Requirements {
    let groups = link
        .edges()
        .chunks(BATCH_ROWS)
        .map(|rows| WrittenGroup {
            decoded: edge_decoded(rows),
            vectors: 0,
        })
        .collect::<Vec<_>>();
    parquet_writer_requirements(4, &groups)
}

fn assert_writer_budget_edges(
    encoded_len: usize,
    requirements: Requirements,
    mut write: impl FnMut(
        EmbeddingColumnarBudgets,
    ) -> Result<SpatialColumnarWriteSummary, ColumnarError>,
) {
    let decoded_error = write(EmbeddingColumnarBudgets::new(LARGE as u64, LARGE, LARGE, 0))
        .expect_err("zero decoded budget");
    assert_eq!(
        decoded_error,
        ColumnarError::DecodedByteBudgetExceeded {
            required: requirements.decoded,
            maximum: 0,
        }
    );
    assert_eq!(
        write(EmbeddingColumnarBudgets::new(
            LARGE as u64,
            LARGE,
            0,
            requirements.decoded,
        )),
        Err(ColumnarError::RowGroupByteBudgetExceeded {
            required: requirements.group,
            maximum: 0,
        })
    );
    assert_eq!(
        write(EmbeddingColumnarBudgets::new(
            LARGE as u64,
            0,
            requirements.group,
            requirements.decoded,
        )),
        Err(ColumnarError::RetainedByteBudgetExceeded {
            required: requirements.retained,
            maximum: 0,
        })
    );
    assert_budget_edges(encoded_len, requirements, &ALL_BUDGETS, write);
}

#[test]
fn cell_patch_writers_enforce_exact_and_one_short_resource_budgets() {
    for mode in [
        CellPatchFixtureMode::Contained,
        CellPatchFixtureMode::Interpolation,
    ] {
        let fixture = cell_patch_fixture(mode);
        let assignment_arrow = assignment_arrow_writer_requirements(&fixture.link);
        let edge_arrow = edge_arrow_writer_requirements(&fixture.link);
        let assignment_parquet = assignment_parquet_writer_requirements(&fixture.link);
        let edge_parquet = edge_parquet_writer_requirements(&fixture.link);
        macro_rules! assert_writer {
            ($writer:path, $requirements:expr) => {{
                let mut bytes = Vec::new();
                $writer(&mut bytes, &fixture.link, generous()).expect("generous writer");
                assert_writer_budget_edges(bytes.len(), $requirements, |limits| {
                    $writer(&mut Vec::new(), &fixture.link, limits)
                });
            }};
        }
        assert_writer!(write_cell_patch_assignment_table_arrow, assignment_arrow);
        assert_writer!(write_cell_patch_edge_table_arrow, edge_arrow);
        assert_writer!(
            write_cell_patch_assignment_table_parquet,
            assignment_parquet
        );
        assert_writer!(write_cell_patch_edge_table_parquet, edge_parquet);
    }
}

#[test]
fn cell_patch_full_readers_enforce_independent_exact_and_one_short_budgets() {
    for mode in [
        CellPatchFixtureMode::Contained,
        CellPatchFixtureMode::Interpolation,
    ] {
        let fixture = cell_patch_fixture(mode);
        let root = TempDir::new().expect("store root");
        let store_name = match mode {
            CellPatchFixtureMode::Contained => "cell-patch-budget-contained",
            CellPatchFixtureMode::Interpolation => "cell-patch-budget-interpolation",
        };
        let store =
            LocalArtifactStore::open(root.path(), StoreId::new(store_name).expect("store ID"))
                .expect("store");
        let assignment_arrow =
            publish_cell_patch_assignment_table_arrow(&store, &fixture.link, generous())
                .expect("publish assignment Arrow")
                .into_record();
        let edge_arrow = publish_cell_patch_edge_table_arrow(&store, &fixture.link, generous())
            .expect("publish edge Arrow")
            .into_record();
        let assignment_parquet =
            publish_cell_patch_assignment_table_parquet(&store, &fixture.link, generous())
                .expect("publish assignment Parquet")
                .into_record();
        let edge_parquet = publish_cell_patch_edge_table_parquet(&store, &fixture.link, generous())
            .expect("publish edge Parquet")
            .into_record();

        let mut assignment_arrow_bytes = Vec::new();
        write_cell_patch_assignment_table_arrow(
            &mut assignment_arrow_bytes,
            &fixture.link,
            generous(),
        )
        .expect("assignment Arrow bytes");
        let mut edge_arrow_bytes = Vec::new();
        write_cell_patch_edge_table_arrow(&mut edge_arrow_bytes, &fixture.link, generous())
            .expect("edge Arrow bytes");
        let mut assignment_parquet_bytes = Vec::new();
        write_cell_patch_assignment_table_parquet(
            &mut assignment_parquet_bytes,
            &fixture.link,
            generous(),
        )
        .expect("assignment Parquet bytes");
        let mut edge_parquet_bytes = Vec::new();
        write_cell_patch_edge_table_parquet(&mut edge_parquet_bytes, &fixture.link, generous())
            .expect("edge Parquet bytes");

        let assignment_decoded = assignment_decoded(fixture.link.assignments());
        let edge_decoded = edge_decoded(fixture.link.edges());
        let requirements = arrow_reader_requirements(&assignment_arrow_bytes);
        assert_eq!(requirements.decoded, assignment_decoded as u64);
        assert_budget_edges(
            assignment_arrow_bytes.len(),
            requirements,
            &ALL_BUDGETS,
            |limits| {
                validate_cell_patch_assignment_table_arrow_bytes(
                    &assignment_arrow_bytes,
                    &assignment_arrow,
                    &fixture.link,
                    limits,
                )
            },
        );
        let requirements = arrow_reader_requirements(&edge_arrow_bytes);
        assert_eq!(requirements.decoded, edge_decoded as u64);
        assert_budget_edges(
            edge_arrow_bytes.len(),
            requirements,
            &ALL_BUDGETS,
            |limits| {
                validate_cell_patch_edge_table_arrow_bytes(
                    &edge_arrow_bytes,
                    &edge_arrow,
                    &fixture.link,
                    limits,
                )
            },
        );
        let requirements = parquet_reader_requirements(
            &assignment_parquet_bytes,
            footer_shape(6),
            assignment_decoded as u64,
        );
        assert_budget_edges(
            assignment_parquet_bytes.len(),
            requirements,
            &ALL_BUDGETS,
            |limits| {
                validate_cell_patch_assignment_table_parquet_bytes(
                    &assignment_parquet_bytes,
                    &assignment_parquet,
                    &fixture.link,
                    limits,
                )
            },
        );
        let requirements =
            parquet_reader_requirements(&edge_parquet_bytes, footer_shape(4), edge_decoded as u64);
        assert_budget_edges(
            edge_parquet_bytes.len(),
            requirements,
            &ALL_BUDGETS,
            |limits| {
                validate_cell_patch_edge_table_parquet_bytes(
                    &edge_parquet_bytes,
                    &edge_parquet,
                    &fixture.link,
                    limits,
                )
            },
        );
    }
}

#[test]
fn cell_patch_profiles_cover_batch_boundaries_and_three_group_full_decode() {
    for (rows, expected_groups) in [(BATCH_ROWS, 1), (BATCH_ROWS + 1, 2)] {
        let fixture = interpolation_scale_fixture(rows);
        let mut assignment_arrow = Vec::new();
        write_cell_patch_assignment_table_arrow(&mut assignment_arrow, &fixture.link, generous())
            .expect("boundary assignment Arrow");
        let mut edge_arrow = Vec::new();
        write_cell_patch_edge_table_arrow(&mut edge_arrow, &fixture.link, generous())
            .expect("boundary edge Arrow");
        let mut assignment_parquet = Vec::new();
        write_cell_patch_assignment_table_parquet(
            &mut assignment_parquet,
            &fixture.link,
            generous(),
        )
        .expect("boundary assignment Parquet");
        let mut edge_parquet = Vec::new();
        write_cell_patch_edge_table_parquet(&mut edge_parquet, &fixture.link, generous())
            .expect("boundary edge Parquet");
        assert_eq!(
            preflight_cell_patch_assignment_table_arrow_bytes(
                &assignment_arrow,
                &fixture.link,
                generous(),
            )
            .expect("assignment Arrow preflight")
            .record_batch_count(),
            expected_groups,
        );
        assert_eq!(
            preflight_cell_patch_edge_table_arrow_bytes(&edge_arrow, &fixture.link, generous())
                .expect("edge Arrow preflight")
                .record_batch_count(),
            expected_groups,
        );
        assert_eq!(
            preflight_cell_patch_assignment_table_parquet_bytes(
                &assignment_parquet,
                &fixture.link,
                generous(),
            )
            .expect("assignment Parquet preflight")
            .row_group_count(),
            expected_groups,
        );
        assert_eq!(
            preflight_cell_patch_edge_table_parquet_bytes(
                &edge_parquet,
                &fixture.link,
                generous(),
            )
            .expect("edge Parquet preflight")
            .row_group_count(),
            expected_groups,
        );
        if rows == BATCH_ROWS + 1 {
            assert_writer_budget_edges(
                assignment_arrow.len(),
                assignment_arrow_writer_requirements(&fixture.link),
                |limits| {
                    write_cell_patch_assignment_table_arrow(&mut Vec::new(), &fixture.link, limits)
                },
            );
            assert_writer_budget_edges(
                edge_arrow.len(),
                edge_arrow_writer_requirements(&fixture.link),
                |limits| write_cell_patch_edge_table_arrow(&mut Vec::new(), &fixture.link, limits),
            );
            assert_writer_budget_edges(
                assignment_parquet.len(),
                assignment_parquet_writer_requirements(&fixture.link),
                |limits| {
                    write_cell_patch_assignment_table_parquet(
                        &mut Vec::new(),
                        &fixture.link,
                        limits,
                    )
                },
            );
            assert_writer_budget_edges(
                edge_parquet.len(),
                edge_parquet_writer_requirements(&fixture.link),
                |limits| {
                    write_cell_patch_edge_table_parquet(&mut Vec::new(), &fixture.link, limits)
                },
            );
        }
    }

    let fixture = interpolation_scale_fixture(BATCH_ROWS * 2 + 2);
    let root = TempDir::new().expect("store root");
    let store = LocalArtifactStore::open(
        root.path(),
        StoreId::new("cell-patch-three-groups").expect("store ID"),
    )
    .expect("store");
    let assignment_arrow =
        publish_cell_patch_assignment_table_arrow(&store, &fixture.link, generous())
            .expect("publish assignment Arrow")
            .into_record();
    let edge_arrow = publish_cell_patch_edge_table_arrow(&store, &fixture.link, generous())
        .expect("publish edge Arrow")
        .into_record();
    let assignment_parquet =
        publish_cell_patch_assignment_table_parquet(&store, &fixture.link, generous())
            .expect("publish assignment Parquet")
            .into_record();
    let edge_parquet = publish_cell_patch_edge_table_parquet(&store, &fixture.link, generous())
        .expect("publish edge Parquet")
        .into_record();
    assert_eq!(
        validate_cell_patch_assignment_table_arrow_from_store(
            &store,
            &assignment_arrow,
            &fixture.link,
            generous(),
        )
        .expect("three-batch assignment Arrow")
        .record_batch_count(),
        3,
    );
    assert_eq!(
        validate_cell_patch_edge_table_arrow_from_store(
            &store,
            &edge_arrow,
            &fixture.link,
            generous(),
        )
        .expect("three-batch edge Arrow")
        .record_batch_count(),
        3,
    );
    assert_eq!(
        validate_cell_patch_assignment_table_parquet_from_store(
            &store,
            &assignment_parquet,
            &fixture.link,
            generous(),
        )
        .expect("three-group assignment Parquet")
        .row_group_count(),
        3,
    );
    assert_eq!(
        validate_cell_patch_edge_table_parquet_from_store(
            &store,
            &edge_parquet,
            &fixture.link,
            generous(),
        )
        .expect("three-group edge Parquet")
        .row_group_count(),
        3,
    );
}

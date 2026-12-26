use super::*;

use crate::slide_domain::{half_micron_registry, patch_context, slide_hierarchy};

pub(crate) fn hierarchy(entity_count: usize) -> (CohortHierarchy, SlideId) {
    let slide_id = SlideId::new("graph-slide").expect("slide ID");
    let hierarchy = slide_hierarchy("graph-patient", &slide_id, (0..entity_count).map(patch_at));
    (hierarchy, slide_id)
}

pub(crate) fn context(
    hierarchy: &CohortHierarchy,
    slide: SlideId,
    entity_count: usize,
) -> PatchEmbeddingContext {
    let final_origin = u64::try_from(entity_count.saturating_sub(1)).expect("entity count") * 192;
    patch_context(
        hierarchy,
        slide,
        half_micron_registry(
            "graph-image-pixels",
            "graph-slide-micrometers",
            "graph-pixel-to-micrometer",
        ),
        [final_origin + 224, 224],
        PatchBoundaryPolicy::FullyContainedOnly,
        BUDGET,
    )
}

pub(crate) fn footprint_manifest(
    row_count: u64,
    parquet: bool,
    mutation: Option<PhysicalManifestMutation>,
) -> TableManifest {
    let mut columns = vec![
        TableColumn::new(
            "patch_id",
            TableColumnType::Scalar(TableScalarType::Utf8),
            false,
        )
        .expect("patch ID column"),
        TableColumn::new(
            "origin_x_px",
            TableColumnType::Scalar(TableScalarType::I64),
            mutation == Some(PhysicalManifestMutation::Nullability),
        )
        .expect("origin x column"),
        TableColumn::new(
            "origin_y_px",
            TableColumnType::Scalar(TableScalarType::I64),
            false,
        )
        .expect("origin y column"),
    ];
    if mutation == Some(PhysicalManifestMutation::Columns) {
        columns.push(
            TableColumn::new(
                "unexpected_column",
                TableColumnType::Scalar(TableScalarType::I64),
                false,
            )
            .expect("unexpected column"),
        );
    }
    TableManifest::new(
        if mutation == Some(PhysicalManifestMutation::Format) {
            if parquet {
                TableFormat::ArrowIpcFile
            } else {
                TableFormat::ParquetFile
            }
        } else if parquet {
            TableFormat::ParquetFile
        } else {
            TableFormat::ArrowIpcFile
        },
        if mutation == Some(PhysicalManifestMutation::Encoding) {
            "marklab.wrong.patch-footprint-table.v1"
        } else if parquet {
            "marklab.parquet.patch-footprint-table.v1"
        } else {
            "marklab.arrow-ipc.patch-footprint-table.v1"
        },
        if mutation == Some(PhysicalManifestMutation::RowCount) {
            row_count + 1
        } else {
            row_count
        },
        columns,
        if mutation == Some(PhysicalManifestMutation::PrimaryKey) {
            vec!["origin_y_px".to_owned()]
        } else {
            vec!["patch_id".to_owned()]
        },
    )
    .expect("footprint manifest")
}

pub(crate) fn overlap_manifest(
    row_count: u64,
    parquet: bool,
    mutation: Option<PhysicalManifestMutation>,
) -> TableManifest {
    let nullable_right = mutation == Some(PhysicalManifestMutation::Nullability);
    let mut columns = vec![
        TableColumn::new(
            "left_patch_id",
            TableColumnType::Scalar(TableScalarType::Utf8),
            false,
        )
        .expect("left patch column"),
        TableColumn::new(
            "right_patch_id",
            TableColumnType::Scalar(TableScalarType::Utf8),
            nullable_right,
        )
        .expect("right patch column"),
    ];
    if mutation == Some(PhysicalManifestMutation::Columns) {
        columns.push(
            TableColumn::new(
                "unexpected_column",
                TableColumnType::Scalar(TableScalarType::I64),
                false,
            )
            .expect("unexpected column"),
        );
    }
    TableManifest::new(
        if mutation == Some(PhysicalManifestMutation::Format) {
            if parquet {
                TableFormat::ArrowIpcFile
            } else {
                TableFormat::ParquetFile
            }
        } else if parquet {
            TableFormat::ParquetFile
        } else {
            TableFormat::ArrowIpcFile
        },
        if mutation == Some(PhysicalManifestMutation::Encoding) {
            "marklab.wrong.patch-overlap-edge-table.v1"
        } else if parquet {
            "marklab.parquet.patch-overlap-edge-table.v1"
        } else {
            "marklab.arrow-ipc.patch-overlap-edge-table.v1"
        },
        if mutation == Some(PhysicalManifestMutation::RowCount) {
            row_count + 1
        } else {
            row_count
        },
        columns,
        if nullable_right || mutation == Some(PhysicalManifestMutation::PrimaryKey) {
            vec!["left_patch_id".to_owned()]
        } else {
            vec!["left_patch_id".to_owned(), "right_patch_id".to_owned()]
        },
    )
    .expect("overlap manifest")
}

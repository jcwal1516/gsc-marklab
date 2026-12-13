use arrow::array::{Array, StringArray, UInt64Array};

use crate::columnar::{ArrowIpcFailure, ColumnarError};
use profile::arrow_failure;

pub(crate) mod cell_patch;
pub(crate) mod matrix;
pub(crate) mod patch_region;
pub(crate) mod preflight;
pub(crate) mod profile;
mod publication;
pub(crate) mod reader;
mod writer;

pub use cell_patch::{
    preflight_cell_patch_assignment_table_arrow_bytes, preflight_cell_patch_edge_table_arrow_bytes,
    publish_cell_patch_assignment_table_arrow, publish_cell_patch_edge_table_arrow,
    validate_cell_patch_assignment_table_arrow_bytes,
    validate_cell_patch_assignment_table_arrow_from_store,
    validate_cell_patch_edge_table_arrow_bytes, validate_cell_patch_edge_table_arrow_from_store,
    verify_cell_patch_assignment_table_arrow_bytes,
    verify_cell_patch_assignment_table_arrow_from_store, verify_cell_patch_edge_table_arrow_bytes,
    verify_cell_patch_edge_table_arrow_from_store, write_cell_patch_assignment_table_arrow,
    write_cell_patch_edge_table_arrow, CellPatchAssignmentArrowPreflight,
    CellPatchEdgeArrowPreflight,
};
pub use matrix::{
    preflight_patch_embedding_table_arrow_bytes, preflight_region_embedding_table_arrow_bytes,
    preflight_slide_embedding_table_arrow_bytes, publish_patch_embedding_table_arrow,
    publish_region_embedding_table_arrow, publish_slide_embedding_table_arrow,
    read_patch_embedding_table_arrow_bytes, read_patch_embedding_table_arrow_from_store,
    validate_patch_embedding_table_arrow_bytes, validate_patch_embedding_table_arrow_from_store,
    validate_region_embedding_table_arrow_bytes, validate_region_embedding_table_arrow_from_store,
    validate_slide_embedding_table_arrow_bytes, validate_slide_embedding_table_arrow_from_store,
    verify_patch_embedding_table_arrow_bytes, verify_patch_embedding_table_arrow_from_store,
    verify_region_embedding_table_arrow_bytes, verify_region_embedding_table_arrow_from_store,
    verify_slide_embedding_table_arrow_bytes, verify_slide_embedding_table_arrow_from_store,
    write_patch_embedding_table_arrow, write_region_embedding_table_arrow,
    write_slide_embedding_table_arrow, MultiscaleMatrixArrowPreflight,
};
pub use patch_region::{
    preflight_patch_region_link_arrow_bytes, publish_patch_region_link_arrow,
    validate_patch_region_link_arrow_bytes, validate_patch_region_link_arrow_from_store,
    verify_patch_region_link_arrow_bytes, verify_patch_region_link_arrow_from_store,
    write_patch_region_link_arrow, PatchRegionArrowPreflight,
};
pub use preflight::{
    preflight_patch_footprint_set_arrow_bytes, preflight_patch_overlap_graph_arrow_bytes,
    PatchFootprintArrowPreflight, PatchOverlapArrowPreflight,
};
pub use publication::{publish_patch_footprint_set_arrow, publish_patch_overlap_graph_arrow};
pub use reader::{
    validate_patch_footprint_set_arrow_bytes, validate_patch_footprint_set_arrow_from_store,
    validate_patch_overlap_graph_arrow_bytes, validate_patch_overlap_graph_arrow_from_store,
    verify_patch_footprint_set_arrow_bytes, verify_patch_footprint_set_arrow_from_store,
    verify_patch_overlap_graph_arrow_bytes, verify_patch_overlap_graph_arrow_from_store,
};
pub use writer::{write_patch_footprint_set_arrow, write_patch_overlap_graph_arrow};

/// Downcast one stock-decoded column, rejecting an unexpected physical type.
fn string_column(
    batch: &arrow::record_batch::RecordBatch,
    index: usize,
) -> Result<&StringArray, ColumnarError> {
    batch
        .column(index)
        .as_any()
        .downcast_ref::<StringArray>()
        .ok_or_else(|| arrow_failure(ArrowIpcFailure::StockDecode))
}

fn u64_column(
    batch: &arrow::record_batch::RecordBatch,
    index: usize,
) -> Result<&UInt64Array, ColumnarError> {
    batch
        .column(index)
        .as_any()
        .downcast_ref::<UInt64Array>()
        .ok_or_else(|| arrow_failure(ArrowIpcFailure::StockDecode))
}

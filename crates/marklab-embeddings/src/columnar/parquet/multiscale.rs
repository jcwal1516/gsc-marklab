use arrow::array::{Array, StringArray, UInt64Array};

use super::physical::parquet_failure;
use crate::columnar::{ColumnarError, ParquetFailure};

pub(in crate::columnar::parquet) mod cell_patch;
pub(in crate::columnar::parquet) mod matrix;
pub(in crate::columnar::parquet) mod patch_region;
pub(in crate::columnar::parquet) mod preflight;
pub(in crate::columnar::parquet) mod profile;
mod publication;
pub(in crate::columnar::parquet) mod reader;
mod writer;
mod writer_resources;

pub use cell_patch::{
    preflight_cell_patch_assignment_table_parquet_bytes,
    preflight_cell_patch_edge_table_parquet_bytes, publish_cell_patch_assignment_table_parquet,
    publish_cell_patch_edge_table_parquet, validate_cell_patch_assignment_table_parquet_bytes,
    validate_cell_patch_assignment_table_parquet_from_store,
    validate_cell_patch_edge_table_parquet_bytes,
    validate_cell_patch_edge_table_parquet_from_store,
    verify_cell_patch_assignment_table_parquet_bytes,
    verify_cell_patch_assignment_table_parquet_from_store,
    verify_cell_patch_edge_table_parquet_bytes, verify_cell_patch_edge_table_parquet_from_store,
    write_cell_patch_assignment_table_parquet, write_cell_patch_edge_table_parquet,
    CellPatchAssignmentParquetPreflight, CellPatchEdgeParquetPreflight,
};
pub use matrix::{
    preflight_patch_embedding_table_parquet_bytes, preflight_region_embedding_table_parquet_bytes,
    preflight_slide_embedding_table_parquet_bytes, publish_patch_embedding_table_parquet,
    publish_region_embedding_table_parquet, publish_slide_embedding_table_parquet,
    validate_patch_embedding_table_parquet_bytes,
    validate_patch_embedding_table_parquet_from_store,
    validate_region_embedding_table_parquet_bytes,
    validate_region_embedding_table_parquet_from_store,
    validate_slide_embedding_table_parquet_bytes,
    validate_slide_embedding_table_parquet_from_store, verify_patch_embedding_table_parquet_bytes,
    verify_patch_embedding_table_parquet_from_store, verify_region_embedding_table_parquet_bytes,
    verify_region_embedding_table_parquet_from_store, verify_slide_embedding_table_parquet_bytes,
    verify_slide_embedding_table_parquet_from_store, write_patch_embedding_table_parquet,
    write_region_embedding_table_parquet, write_slide_embedding_table_parquet,
    MultiscaleMatrixParquetPreflight,
};
pub use patch_region::{
    preflight_patch_region_link_parquet_bytes, publish_patch_region_link_parquet,
    validate_patch_region_link_parquet_bytes, validate_patch_region_link_parquet_from_store,
    verify_patch_region_link_parquet_bytes, verify_patch_region_link_parquet_from_store,
    write_patch_region_link_parquet, PatchRegionParquetPreflight,
};
pub use preflight::{
    preflight_patch_footprint_set_parquet_bytes, preflight_patch_overlap_graph_parquet_bytes,
    PatchFootprintParquetPreflight, PatchOverlapParquetPreflight,
};
pub use publication::{publish_patch_footprint_set_parquet, publish_patch_overlap_graph_parquet};
pub use reader::{
    validate_patch_footprint_set_parquet_bytes, validate_patch_footprint_set_parquet_from_store,
    validate_patch_overlap_graph_parquet_bytes, validate_patch_overlap_graph_parquet_from_store,
    verify_patch_footprint_set_parquet_bytes, verify_patch_footprint_set_parquet_from_store,
    verify_patch_overlap_graph_parquet_bytes, verify_patch_overlap_graph_parquet_from_store,
};
pub use writer::{write_patch_footprint_set_parquet, write_patch_overlap_graph_parquet};

/// Downcast one stock-decoded column, rejecting an unexpected physical type.
fn string_column(
    batch: &arrow::record_batch::RecordBatch,
    index: usize,
) -> Result<&StringArray, ColumnarError> {
    batch
        .column(index)
        .as_any()
        .downcast_ref::<StringArray>()
        .ok_or_else(|| parquet_failure(ParquetFailure::StockDecode))
}

fn u64_column(
    batch: &arrow::record_batch::RecordBatch,
    index: usize,
) -> Result<&UInt64Array, ColumnarError> {
    batch
        .column(index)
        .as_any()
        .downcast_ref::<UInt64Array>()
        .ok_or_else(|| parquet_failure(ParquetFailure::StockDecode))
}

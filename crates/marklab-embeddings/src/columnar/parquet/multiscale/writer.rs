use std::io::Write;

use crate::{ExpectedPatchSet, PatchEmbeddingContext, PatchFootprintSet, PatchOverlapGraph};

use super::profile::{footprint_schema, overlap_schema, writer_properties, SpatialParquetProfile};
use crate::columnar::{
    multiscale::{validate_footprint_domain, validate_overlap_domain},
    parquet::{
        columns::{write_rows, writer_estimates},
        memory::enforce_footer_bound,
    },
    ColumnarError, EmbeddingColumnarBudgets, SpatialColumnarWriteSummary,
};

/// Write the exact deterministic Parquet profile for a patch-footprint set.
pub fn write_patch_footprint_set_parquet(
    output: &mut (dyn Write + Send),
    expected: &ExpectedPatchSet,
    context: &PatchEmbeddingContext,
    footprints: &PatchFootprintSet,
    budgets: EmbeddingColumnarBudgets,
) -> Result<SpatialColumnarWriteSummary, ColumnarError> {
    validate_footprint_domain(expected, context, footprints)?;
    let profile = SpatialParquetProfile::Footprint;
    let rows = footprints.footprints();
    enforce_footer_bound(rows.len())?;
    writer_estimates(rows)?.enforce(budgets)?;
    let properties = writer_properties(profile, expected, footprints, None);
    let schema = footprint_schema();
    write_rows(output, schema, properties, rows, budgets)
}

/// Write the exact deterministic Parquet profile for a patch-overlap graph.
pub fn write_patch_overlap_graph_parquet(
    output: &mut (dyn Write + Send),
    expected: &ExpectedPatchSet,
    context: &PatchEmbeddingContext,
    footprints: &PatchFootprintSet,
    overlap: &PatchOverlapGraph,
    budgets: EmbeddingColumnarBudgets,
) -> Result<SpatialColumnarWriteSummary, ColumnarError> {
    validate_overlap_domain(expected, context, footprints, overlap)?;
    let profile = SpatialParquetProfile::Overlap;
    let rows = overlap.edges();
    enforce_footer_bound(rows.len())?;
    writer_estimates(rows)?.enforce(budgets)?;
    let properties = writer_properties(profile, expected, footprints, Some(overlap));
    let schema = overlap_schema();
    write_rows(output, schema, properties, rows, budgets)
}

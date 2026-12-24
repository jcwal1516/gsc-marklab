use crate::columnar::driver::*;
use crate::*;
use marklab_project::{ArtifactPublication, LocalArtifactStore};

/// Durably publish a new canonical Parquet patch footprint set in two passes (size/digest, replay).
pub fn publish_patch_footprint_set_parquet(
    store: &LocalArtifactStore,
    expected: &ExpectedPatchSet,
    context: &PatchEmbeddingContext,
    footprints: &PatchFootprintSet,
    budgets: EmbeddingColumnarBudgets,
) -> Result<ArtifactPublication, ColumnarPublicationError> {
    publish::<Parquet, PatchFootprintEntity>(
        store,
        &PatchFootprintWriteContext {
            expected,
            context,
            footprints,
        },
        budgets,
    )
}

/// Durably publish a new canonical Parquet patch overlap graph in two passes (size/digest, replay).
pub fn publish_patch_overlap_graph_parquet(
    store: &LocalArtifactStore,
    expected: &ExpectedPatchSet,
    context: &PatchEmbeddingContext,
    footprints: &PatchFootprintSet,
    overlap: &PatchOverlapGraph,
    budgets: EmbeddingColumnarBudgets,
) -> Result<ArtifactPublication, ColumnarPublicationError> {
    publish::<Parquet, PatchOverlapEntity>(
        store,
        &PatchOverlapWriteContext {
            expected,
            context,
            footprints,
            overlap,
        },
        budgets,
    )
}

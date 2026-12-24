use crate::columnar::driver::*;
use crate::*;
use marklab_project::{ArtifactPublication, LocalArtifactStore};

/// Durably publish a new canonical Arrow IPC patch footprint set in two passes (size/digest, replay).
pub fn publish_patch_footprint_set_arrow(
    store: &LocalArtifactStore,
    expected: &ExpectedPatchSet,
    context: &PatchEmbeddingContext,
    footprints: &PatchFootprintSet,
    budgets: EmbeddingColumnarBudgets,
) -> Result<ArtifactPublication, ColumnarPublicationError> {
    publish::<ArrowIpc, PatchFootprintEntity>(
        store,
        &PatchFootprintWriteContext {
            expected,
            context,
            footprints,
        },
        budgets,
    )
}

/// Durably publish a new canonical Arrow IPC patch overlap graph in two passes (size/digest, replay).
pub fn publish_patch_overlap_graph_arrow(
    store: &LocalArtifactStore,
    expected: &ExpectedPatchSet,
    context: &PatchEmbeddingContext,
    footprints: &PatchFootprintSet,
    overlap: &PatchOverlapGraph,
    budgets: EmbeddingColumnarBudgets,
) -> Result<ArtifactPublication, ColumnarPublicationError> {
    publish::<ArrowIpc, PatchOverlapEntity>(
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

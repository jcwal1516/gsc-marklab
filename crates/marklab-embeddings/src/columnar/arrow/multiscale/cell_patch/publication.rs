use crate::columnar::driver::*;
use crate::*;
use marklab_project::{ArtifactPublication, LocalArtifactStore};

/// Durably publish a new canonical Arrow IPC cell-patch assignment table in two passes (size/digest, replay).
pub fn publish_cell_patch_assignment_table_arrow(
    store: &LocalArtifactStore,
    link: &CellPatchLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<ArtifactPublication, ColumnarPublicationError> {
    publish::<ArrowIpc, CellPatchAssignmentEntity>(store, &link, budgets)
}

/// Durably publish a new canonical Arrow IPC cell-patch edge table in two passes (size/digest, replay).
pub fn publish_cell_patch_edge_table_arrow(
    store: &LocalArtifactStore,
    link: &CellPatchLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<ArtifactPublication, ColumnarPublicationError> {
    publish::<ArrowIpc, CellPatchEdgeEntity>(store, &link, budgets)
}

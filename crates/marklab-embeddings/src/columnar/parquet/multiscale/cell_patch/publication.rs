use crate::columnar::driver::*;
use crate::*;
use marklab_project::{ArtifactPublication, LocalArtifactStore};

/// Durably publish a new canonical Parquet cell-patch assignment table in two passes (size/digest, replay).
pub fn publish_cell_patch_assignment_table_parquet(
    store: &LocalArtifactStore,
    link: &CellPatchLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<ArtifactPublication, ColumnarPublicationError> {
    publish::<Parquet, CellPatchAssignmentEntity>(store, &link, budgets)
}

/// Durably publish a new canonical Parquet cell-patch edge table in two passes (size/digest, replay).
pub fn publish_cell_patch_edge_table_parquet(
    store: &LocalArtifactStore,
    link: &CellPatchLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<ArtifactPublication, ColumnarPublicationError> {
    publish::<Parquet, CellPatchEdgeEntity>(store, &link, budgets)
}

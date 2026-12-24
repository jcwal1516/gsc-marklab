use crate::columnar::driver::*;
use crate::*;
use marklab_project::{ArtifactPublication, LocalArtifactStore};

/// Durably publish a new canonical Arrow IPC cell embedding row link in two passes (size/digest, replay).
pub fn publish_cell_embedding_row_link_arrow(
    store: &LocalArtifactStore,
    row_link: &CellEmbeddingRowLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<ArtifactPublication, ColumnarPublicationError> {
    publish::<ArrowIpc, CellEmbeddingRowLinkEntity>(store, &row_link, budgets)
}

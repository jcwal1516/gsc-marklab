use crate::columnar::driver::*;
pub use crate::columnar::error::ColumnarPublicationError;
use crate::*;
use marklab_project::{ArtifactPublication, LocalArtifactStore};

pub fn publish_cell_embedding_table_arrow(
    store: &LocalArtifactStore,
    table: &CellEmbeddingTable,
    bindings: CellEmbeddingTablePhysicalBindings,
    budgets: EmbeddingColumnarBudgets,
) -> Result<ArtifactPublication, ColumnarPublicationError> {
    publish::<ArrowIpc, CellEmbeddingTableEntity>(
        store,
        &CellEmbeddingTableWriteContext { table, bindings },
        budgets,
    )
}

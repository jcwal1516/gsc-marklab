use crate::columnar::driver::*;
use crate::*;
use marklab_project::{ArtifactPublication, LocalArtifactStore};

/// Durably publish a new canonical Parquet cell embedding table in two passes (size/digest, replay).
pub fn publish_cell_embedding_table_parquet(
    store: &LocalArtifactStore,
    table: &CellEmbeddingTable,
    bindings: CellEmbeddingTablePhysicalBindings,
    budgets: EmbeddingColumnarBudgets,
) -> Result<ArtifactPublication, ColumnarPublicationError> {
    publish::<Parquet, CellEmbeddingTableEntity>(
        store,
        &CellEmbeddingTableWriteContext { table, bindings },
        budgets,
    )
}

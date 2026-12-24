use crate::columnar::driver::*;
use crate::*;
use marklab_project::{ArtifactPublication, LocalArtifactStore};

/// Durably publish a new canonical Parquet patch embedding table in two passes (size/digest, replay).
pub fn publish_patch_embedding_table_parquet(
    store: &LocalArtifactStore,
    table: &PatchEmbeddingTable,
    budgets: EmbeddingColumnarBudgets,
) -> Result<ArtifactPublication, ColumnarPublicationError> {
    publish::<Parquet, PatchEmbeddingTableEntity>(store, &table, budgets)
}

/// Durably publish a new canonical Parquet region embedding table in two passes (size/digest, replay).
pub fn publish_region_embedding_table_parquet(
    store: &LocalArtifactStore,
    table: &RegionEmbeddingTable,
    budgets: EmbeddingColumnarBudgets,
) -> Result<ArtifactPublication, ColumnarPublicationError> {
    publish::<Parquet, RegionEmbeddingTableEntity>(store, &table, budgets)
}

/// Durably publish a new canonical Parquet slide embedding table in two passes (size/digest, replay).
pub fn publish_slide_embedding_table_parquet(
    store: &LocalArtifactStore,
    table: &SlideEmbeddingTable,
    budgets: EmbeddingColumnarBudgets,
) -> Result<ArtifactPublication, ColumnarPublicationError> {
    publish::<Parquet, SlideEmbeddingTableEntity>(store, &table, budgets)
}

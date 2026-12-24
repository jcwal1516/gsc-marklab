use crate::columnar::driver::*;
use crate::*;
use marklab_project::{ArtifactPublication, LocalArtifactStore};

/// Durably publish a new canonical Parquet patch-region link in two passes (size/digest, replay).
pub fn publish_patch_region_link_parquet(
    store: &LocalArtifactStore,
    link: &PatchRegionLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<ArtifactPublication, ColumnarPublicationError> {
    publish::<Parquet, PatchRegionEntity>(store, &link, budgets)
}

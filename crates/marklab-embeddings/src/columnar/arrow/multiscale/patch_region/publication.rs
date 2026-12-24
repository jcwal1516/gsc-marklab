use crate::columnar::driver::*;
use crate::*;
use marklab_project::{ArtifactPublication, LocalArtifactStore};

/// Durably publish a new canonical Arrow IPC patch-region link in two passes (size/digest, replay).
pub fn publish_patch_region_link_arrow(
    store: &LocalArtifactStore,
    link: &PatchRegionLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<ArtifactPublication, ColumnarPublicationError> {
    publish::<ArrowIpc, PatchRegionEntity>(store, &link, budgets)
}

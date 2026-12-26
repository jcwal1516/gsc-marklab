use std::mem::size_of;

use super::{
    allocation::try_vec_capacity, error::MultiscaleEmbeddingError, footprint::PatchFootprint,
};

pub(super) struct PatchBuckets {
    entries: Vec<BucketEntry>,
    extent: [i64; 2],
}

/// Field order is the sort order.
#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
struct BucketEntry {
    key: [i64; 2],
    patch_index: usize,
}

impl PatchBuckets {
    pub(super) const ENTRY_BYTES: usize = size_of::<BucketEntry>();

    pub(super) fn new(
        footprints: &[PatchFootprint],
        extent: [i64; 2],
    ) -> Result<Self, MultiscaleEmbeddingError> {
        let mut buckets = Self {
            entries: try_vec_capacity(footprints.len())?,
            extent,
        };
        for (patch_index, footprint) in footprints.iter().enumerate() {
            let key = buckets.key(footprint.origin_px());
            buckets.entries.push(BucketEntry { key, patch_index });
        }
        buckets.entries.sort_unstable();
        Ok(buckets)
    }

    /// Y/X grid cell of an X/Y pixel position.
    pub(super) fn key(&self, point_px: [i64; 2]) -> [i64; 2] {
        [
            point_px[1].div_euclid(self.extent[1]),
            point_px[0].div_euclid(self.extent[0]),
        ]
    }

    /// Ascending patch indices in one grid cell.
    pub(super) fn patches_in(&self, key: [i64; 2]) -> impl Iterator<Item = usize> + '_ {
        let start = self.entries.partition_point(|entry| entry.key < key);
        let end = self.entries.partition_point(|entry| entry.key <= key);
        self.entries[start..end]
            .iter()
            .map(|entry| entry.patch_index)
    }
}

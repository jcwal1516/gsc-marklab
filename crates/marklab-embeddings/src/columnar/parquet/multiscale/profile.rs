use arrow::datatypes::Schema;
use parquet::file::{metadata::KeyValue, properties::WriterProperties};

use crate::{
    ExpectedPatchSet, PatchFootprint, PatchFootprintSet, PatchOverlapEdge, PatchOverlapGraph,
};

use super::super::profile::writer_properties_with_metadata;
use crate::columnar::{
    logical::arrow_fields,
    multiscale::{footprint_metadata, overlap_metadata},
};
use crate::multiscale::physical::SpatialPhysicalEncoding;

pub(in crate::columnar::parquet) const FOOTPRINT_ROOT: &str = "marklab_patch_footprint_table";
pub(in crate::columnar::parquet) const OVERLAP_ROOT: &str = "marklab_patch_overlap_edge_table";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::columnar::parquet) enum SpatialParquetProfile {
    Footprint,
    Overlap,
}

impl SpatialParquetProfile {
    pub(in crate::columnar::parquet) fn root(self) -> &'static str {
        match self {
            Self::Footprint => FOOTPRINT_ROOT,
            Self::Overlap => OVERLAP_ROOT,
        }
    }
}

pub(in crate::columnar::parquet) fn footprint_schema() -> Schema {
    Schema::new(arrow_fields::<PatchFootprint>())
}

pub(in crate::columnar::parquet) fn overlap_schema() -> Schema {
    Schema::new(arrow_fields::<PatchOverlapEdge>())
}

pub(in crate::columnar::parquet) fn writer_properties(
    profile: SpatialParquetProfile,
    expected: &ExpectedPatchSet,
    footprints: &PatchFootprintSet,
    overlap: Option<&PatchOverlapGraph>,
) -> WriterProperties {
    let metadata = metadata_entries(profile, expected, footprints, overlap)
        .into_iter()
        .map(|(key, value)| KeyValue::new(key, Some(value)))
        .collect();
    writer_properties_with_metadata(metadata)
}

pub(in crate::columnar::parquet) fn metadata_entries(
    profile: SpatialParquetProfile,
    expected: &ExpectedPatchSet,
    footprints: &PatchFootprintSet,
    overlap: Option<&PatchOverlapGraph>,
) -> Vec<(String, String)> {
    let encoding = SpatialPhysicalEncoding::Parquet;
    match profile {
        SpatialParquetProfile::Footprint => {
            footprint_metadata(encoding, expected, footprints).into()
        }
        SpatialParquetProfile::Overlap => {
            let overlap = overlap.expect("validated overlap profile requires overlap domain");
            overlap_metadata(encoding, expected, footprints, overlap).into()
        }
    }
}

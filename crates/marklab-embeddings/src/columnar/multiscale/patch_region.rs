use marklab_project::ArtifactId;

use crate::{
    multiscale::physical::{
        encoding_version, schema_id, SpatialArtifactRole, SpatialPhysicalEncoding,
    },
    rational::greatest_common_divisor,
    PatchRegionDeclaration, PatchRegionLink, PatchRegionRelation,
};

use super::ColumnarError;
use crate::columnar::logical::{ColumnRole, LogicalColumn, LogicalRow};

/// The canonical patch-region columns, shared by the Arrow IPC and Parquet profiles.
impl LogicalRow for PatchRegionDeclaration {
    const COLUMNS: &'static [LogicalColumn<Self>] = &[
        LogicalColumn::utf8("patch_id", ColumnRole::Key, |row| row.patch_id().as_str()),
        LogicalColumn::utf8("region_id", ColumnRole::Key, |row| row.region_id().as_str()),
        LogicalColumn::utf8("relation", ColumnRole::Value, |row| {
            row.relation().wire_name()
        }),
        LogicalColumn::uint64("overlap_numerator", ColumnRole::Value, |row| {
            row.numerator()
        }),
        LogicalColumn::uint64("overlap_denominator", ColumnRole::Value, |row| {
            row.denominator()
        }),
    ];
}

pub(crate) const PATCH_REGION_METADATA_KEYS: [&str; 13] = [
    "marklab.assessed_pair_count",
    "marklab.assessment_artifact_id",
    "marklab.assessment_policy",
    "marklab.converter_artifact_id",
    "marklab.encoding_version",
    "marklab.expected_patches_artifact_id",
    "marklab.expected_regions_artifact_id",
    "marklab.footprint_artifact_id",
    "marklab.link_logical_digest",
    "marklab.owning_slide_id",
    "marklab.patch_context_artifact_id",
    "marklab.schema_id",
    "marklab.schema_version",
];

pub(crate) fn patch_region_dependencies(link: &PatchRegionLink) -> [ArtifactId; 6] {
    let mut dependencies = [
        link.expected_patches_artifact_id(),
        link.expected_regions_artifact_id(),
        link.patch_context_artifact_id(),
        link.patch_footprints_artifact_id(),
        link.converter_artifact_id(),
        link.assessment_artifact_id(),
    ];
    dependencies.sort_unstable();
    dependencies
}

pub(crate) fn patch_region_metadata(
    encoding: SpatialPhysicalEncoding,
    link: &PatchRegionLink,
) -> [(String, String); 13] {
    let role = SpatialArtifactRole::PatchRegion;
    let values = [
        link.assessed_pair_count().to_string(),
        link.assessment_artifact_id().to_string(),
        "expected_cartesian_exhaustive".to_owned(),
        link.converter_artifact_id().to_string(),
        encoding_version(role, encoding).to_owned(),
        link.expected_patches_artifact_id().to_string(),
        link.expected_regions_artifact_id().to_string(),
        link.patch_footprints_artifact_id().to_string(),
        link.logical_digest().to_string(),
        link.owning_slide_id().as_str().to_owned(),
        link.patch_context_artifact_id().to_string(),
        schema_id(role).to_owned(),
        "1".to_owned(),
    ];
    std::array::from_fn(|index| {
        (
            PATCH_REGION_METADATA_KEYS[index].to_owned(),
            values[index].clone(),
        )
    })
}

pub(crate) fn validate_patch_region_domain(link: &PatchRegionLink) -> Result<(), ColumnarError> {
    let dependencies = patch_region_dependencies(link);
    if dependencies.windows(2).any(|pair| pair[0] == pair[1])
        || u64::try_from(link.nonzero_relation_count()).map_err(|_| ColumnarError::SizeOverflow)?
            > link.assessed_pair_count()
        || link.nonzero_relations().windows(2).any(|pair| {
            (pair[0].patch_id(), pair[0].region_id()) >= (pair[1].patch_id(), pair[1].region_id())
        })
        || link
            .nonzero_relations()
            .iter()
            .any(|row| match row.relation() {
                PatchRegionRelation::FullyContained => {
                    row.numerator() != 1 || row.denominator() != 1
                }
                PatchRegionRelation::PartialOverlap => {
                    row.numerator() == 0
                        || row.numerator() >= row.denominator()
                        || greatest_common_divisor(row.numerator(), row.denominator()) != 1
                }
            })
    {
        return Err(ColumnarError::ArtifactBindingMismatch);
    }
    Ok(())
}

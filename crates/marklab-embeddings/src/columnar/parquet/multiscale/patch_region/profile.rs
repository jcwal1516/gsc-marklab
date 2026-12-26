use arrow::datatypes::Schema;
use marklab_parquet::WriterProperties;

use crate::{PatchRegionDeclaration, PatchRegionLink};

use crate::columnar::{
    logical::arrow_fields,
    multiscale::{patch_region_metadata, validate_patch_region_domain},
    parquet::profile::profile_properties,
    ColumnarError,
};
use crate::multiscale::physical::SpatialPhysicalEncoding;

pub(in crate::columnar::parquet) const ROOT: &str = "marklab_patch_region_link";

pub(in crate::columnar::parquet) fn schema() -> Schema {
    Schema::new(arrow_fields::<PatchRegionDeclaration>())
}

pub(in crate::columnar::parquet) fn writer_properties(
    link: &PatchRegionLink,
) -> Result<WriterProperties, ColumnarError> {
    validate_patch_region_domain(link)?;
    let metadata = patch_region_metadata(SpatialPhysicalEncoding::Parquet, link);
    Ok(profile_properties(ROOT, metadata))
}

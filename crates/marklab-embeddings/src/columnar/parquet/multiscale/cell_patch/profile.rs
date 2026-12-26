use arrow::datatypes::Schema;
use marklab_parquet::WriterProperties;

use crate::{
    columnar::{
        logical::arrow_fields,
        multiscale::{cell_patch_metadata, validate_cell_patch_domain, CellPatchTable},
        parquet::profile::profile_properties,
        ColumnarError,
    },
    multiscale::physical::SpatialPhysicalEncoding,
    CellPatchAssignment, CellPatchEdge, CellPatchLink,
};

pub(in crate::columnar::parquet) const ASSIGNMENT_ROOT: &str =
    "marklab_cell_patch_assignment_table";
pub(in crate::columnar::parquet) const EDGE_ROOT: &str = "marklab_cell_patch_edge_table";

pub(in crate::columnar::parquet) fn assignment_schema() -> Schema {
    Schema::new(arrow_fields::<CellPatchAssignment>())
}

pub(in crate::columnar::parquet) fn edge_schema() -> Schema {
    Schema::new(arrow_fields::<CellPatchEdge>())
}

pub(in crate::columnar::parquet) fn expected_schema(profile: CellPatchTable) -> Schema {
    match profile {
        CellPatchTable::Assignment => assignment_schema(),
        CellPatchTable::Edge => edge_schema(),
    }
}

pub(in crate::columnar::parquet) fn writer_properties(
    profile: CellPatchTable,
    link: &CellPatchLink,
) -> Result<WriterProperties, ColumnarError> {
    validate_cell_patch_domain(link)?;
    let metadata = cell_patch_metadata(profile.role(), SpatialPhysicalEncoding::Parquet, link);
    let root = match profile {
        CellPatchTable::Assignment => ASSIGNMENT_ROOT,
        CellPatchTable::Edge => EDGE_ROOT,
    };
    Ok(profile_properties(root, metadata))
}

use marklab_project::{ArtifactId, ArtifactRecord};

use crate::{
    multiscale::physical::{
        encoding_version, schema_id, SpatialArtifactRole, SpatialPhysicalEncoding,
    },
    rational::greatest_common_divisor,
    CellPatchAssignment, CellPatchAssignmentMode, CellPatchAssignmentStatus, CellPatchEdge,
    CellPatchLink,
};

use super::{validate_spatial_record, ColumnarError};
use crate::columnar::logical::{aggregate_decoded_bytes, ColumnRole, LogicalColumn, LogicalRow};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CellPatchTable {
    Assignment,
    Edge,
}

impl CellPatchTable {
    pub(crate) fn role(self) -> SpatialArtifactRole {
        match self {
            Self::Assignment => SpatialArtifactRole::CellPatchAssignment,
            Self::Edge => SpatialArtifactRole::CellPatchEdge,
        }
    }

    pub(crate) fn row_count(self, link: &CellPatchLink) -> usize {
        match self {
            Self::Assignment => link.assignment_count(),
            Self::Edge => link.edge_count(),
        }
    }

    pub(crate) fn decoded_bytes(
        self,
        link: &CellPatchLink,
        batch_rows: usize,
    ) -> Result<u64, ColumnarError> {
        match self {
            Self::Assignment => aggregate_decoded_bytes(link.assignments(), batch_rows),
            Self::Edge => aggregate_decoded_bytes(link.edges(), batch_rows),
        }
    }

    pub(crate) fn validate_record(
        self,
        record: &ArtifactRecord,
        encoded_len: u64,
        encoding: SpatialPhysicalEncoding,
        link: &CellPatchLink,
    ) -> Result<(), ColumnarError> {
        validate_spatial_record(
            record,
            encoded_len,
            self.role(),
            encoding,
            self.row_count(link),
            &cell_patch_dependencies(link),
        )
    }
}

impl LogicalRow for CellPatchAssignment {
    const COLUMNS: &'static [LogicalColumn<Self>] = &[
        LogicalColumn::utf8("cell_id", ColumnRole::Key, |row| row.cell_id().as_str()),
        LogicalColumn::utf8("assignment_status", ColumnRole::Value, |row| {
            row.status().wire_name()
        }),
        LogicalColumn::uint64("anchor_x_bits", ColumnRole::Value, |row| {
            row.anchor_px()[0].to_bits()
        }),
        LogicalColumn::uint64("anchor_y_bits", ColumnRole::Value, |row| {
            row.anchor_px()[1].to_bits()
        }),
        LogicalColumn::uint64("edge_start", ColumnRole::Value, |row| row.edge_start()),
        LogicalColumn::uint64("edge_count", ColumnRole::Value, |row| row.edge_count()),
    ];
}

/// Contained links have two null weights.
impl LogicalRow for CellPatchEdge {
    const COLUMNS: &'static [LogicalColumn<Self>] = &[
        LogicalColumn::uint64("assignment_row", ColumnRole::Key, |row| {
            row.assignment_row()
        }),
        LogicalColumn::utf8("patch_id", ColumnRole::Key, |row| row.patch_id().as_str()),
        LogicalColumn::optional_uint64("weight_numerator", ColumnRole::Value, |row| {
            row.weight().map(|weight| weight.numerator())
        }),
        LogicalColumn::optional_uint64("weight_denominator", ColumnRole::Value, |row| {
            row.weight().map(|weight| weight.denominator())
        }),
    ];
}

pub(crate) const CELL_PATCH_METADATA_KEYS: [&str; 11] = [
    "marklab.assignment_mode",
    "marklab.encoding_version",
    "marklab.expected_cells_artifact_id",
    "marklab.expected_patches_artifact_id",
    "marklab.footprint_artifact_id",
    "marklab.link_logical_digest",
    "marklab.owning_slide_id",
    "marklab.patch_context_artifact_id",
    "marklab.producer_artifact_id",
    "marklab.schema_id",
    "marklab.schema_version",
];

pub(crate) fn cell_patch_dependencies(link: &CellPatchLink) -> [ArtifactId; 5] {
    let mut dependencies = [
        link.expected_cells_artifact_id(),
        link.expected_patches_artifact_id(),
        link.patch_context_artifact_id(),
        link.patch_footprints_artifact_id(),
        link.producer_artifact_id(),
    ];
    dependencies.sort_unstable();
    dependencies
}

pub(crate) fn cell_patch_metadata(
    role: SpatialArtifactRole,
    encoding: SpatialPhysicalEncoding,
    link: &CellPatchLink,
) -> [(String, String); 11] {
    let values = [
        link.mode().wire_name().to_owned(),
        encoding_version(role, encoding).to_owned(),
        link.expected_cells_artifact_id().to_string(),
        link.expected_patches_artifact_id().to_string(),
        link.patch_footprints_artifact_id().to_string(),
        link.logical_digest().to_string(),
        link.owning_slide_id().as_str().to_owned(),
        link.patch_context_artifact_id().to_string(),
        link.producer_artifact_id().to_string(),
        schema_id(role).to_owned(),
        "1".to_owned(),
    ];
    std::array::from_fn(|index| {
        (
            CELL_PATCH_METADATA_KEYS[index].to_owned(),
            values[index].clone(),
        )
    })
}

pub(crate) fn validate_cell_patch_domain(link: &CellPatchLink) -> Result<(), ColumnarError> {
    let dependencies = cell_patch_dependencies(link);
    if dependencies.windows(2).any(|pair| pair[0] == pair[1]) {
        return binding_mismatch();
    }
    let mut edge_prefix = 0_u64;
    for (assignment_index, assignment) in link.assignments().iter().enumerate() {
        if !assignment
            .anchor_px()
            .iter()
            .all(|value| value.is_finite() && (*value != 0.0 || value.to_bits() == 0_f64.to_bits()))
            || assignment.edge_start() != edge_prefix
            || !valid_assignment_state(link.mode(), assignment.status(), assignment.edge_count())
        {
            return binding_mismatch();
        }
        let start = usize::try_from(edge_prefix).map_err(|_| ColumnarError::SizeOverflow)?;
        edge_prefix = edge_prefix
            .checked_add(assignment.edge_count())
            .ok_or(ColumnarError::SizeOverflow)?;
        let end = usize::try_from(edge_prefix).map_err(|_| ColumnarError::SizeOverflow)?;
        let edges = link
            .edges()
            .get(start..end)
            .ok_or(ColumnarError::ArtifactBindingMismatch)?;
        if edges
            .windows(2)
            .any(|pair| pair[0].patch_id() >= pair[1].patch_id())
            || edges
                .iter()
                .any(|edge| usize::try_from(edge.assignment_row()).ok() != Some(assignment_index))
        {
            return binding_mismatch();
        }
        match link.mode() {
            CellPatchAssignmentMode::ContainedShared => {
                if edges.iter().any(|edge| edge.weight().is_some()) {
                    return binding_mismatch();
                }
            }
            CellPatchAssignmentMode::DeclaredWeightedInterpolation => {
                validate_interpolation_group(edges)?;
            }
        }
    }
    if edge_prefix != u64::try_from(link.edge_count()).map_err(|_| ColumnarError::SizeOverflow)? {
        return binding_mismatch();
    }
    Ok(())
}

fn valid_assignment_state(
    mode: CellPatchAssignmentMode,
    status: CellPatchAssignmentStatus,
    edge_count: u64,
) -> bool {
    matches!(
        (mode, status, edge_count),
        (
            CellPatchAssignmentMode::ContainedShared,
            CellPatchAssignmentStatus::Assigned,
            1..
        ) | (
            CellPatchAssignmentMode::ContainedShared,
            CellPatchAssignmentStatus::OutsideSampledSupport,
            0,
        ) | (
            CellPatchAssignmentMode::DeclaredWeightedInterpolation,
            CellPatchAssignmentStatus::Assigned,
            1..=4,
        ) | (
            CellPatchAssignmentMode::DeclaredWeightedInterpolation,
            CellPatchAssignmentStatus::InterpolationUnavailable,
            0,
        )
    )
}

fn validate_interpolation_group(edges: &[crate::CellPatchEdge]) -> Result<(), ColumnarError> {
    if edges.is_empty() {
        return Ok(());
    }
    let first = edges[0]
        .weight()
        .ok_or(ColumnarError::ArtifactBindingMismatch)?;
    let denominator = first.denominator();
    let mut numerator_sum = 0_u64;
    let mut group_gcd = denominator;
    for edge in edges {
        let weight = edge
            .weight()
            .ok_or(ColumnarError::ArtifactBindingMismatch)?;
        if weight.numerator() == 0
            || weight.denominator() == 0
            || weight.denominator() != denominator
        {
            return binding_mismatch();
        }
        numerator_sum = numerator_sum
            .checked_add(weight.numerator())
            .ok_or(ColumnarError::SizeOverflow)?;
        group_gcd = greatest_common_divisor(group_gcd, weight.numerator());
    }
    if numerator_sum != denominator || group_gcd != 1 {
        return binding_mismatch();
    }
    Ok(())
}

fn binding_mismatch<T>() -> Result<T, ColumnarError> {
    Err(ColumnarError::ArtifactBindingMismatch)
}

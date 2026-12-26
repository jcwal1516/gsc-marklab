use std::io::{Read, Seek};

use arrow::{datatypes::Schema, record_batch::RecordBatch};
use marklab_parquet::{ParquetMetaData, RowGroupMetaData};
use marklab_project::{ArtifactRecord, TableColumnType, TableScalarType};

use crate::columnar::parquet::format::{SchemaElement, Type};

use crate::columnar::{
    enforce_decoded_budget, enforce_file_budget, enforce_retained_budget,
    logical::LogicalRow,
    multiscale::{
        MatrixPhysicalProfile, CELL_PATCH_METADATA_KEYS, MATRIX_METADATA_KEYS,
        PATCH_REGION_METADATA_KEYS,
    },
    ColumnarError, EmbeddingColumnarBudgets, ParquetFailure,
};
use crate::multiscale::physical::SpatialPhysicalEncoding;
use crate::{
    CellEmbeddingRowLinkEntry, CellPatchAssignment, CellPatchAssignmentMode, CellPatchEdge,
    EmbeddingStatus, PatchFootprint, PatchOverlapEdge, PatchRegionDeclaration,
};

use super::{
    columns,
    compact::CompactLimits,
    multiscale::{self, cell_patch, matrix, patch_region, profile::SpatialParquetProfile},
    physical::{
        decode_metadata, read_bytes_at, read_footer, validate_row_group_tree,
        validated_group_range, visit_row_groups, RawFooter,
    },
    preflight::footer_compact_limits_with_metadata,
    profile::{MAXIMUM_APPLICATION_METADATA_BYTES, MAXIMUM_ROWS, ROW_GROUP_ROWS},
    row_link,
};

mod entities;
pub(crate) use entities::*;

#[derive(Clone, Copy)]
pub(super) enum ReadProfile<'a> {
    RowLink(&'a [EmbeddingStatus]),
    Footprint,
    Overlap,
    Assignment,
    Edge(CellPatchAssignmentMode),
    PatchRegion,
    Matrix(MatrixPhysicalProfile, u32),
}

impl ReadProfile<'_> {
    fn keys(self) -> &'static [&'static str] {
        match self {
            Self::RowLink(_) => &crate::columnar::driver::ROW_LINK_METADATA_KEYS,
            Self::Footprint => &crate::columnar::multiscale::FOOTPRINT_METADATA_KEYS,
            Self::Overlap => &crate::columnar::multiscale::OVERLAP_METADATA_KEYS,
            Self::Assignment | Self::Edge(_) => &CELL_PATCH_METADATA_KEYS,
            Self::PatchRegion => &PATCH_REGION_METADATA_KEYS,
            Self::Matrix(_, _) => &MATRIX_METADATA_KEYS,
        }
    }

    pub(super) fn columns(self) -> usize {
        match self {
            Self::Overlap => 2,
            Self::Assignment => CellPatchAssignment::COLUMNS.len(),
            Self::Edge(_) => CellPatchEdge::COLUMNS.len(),
            Self::PatchRegion => PatchRegionDeclaration::COLUMNS.len(),
            _ => 3,
        }
    }

    fn limits(self, groups: usize) -> Result<CompactLimits, ColumnarError> {
        match self {
            Self::Assignment | Self::Edge(_) | Self::PatchRegion => {
                columns::footer_compact_limits(groups, self.columns(), self.keys().len())
            }
            Self::Matrix(_, _) => matrix::preflight::footer_compact_limits(groups),
            _ => footer_compact_limits_with_metadata(groups, self.keys().len()),
        }
    }

    fn validate_schema(self, schema: &[SchemaElement]) -> Result<(), ColumnarError> {
        match self {
            Self::RowLink(_) => columns::validate_schema::<CellEmbeddingRowLinkEntry>(
                schema,
                row_link::profile::ROOT_NAME,
            ),
            Self::Footprint => {
                multiscale::preflight::validate_schema(schema, SpatialParquetProfile::Footprint)
            }
            Self::Overlap => {
                multiscale::preflight::validate_schema(schema, SpatialParquetProfile::Overlap)
            }
            Self::Assignment => columns::validate_schema::<CellPatchAssignment>(
                schema,
                cell_patch::profile::ASSIGNMENT_ROOT,
            ),
            Self::Edge(_) => {
                columns::validate_schema::<CellPatchEdge>(schema, cell_patch::profile::EDGE_ROOT)
            }
            Self::PatchRegion => columns::validate_schema::<PatchRegionDeclaration>(
                schema,
                patch_region::profile::ROOT,
            ),
            Self::Matrix(profile, _) => matrix::preflight::validate_schema_profile(schema, profile),
        }
    }

    pub(super) fn schema(self) -> Result<Schema, ColumnarError> {
        Ok(match self {
            Self::RowLink(_) => row_link::profile::row_link_schema(),
            Self::Footprint => multiscale::profile::footprint_schema(),
            Self::Overlap => multiscale::profile::overlap_schema(),
            Self::Assignment => cell_patch::profile::assignment_schema(),
            Self::Edge(_) => cell_patch::profile::edge_schema(),
            Self::PatchRegion => patch_region::profile::schema(),
            Self::Matrix(profile, dimension) => {
                Schema::new(crate::columnar::multiscale::matrix_schema_fields(
                    profile,
                    dimension,
                    SpatialPhysicalEncoding::Parquet,
                )?)
            }
        })
    }

    fn column(self, index: usize) -> Result<(Type, Vec<&'static str>), ColumnarError> {
        let (kind, path) = match self {
            Self::RowLink(_) => columns::column_profile::<CellEmbeddingRowLinkEntry>(index)?,
            Self::Footprint => {
                multiscale::preflight::column_profile(SpatialParquetProfile::Footprint, index)?
            }
            Self::Overlap => {
                multiscale::preflight::column_profile(SpatialParquetProfile::Overlap, index)?
            }
            Self::Assignment => columns::column_profile::<CellPatchAssignment>(index)?,
            Self::Edge(_) => columns::column_profile::<CellPatchEdge>(index)?,
            Self::PatchRegion => columns::column_profile::<PatchRegionDeclaration>(index)?,
            Self::Matrix(profile, _) => {
                let (kind, path) = matrix::preflight::column_profile_for(profile, index)?;
                return Ok((kind, path.to_vec()));
            }
        };
        Ok((kind, vec![path]))
    }

    fn values(self, column: usize, rows: usize) -> Result<usize, ColumnarError> {
        match self {
            Self::Matrix(_, dimension) if column == 1 => rows
                .checked_mul(dimension as usize)
                .ok_or(ColumnarError::SizeOverflow),
            _ => Ok(rows),
        }
    }

    fn pages(
        self,
        bytes: &[u8],
        start: usize,
        end: usize,
        column: usize,
        group_start: usize,
        rows: usize,
    ) -> Result<usize, ColumnarError> {
        match self {
            Self::RowLink(statuses) => row_link::preflight::pages::validate_pages_profile(
                bytes,
                start,
                start,
                end,
                column,
                group_start,
                rows,
                None,
                Some(statuses),
            ),
            Self::Footprint => columns::validate_pages::<PatchFootprint>(
                bytes,
                start,
                start,
                end,
                column,
                group_start,
                rows,
                None,
                columns::no_presence,
            ),
            Self::Overlap => columns::validate_pages::<PatchOverlapEdge>(
                bytes,
                start,
                start,
                end,
                column,
                group_start,
                rows,
                None,
                columns::no_presence,
            ),
            Self::Assignment => columns::validate_pages::<CellPatchAssignment>(
                bytes,
                start,
                start,
                end,
                column,
                group_start,
                rows,
                None,
                columns::no_presence,
            ),
            Self::Edge(mode) => columns::validate_pages::<CellPatchEdge>(
                bytes,
                start,
                start,
                end,
                column,
                group_start,
                rows,
                None,
                |_| Some(mode == CellPatchAssignmentMode::DeclaredWeightedInterpolation),
            ),
            Self::PatchRegion => columns::validate_pages::<PatchRegionDeclaration>(
                bytes,
                start,
                start,
                end,
                column,
                group_start,
                rows,
                None,
                columns::no_presence,
            ),
            Self::Matrix(_, dimension) => matrix::preflight::validate_pages_profile(
                bytes,
                start,
                start,
                end,
                column,
                group_start,
                rows,
                dimension,
                None,
            ),
        }
    }
}

pub(super) struct PreparedRead {
    pub(super) metadata: ParquetMetaData,
    pub(super) retained_preflight_bytes: usize,
    pub(super) collection_bytes: usize,
}

pub(super) fn manifest_rows(record: &ArtifactRecord) -> Result<usize, ColumnarError> {
    let rows = usize::try_from(
        record
            .table()
            .ok_or(ColumnarError::ArtifactBindingMismatch)?
            .row_count(),
    )
    .map_err(|_| ColumnarError::SizeOverflow)?;
    if rows > MAXIMUM_ROWS {
        return Err(ColumnarError::ArtifactBindingMismatch);
    }
    Ok(rows)
}

pub(super) fn matrix_dimension(record: &ArtifactRecord) -> Result<u32, ColumnarError> {
    match record
        .table()
        .and_then(|table| table.columns().get(1))
        .map(|column| column.column_type())
    {
        Some(TableColumnType::FixedSizeList {
            element: TableScalarType::F32,
            length,
        }) if *length > 0 && *length <= 65_536 => Ok(*length),
        _ => Err(ColumnarError::ArtifactBindingMismatch),
    }
}

/// Profile validation finishes before any page is decoded.
pub(super) fn prepare<R: Read + Seek + ?Sized>(
    reader: &mut R,
    record: &ArtifactRecord,
    profile: ReadProfile<'_>,
    rows: usize,
    row_storage_bytes: usize,
    budgets: EmbeddingColumnarBudgets,
) -> Result<PreparedRead, ColumnarError> {
    let encoded = record.content().byte_len();
    enforce_file_budget(encoded, budgets)?;
    if rows > MAXIMUM_ROWS || manifest_rows(record)? != rows {
        return Err(ColumnarError::ArtifactBindingMismatch);
    }
    let groups = rows.div_ceil(ROW_GROUP_ROWS);
    let RawFooter {
        raw,
        footer_start,
        raw_retained,
        mut retained,
    } = read_footer(reader, encoded, || profile.limits(groups), budgets)?;
    if raw.version != 2
        || usize::try_from(raw.num_rows).ok() != Some(rows)
        || raw.row_groups.len() != groups
    {
        return Err(failure(ParquetFailure::InvalidRowCount));
    }
    profile.validate_schema(&raw.schema)?;
    let entries = raw
        .key_value_metadata
        .as_ref()
        .ok_or_else(|| failure(ParquetFailure::InvalidMetadata))?;
    if entries.len() != profile.keys().len() {
        return Err(failure(ParquetFailure::InvalidMetadata));
    }
    let mut metadata_bytes = 0_usize;
    for (entry, key) in entries.iter().zip(profile.keys()) {
        let value = entry
            .value
            .as_deref()
            .ok_or_else(|| failure(ParquetFailure::InvalidMetadata))?;
        if entry.key != *key || value.is_empty() {
            return Err(failure(ParquetFailure::InvalidMetadata));
        }
        metadata_bytes = metadata_bytes
            .checked_add(entry.key.len())
            .and_then(|n| n.checked_add(value.len()))
            .ok_or(ColumnarError::SizeOverflow)?;
    }
    if metadata_bytes > MAXIMUM_APPLICATION_METADATA_BYTES {
        return Err(failure(ParquetFailure::InvalidMetadata));
    }
    let mut decoded = 0_usize;
    validate_row_group_tree::<6, _, _>(
        footer_start,
        &raw,
        rows,
        profile.columns(),
        budgets,
        |column, rows, metadata| {
            let (kind, path) = profile.column(column)?;
            if metadata.type_ != kind
                || metadata.path_in_schema.iter().map(String::as_str).ne(path)
                || usize::try_from(metadata.num_values).ok() != Some(profile.values(column, rows)?)
            {
                return Err(failure(ParquetFailure::InvalidRowGroup));
            }
            Ok(())
        },
        |start, end, column, group_start, rows| {
            let length = end.checked_sub(start).ok_or(ColumnarError::SizeOverflow)?;
            let peak = raw_retained
                .checked_add(length)
                .ok_or(ColumnarError::SizeOverflow)?;
            retained = retained.max(peak);
            enforce_retained_budget(peak, budgets)?;
            // PLAIN payload bounds owned scalar/string buffers; offsets and validity need extra space.
            let column_decoded = length
                .checked_add(
                    rows.checked_add(1)
                        .and_then(|n| n.checked_mul(16))
                        .ok_or(ColumnarError::SizeOverflow)?,
                )
                .ok_or(ColumnarError::SizeOverflow)?;
            decoded = decoded
                .checked_add(column_decoded)
                .ok_or(ColumnarError::SizeOverflow)?;
            enforce_decoded_budget(
                u64::try_from(decoded).map_err(|_| ColumnarError::SizeOverflow)?,
                budgets,
            )?;
            let chunk = read_bytes_at(reader, start as u64, length)?;
            profile.pages(&chunk, start, end, column, group_start, rows)
        },
    )?;
    let metadata = decode_metadata(raw)?;
    let collection_bytes = rows
        .checked_mul(row_storage_bytes)
        .and_then(|n| n.checked_add(footer_start))
        .ok_or(ColumnarError::SizeOverflow)?;
    Ok(PreparedRead {
        metadata,
        retained_preflight_bytes: retained,
        collection_bytes,
    })
}

pub(super) fn match_metadata(
    metadata: &ParquetMetaData,
    expected: impl IntoIterator<Item = (String, String)>,
) -> Result<(), ColumnarError> {
    let actual = metadata
        .key_value_metadata()
        .ok_or_else(|| failure(ParquetFailure::InvalidMetadata))?;
    let mut expected = expected.into_iter();
    for entry in actual {
        let (key, value) = expected
            .next()
            .ok_or_else(|| failure(ParquetFailure::InvalidMetadata))?;
        if entry.key != key || entry.value.as_deref() != Some(value.as_str()) {
            return Err(failure(ParquetFailure::InvalidMetadata));
        }
    }
    if expected.next().is_some() {
        return Err(failure(ParquetFailure::InvalidMetadata));
    }
    Ok(())
}

pub(super) fn group_peak(group: &RowGroupMetaData) -> Result<usize, ColumnarError> {
    let (_, encoded) = validated_group_range(group, group.num_columns())?;
    let rows = usize::try_from(group.num_rows()).map_err(|_| ColumnarError::SizeOverflow)?;
    // Retain the encoded window and decoder buffers, plus Arrow values, offsets and validity.
    encoded
        .checked_mul(6)
        .and_then(|n| {
            rows.checked_add(1)
                .and_then(|rows| rows.checked_mul(group.num_columns()))
                .and_then(|nrows| nrows.checked_mul(32))
                .and_then(|arrays| n.checked_add(arrays))
        })
        .and_then(|n| rows.checked_mul(4).and_then(|levels| n.checked_add(levels)))
        .ok_or(ColumnarError::SizeOverflow)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn visit_groups<R: Read + Seek + ?Sized>(
    source: &mut R,
    metadata: &ParquetMetaData,
    schema: Schema,
    rows: usize,
    retained_preflight: usize,
    held: usize,
    budgets: EmbeddingColumnarBudgets,
    visit: impl FnMut(&RecordBatch, &mut usize) -> Result<(), ColumnarError>,
) -> Result<(), ColumnarError> {
    let maximum_group = metadata
        .row_groups()
        .iter()
        .try_fold(0_usize, |maximum, group| {
            Ok::<_, ColumnarError>(maximum.max(group_peak(group)?))
        })?;
    let required = metadata
        .memory_size()
        .checked_mul(2)
        .and_then(|n| n.checked_add(maximum_group))
        .and_then(|n| n.checked_add(held))
        .and_then(|n| n.checked_add(64 * 1024))
        .ok_or(ColumnarError::SizeOverflow)?;
    enforce_retained_budget(required.max(retained_preflight), budgets)?;
    let global = visit_row_groups(
        source,
        metadata,
        schema,
        |group, _| group_peak(group),
        budgets,
        visit,
    )?;
    if global != rows {
        return Err(failure(ParquetFailure::InvalidRowCount));
    }
    Ok(())
}

fn collect_rows<R: Read + Seek + ?Sized, T>(
    reader: &mut R,
    record: &ArtifactRecord,
    profile: ReadProfile<'_>,
    rows: usize,
    budgets: EmbeddingColumnarBudgets,
    mut collect: impl FnMut(&RecordBatch, &mut usize, &mut Vec<T>) -> Result<(), ColumnarError>,
) -> Result<(PreparedRead, Vec<T>), ColumnarError> {
    let prepared = prepare(reader, record, profile, rows, size_of::<T>(), budgets)?;
    collection_budget(&prepared, budgets)?;
    let mut values = crate::columnar::read_context::try_capacity(rows)?;
    visit_groups(
        reader,
        &prepared.metadata,
        profile.schema()?,
        rows,
        prepared.retained_preflight_bytes,
        prepared.collection_bytes,
        budgets,
        |batch, index| collect(batch, index, &mut values),
    )?;
    if values.len() != rows {
        return Err(failure(ParquetFailure::InvalidRowCount));
    }
    Ok((prepared, values))
}

fn collection_budget(
    prepared: &PreparedRead,
    budgets: EmbeddingColumnarBudgets,
) -> Result<(), ColumnarError> {
    let group = prepared
        .metadata
        .row_groups()
        .iter()
        .try_fold(0_usize, |maximum, group| {
            Ok::<_, ColumnarError>(maximum.max(group_peak(group)?))
        })?;
    let required = prepared
        .metadata
        .memory_size()
        .checked_mul(2)
        .and_then(|n| n.checked_add(group))
        .and_then(|n| n.checked_add(prepared.collection_bytes))
        .and_then(|n| n.checked_add(64 * 1024))
        .ok_or(ColumnarError::SizeOverflow)?;
    enforce_retained_budget(required.max(prepared.retained_preflight_bytes), budgets)
}

pub(super) fn failure(reason: ParquetFailure) -> ColumnarError {
    ColumnarError::Parquet { reason }
}

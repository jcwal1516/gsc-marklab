use std::io::{Cursor, Read, Seek, SeekFrom};

use arrow::array::Array;
use marklab_project::{ArtifactRecord, LocalArtifactStore, VerifiedReaderError};

use crate::{
    CellPatchAssignment, CellPatchAssignmentMode, CellPatchAssignmentStatus, CellPatchEdge,
    CellPatchLink, VerifiedCellPatchAssignmentArtifact, VerifiedCellPatchEdgeArtifact,
    VerifiedCellPatchInputArtifactGraph,
};

use super::{
    super::{string_column, u64_column},
    preflight::{
        parquet_failure, prepare_reader, CellPatchAssignmentParquetPreflight,
        CellPatchEdgeParquetPreflight, CommonParquetPreflight,
    },
    profile::{expected_schema, CellPatchParquetProfile},
};
use crate::{
    columnar::{
        admission::validate_identity,
        logical::{decoded_bytes, validate_stock_columns, visit_stock_batch, LogicalRow, StockRow},
        multiscale::{cell_patch_dependencies, enforce_file_budget},
        parquet::columns::{
            canonical_group, decode_row_groups, decode_stock_groups, row_group_peak, GroupPeak,
        },
        ColumnarError, EmbeddingColumnarBudgets, ParquetFailure,
    },
    multiscale::physical::{record_matches_encoding, SpatialPhysicalEncoding},
};

/// Fully decode and validate borrowed canonical cell-patch assignment Parquet bytes.
pub fn validate_cell_patch_assignment_table_parquet_bytes(
    bytes: &[u8],
    record: &ArtifactRecord,
    link: &CellPatchLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<CellPatchAssignmentParquetPreflight, ColumnarError> {
    validate_borrowed(
        bytes,
        record,
        CellPatchParquetProfile::Assignment,
        link,
        budgets,
        CellPatchAssignmentParquetPreflight::from_common,
    )
}

/// Fully decode and validate borrowed canonical cell-patch edge Parquet bytes.
pub fn validate_cell_patch_edge_table_parquet_bytes(
    bytes: &[u8],
    record: &ArtifactRecord,
    link: &CellPatchLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<CellPatchEdgeParquetPreflight, ColumnarError> {
    validate_borrowed(
        bytes,
        record,
        CellPatchParquetProfile::Edge,
        link,
        budgets,
        CellPatchEdgeParquetPreflight::from_common,
    )
}

/// Fully decode one managed cell-patch assignment Parquet artifact in one integrity envelope.
pub fn validate_cell_patch_assignment_table_parquet_from_store(
    store: &LocalArtifactStore,
    record: &ArtifactRecord,
    link: &CellPatchLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<CellPatchAssignmentParquetPreflight, VerifiedReaderError<ColumnarError>> {
    store.with_verified_reader(record, |reader| {
        validate_managed(
            reader,
            record,
            CellPatchParquetProfile::Assignment,
            link,
            budgets,
            CellPatchAssignmentParquetPreflight::from_common,
        )
    })
}

/// Fully decode one managed cell-patch edge Parquet artifact in one integrity envelope.
pub fn validate_cell_patch_edge_table_parquet_from_store(
    store: &LocalArtifactStore,
    record: &ArtifactRecord,
    link: &CellPatchLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<CellPatchEdgeParquetPreflight, VerifiedReaderError<ColumnarError>> {
    store.with_verified_reader(record, |reader| {
        validate_managed(
            reader,
            record,
            CellPatchParquetProfile::Edge,
            link,
            budgets,
            CellPatchEdgeParquetPreflight::from_common,
        )
    })
}

/// Verify borrowed assignment Parquet bytes and mint a graph-bound runtime receipt.
pub fn verify_cell_patch_assignment_table_parquet_bytes(
    bytes: &[u8],
    record: &ArtifactRecord,
    link: &CellPatchLink,
    graph: VerifiedCellPatchInputArtifactGraph,
    budgets: EmbeddingColumnarBudgets,
) -> Result<VerifiedCellPatchAssignmentArtifact, ColumnarError> {
    let context = crate::CellPatchVerifyContext { link, graph };
    crate::columnar::verify::<crate::Parquet, crate::CellPatchAssignmentEntity>(
        Cursor::new(bytes),
        record,
        &context,
        budgets,
    )
}

/// Verify a managed assignment Parquet artifact and mint a graph-bound runtime receipt.
pub fn verify_cell_patch_assignment_table_parquet_from_store(
    store: &LocalArtifactStore,
    record: &ArtifactRecord,
    link: &CellPatchLink,
    graph: VerifiedCellPatchInputArtifactGraph,
    budgets: EmbeddingColumnarBudgets,
) -> Result<VerifiedCellPatchAssignmentArtifact, VerifiedReaderError<ColumnarError>> {
    let context = crate::CellPatchVerifyContext { link, graph };
    crate::columnar::with_verified_columnar_reader(store, record, budgets, |reader| {
        reader.verify::<crate::Parquet, crate::CellPatchAssignmentEntity>(&context)
    })
}

/// Verify borrowed edge Parquet bytes and mint a graph-bound runtime receipt.
pub fn verify_cell_patch_edge_table_parquet_bytes(
    bytes: &[u8],
    record: &ArtifactRecord,
    link: &CellPatchLink,
    graph: VerifiedCellPatchInputArtifactGraph,
    budgets: EmbeddingColumnarBudgets,
) -> Result<VerifiedCellPatchEdgeArtifact, ColumnarError> {
    let context = crate::CellPatchVerifyContext { link, graph };
    crate::columnar::verify::<crate::Parquet, crate::CellPatchEdgeEntity>(
        Cursor::new(bytes),
        record,
        &context,
        budgets,
    )
}

/// Verify a managed edge Parquet artifact and mint a graph-bound runtime receipt.
pub fn verify_cell_patch_edge_table_parquet_from_store(
    store: &LocalArtifactStore,
    record: &ArtifactRecord,
    link: &CellPatchLink,
    graph: VerifiedCellPatchInputArtifactGraph,
    budgets: EmbeddingColumnarBudgets,
) -> Result<VerifiedCellPatchEdgeArtifact, VerifiedReaderError<ColumnarError>> {
    let context = crate::CellPatchVerifyContext { link, graph };
    crate::columnar::with_verified_columnar_reader(store, record, budgets, |reader| {
        reader.verify::<crate::Parquet, crate::CellPatchEdgeEntity>(&context)
    })
}

fn validate_borrowed<T>(
    bytes: &[u8],
    record: &ArtifactRecord,
    profile: CellPatchParquetProfile,
    link: &CellPatchLink,
    budgets: EmbeddingColumnarBudgets,
    summarize: fn(&CommonParquetPreflight) -> T,
) -> Result<T, ColumnarError> {
    let encoded_len = u64::try_from(bytes.len()).map_err(|_| ColumnarError::SizeOverflow)?;
    enforce_file_budget(encoded_len, budgets)?;
    validate_record(record, encoded_len, profile, link)?;
    let mut source = Cursor::new(bytes);
    let prepared = prepare_reader(
        &mut source,
        encoded_len,
        marklab_project::ContentDigest::from_bytes(bytes),
        profile,
        link,
        budgets,
    )?;
    validate_identity(prepared.content_digest, prepared.encoded_byte_len, record)?;
    let summary = summarize(&prepared);
    decode_parquet(&mut source, profile, link, prepared, budgets)?;
    Ok(summary)
}

fn validate_managed<R: Read + Seek + ?Sized, T>(
    reader: &mut R,
    record: &ArtifactRecord,
    profile: CellPatchParquetProfile,
    link: &CellPatchLink,
    budgets: EmbeddingColumnarBudgets,
    summarize: fn(&CommonParquetPreflight) -> T,
) -> Result<T, ColumnarError> {
    let encoded_len = reader
        .seek(SeekFrom::End(0))
        .map_err(|_| parquet_failure(ParquetFailure::ArtifactRead))?;
    enforce_file_budget(encoded_len, budgets)?;
    validate_record(record, encoded_len, profile, link)?;
    let prepared = prepare_reader(
        reader,
        encoded_len,
        record.content().digest(),
        profile,
        link,
        budgets,
    )?;
    validate_identity(prepared.content_digest, prepared.encoded_byte_len, record)?;
    let summary = summarize(&prepared);
    decode_parquet(reader, profile, link, prepared, budgets)?;
    Ok(summary)
}

fn decode_parquet<R: Read + Seek + ?Sized>(
    source: &mut R,
    profile: CellPatchParquetProfile,
    link: &CellPatchLink,
    prepared: CommonParquetPreflight,
    budgets: EmbeddingColumnarBudgets,
) -> Result<(), ColumnarError> {
    let schema = expected_schema(profile);
    match profile {
        CellPatchParquetProfile::Assignment => {
            let canonical = link.assignments();
            decode_stock_groups(
                source,
                canonical,
                schema,
                prepared.metadata,
                prepared.retained_preflight_bytes,
                GroupPeak::CanonicalDecoded,
                budgets,
                |index, row| {
                    parse_assignment(row)?;
                    let expected = canonical
                        .get(index)
                        .ok_or_else(|| parquet_failure(ParquetFailure::InvalidRowCount))?;
                    if !row.matches(expected) {
                        return Err(parquet_failure(ParquetFailure::InvalidCanonicalRows));
                    }
                    Ok(())
                },
            )
        }
        CellPatchParquetProfile::Edge => decode_row_groups(
            source,
            schema,
            prepared.metadata,
            prepared.retained_preflight_bytes,
            link.edge_count(),
            |group, group_start| {
                row_group_peak(group, CellPatchEdge::COLUMNS.len(), |rows, _| {
                    decoded_bytes(canonical_group(link.edges(), group_start, rows)?)
                })
            },
            budgets,
            |batch, global_row| validate_edge_batch(batch, link, global_row),
        ),
    }
}

pub(in crate::columnar::parquet) fn visit_assignment_batch(
    batch: &arrow::record_batch::RecordBatch,
    global_row: &mut usize,
    mut visit: impl FnMut(
        usize,
        &str,
        CellPatchAssignmentStatus,
        [f64; 2],
        u64,
        u64,
    ) -> Result<(), ColumnarError>,
) -> Result<(), ColumnarError> {
    let stock_decode = parquet_failure(ParquetFailure::StockDecode);
    visit_stock_batch::<CellPatchAssignment>(batch, stock_decode, global_row, |index, row| {
        let (id, status, anchor, start, count) = parse_assignment(row)?;
        visit(index, id, status, anchor, start, count)
    })
}

/// Cell ID, status, anchor, edge start and edge count of one decoded assignment.
type ParsedAssignment<'a> = (&'a str, CellPatchAssignmentStatus, [f64; 2], u64, u64);

/// Parse one decoded assignment: finite anchors without negative zero and a known status.
fn parse_assignment<'a>(
    row: &StockRow<'a, CellPatchAssignment>,
) -> Result<ParsedAssignment<'a>, ColumnarError> {
    let stock_decode = || parquet_failure(ParquetFailure::StockDecode);
    let anchor = [
        f64::from_bits(row.unsigned(2).ok_or_else(stock_decode)?),
        f64::from_bits(row.unsigned(3).ok_or_else(stock_decode)?),
    ];
    if anchor
        .iter()
        .any(|value| !value.is_finite() || (*value == 0.0 && value.to_bits() != 0))
    {
        return Err(parquet_failure(ParquetFailure::InvalidCanonicalRows));
    }
    let status = match row.text(1).ok_or_else(stock_decode)? {
        "assigned" => CellPatchAssignmentStatus::Assigned,
        "outside_sampled_support" => CellPatchAssignmentStatus::OutsideSampledSupport,
        "interpolation_unavailable" => CellPatchAssignmentStatus::InterpolationUnavailable,
        _ => return Err(parquet_failure(ParquetFailure::InvalidCanonicalRows)),
    };
    Ok((
        row.text(0).ok_or_else(stock_decode)?,
        status,
        anchor,
        row.unsigned(4).ok_or_else(stock_decode)?,
        row.unsigned(5).ok_or_else(stock_decode)?,
    ))
}

fn validate_edge_batch(
    batch: &arrow::record_batch::RecordBatch,
    link: &CellPatchLink,
    global_row: &mut usize,
) -> Result<(), ColumnarError> {
    visit_edge_batch(
        batch,
        link.mode(),
        global_row,
        |index, assignment, patch, numerator, denominator| {
            let row = link
                .edges()
                .get(index)
                .ok_or_else(|| parquet_failure(ParquetFailure::InvalidRowCount))?;
            if assignment != row.assignment_row()
                || patch != row.patch_id().as_str()
                || numerator != row.weight().map(|weight| weight.numerator())
                || denominator != row.weight().map(|weight| weight.denominator())
            {
                return Err(parquet_failure(ParquetFailure::InvalidCanonicalRows));
            }
            Ok(())
        },
    )
}

pub(in crate::columnar::parquet) fn visit_edge_batch(
    batch: &arrow::record_batch::RecordBatch,
    mode: CellPatchAssignmentMode,
    global_row: &mut usize,
    mut visit: impl FnMut(usize, u64, &str, Option<u64>, Option<u64>) -> Result<(), ColumnarError>,
) -> Result<(), ColumnarError> {
    validate_stock_columns(
        batch,
        CellPatchEdge::COLUMNS.len(),
        parquet_failure(ParquetFailure::StockDecode),
    )?;
    let assignment_rows = u64_column(batch, 0)?;
    let patches = string_column(batch, 1)?;
    let numerators = u64_column(batch, 2)?;
    let denominators = u64_column(batch, 3)?;
    if assignment_rows.null_count() != 0 || patches.null_count() != 0 {
        return Err(parquet_failure(ParquetFailure::StockDecode));
    }
    let expected_nulls = match mode {
        CellPatchAssignmentMode::ContainedShared => batch.num_rows(),
        CellPatchAssignmentMode::DeclaredWeightedInterpolation => 0,
    };
    if numerators.null_count() != expected_nulls || denominators.null_count() != expected_nulls {
        return Err(parquet_failure(ParquetFailure::StockDecode));
    }
    for local in 0..batch.num_rows() {
        let numerator = (!numerators.is_null(local)).then(|| numerators.value(local));
        let denominator = (!denominators.is_null(local)).then(|| denominators.value(local));
        if let (Some(numerator), Some(denominator)) = (numerator, denominator) {
            if numerator == 0 || denominator == 0 || numerator > denominator {
                return Err(parquet_failure(ParquetFailure::InvalidCanonicalRows));
            }
        }
        visit(
            *global_row,
            assignment_rows.value(local),
            patches.value(local),
            numerator,
            denominator,
        )?;
        *global_row = global_row
            .checked_add(1)
            .ok_or(ColumnarError::SizeOverflow)?;
    }
    Ok(())
}

pub(in crate::columnar::parquet) fn validate_record(
    record: &ArtifactRecord,
    encoded_len: u64,
    profile: CellPatchParquetProfile,
    link: &CellPatchLink,
) -> Result<(), ColumnarError> {
    let row_count =
        u64::try_from(profile.row_count(link)).map_err(|_| ColumnarError::SizeOverflow)?;
    if !record_matches_encoding(
        record,
        profile.role(),
        SpatialPhysicalEncoding::Parquet,
        row_count,
    ) || record.dependencies() != cell_patch_dependencies(link)
        || record.content().byte_len() != encoded_len
    {
        return Err(ColumnarError::ArtifactBindingMismatch);
    }
    Ok(())
}

pub(crate) fn verify_cell_patch_assignment_table_parquet_reader<R: Read + Seek + ?Sized>(
    reader: &mut R,
    record: &ArtifactRecord,
    context: &crate::CellPatchVerifyContext<'_>,
    budgets: EmbeddingColumnarBudgets,
) -> Result<VerifiedCellPatchAssignmentArtifact, ColumnarError> {
    validate_managed(
        reader,
        record,
        CellPatchParquetProfile::Assignment,
        context.link,
        budgets,
        |_| (),
    )?;
    VerifiedCellPatchAssignmentArtifact::new(record.id(), context.link, context.graph)
}

pub(crate) fn verify_cell_patch_edge_table_parquet_reader<R: Read + Seek + ?Sized>(
    reader: &mut R,
    record: &ArtifactRecord,
    context: &crate::CellPatchVerifyContext<'_>,
    budgets: EmbeddingColumnarBudgets,
) -> Result<VerifiedCellPatchEdgeArtifact, ColumnarError> {
    validate_managed(
        reader,
        record,
        CellPatchParquetProfile::Edge,
        context.link,
        budgets,
        |_| (),
    )?;
    VerifiedCellPatchEdgeArtifact::new(record.id(), context.link, context.graph)
}

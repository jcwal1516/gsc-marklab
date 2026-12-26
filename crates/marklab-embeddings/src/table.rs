use std::fmt;

use marklab_data::CellId;
use marklab_project::{ArtifactId, ContentDigest};

use crate::{digest::canonical_positive_zero, EmbeddingError, ExpectedCellSet};

mod scan;
pub use scan::CellEmbeddingBlock;
pub(crate) use scan::EmbeddingQcAccumulator;

const LOGICAL_DIGEST_DOMAIN: &[u8] = b"marklab-cell-embedding-logical-v1";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EmbeddingStatus {
    Present,
    MissingVector,
    ExtractionFailed,
    QcRejected,
}

impl EmbeddingStatus {
    pub(crate) fn wire_name(self) -> &'static str {
        match self {
            Self::Present => "present",
            Self::MissingVector => "missing_vector",
            Self::ExtractionFailed => "extraction_failed",
            Self::QcRejected => "qc_rejected",
        }
    }

    pub(crate) fn from_wire_name(name: &str) -> Option<Self> {
        [
            Self::Present,
            Self::MissingVector,
            Self::ExtractionFailed,
            Self::QcRejected,
        ]
        .into_iter()
        .find(|status| status.wire_name() == name)
    }

    pub(crate) fn has_source_vector(self) -> bool {
        matches!(self, Self::Present | Self::QcRejected)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CellEmbeddingRow {
    cell_id: CellId,
    status: EmbeddingStatus,
    vector: Option<Vec<f32>>,
}

impl CellEmbeddingRow {
    pub fn present(cell_id: CellId, vector: Vec<f32>) -> Self {
        Self {
            cell_id,
            status: EmbeddingStatus::Present,
            vector: Some(vector),
        }
    }

    /// Construct an explicitly non-present row without a usable vector.
    pub fn non_present(cell_id: CellId, status: EmbeddingStatus) -> Result<Self, EmbeddingError> {
        if status == EmbeddingStatus::Present {
            return Err(EmbeddingError::StatusVectorMismatch);
        }
        Ok(Self {
            cell_id,
            status,
            vector: None,
        })
    }
}

/// Borrowed status-aware view that never exposes private filler components.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CellEmbeddingView<'a> {
    cell_id: &'a CellId,
    status: EmbeddingStatus,
    vector: Option<&'a [f32]>,
}

impl<'a> CellEmbeddingView<'a> {
    pub fn cell_id(self) -> &'a CellId {
        self.cell_id
    }

    pub fn status(self) -> EmbeddingStatus {
        self.status
    }

    /// Present vector, or `None` for every non-present state.
    pub fn vector(self) -> Option<&'a [f32]> {
        self.vector
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EmbeddingQcSummary {
    row_count: u64,
    present_count: u64,
    missing_vector_count: u64,
    extraction_failed_count: u64,
    qc_rejected_count: u64,
    all_zero_present_count: u64,
    dimension: u32,
    logical_digest: ContentDigest,
}

impl EmbeddingQcSummary {
    pub fn row_count(self) -> u64 {
        self.row_count
    }

    pub fn present_count(self) -> u64 {
        self.present_count
    }

    pub fn missing_vector_count(self) -> u64 {
        self.missing_vector_count
    }

    pub fn extraction_failed_count(self) -> u64 {
        self.extraction_failed_count
    }

    pub fn qc_rejected_count(self) -> u64 {
        self.qc_rejected_count
    }

    pub fn all_zero_present_count(self) -> u64 {
        self.all_zero_present_count
    }

    pub fn dimension(self) -> u32 {
        self.dimension
    }

    pub fn logical_digest(self) -> ContentDigest {
        self.logical_digest
    }
}

#[derive(Clone, PartialEq)]
pub struct CellEmbeddingTable {
    cells: Box<[CellId]>,
    statuses: Box<[EmbeddingStatus]>,
    values: Vec<f32>,
    dimension: u32,
    qc_summary: EmbeddingQcSummary,
    expected_cells_artifact_id: ArtifactId,
    provenance_artifact_id: ArtifactId,
    row_link_digest: ContentDigest,
}

impl fmt::Debug for CellEmbeddingTable {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CellEmbeddingTable")
            .field("row_count", &self.cells.len())
            .field("dimension", &self.dimension)
            .field("qc_summary", &self.qc_summary)
            .field(
                "expected_cells_artifact_id",
                &self.expected_cells_artifact_id,
            )
            .field("provenance_artifact_id", &self.provenance_artifact_id)
            .field("row_link_digest", &self.row_link_digest)
            .finish()
    }
}

impl CellEmbeddingTable {
    pub fn from_rows(
        dimension: u32,
        expected: &ExpectedCellSet,
        expected_cells_artifact_id: ArtifactId,
        provenance_artifact_id: ArtifactId,
        row_link_digest: ContentDigest,
        rows: Vec<CellEmbeddingRow>,
        maximum_retained_bytes: usize,
    ) -> Result<Self, EmbeddingError> {
        if dimension == 0 {
            return Err(EmbeddingError::ZeroDimension);
        }
        if rows.len() != expected.cells().len()
            || rows
                .iter()
                .zip(expected.cells())
                .any(|(row, cell)| &row.cell_id != cell)
        {
            return Err(EmbeddingError::RowSetMismatch);
        }
        let dimension_usize =
            usize::try_from(dimension).map_err(|_| EmbeddingError::SizeOverflow)?;
        let component_count = rows
            .len()
            .checked_mul(dimension_usize)
            .ok_or(EmbeddingError::SizeOverflow)?;
        let value_bytes =
            check_table_budget(expected.cells(), component_count, maximum_retained_bytes)?;
        let mut values = Vec::new();
        values.try_reserve_exact(component_count).map_err(|_| {
            EmbeddingError::AllocationFailed {
                requested: value_bytes,
            }
        })?;
        let mut statuses = reserve_statuses(rows.len())?;
        let mut accumulator = EmbeddingQcAccumulator::new(
            expected_cells_artifact_id,
            provenance_artifact_id,
            row_link_digest,
            dimension,
            expected.cells().len(),
        )?;
        for (row_index, row) in rows.into_iter().enumerate() {
            let CellEmbeddingRow {
                cell_id,
                status,
                vector,
            } = row;
            statuses.push(status);
            match (status, vector) {
                (EmbeddingStatus::Present, Some(vector)) => {
                    if vector.len() != dimension_usize {
                        return Err(EmbeddingError::DimensionMismatch {
                            expected: dimension_usize,
                            observed: vector.len(),
                        });
                    }
                    let start = values.len();
                    for (column, value) in vector.into_iter().enumerate() {
                        if !value.is_finite() {
                            return Err(EmbeddingError::NonFiniteComponent {
                                row: row_index,
                                column,
                            });
                        }
                        let value = canonical_positive_zero(value);
                        values.push(value);
                    }
                    accumulator.push(&cell_id, status, Some(&values[start..]))?;
                }
                (
                    EmbeddingStatus::MissingVector
                    | EmbeddingStatus::ExtractionFailed
                    | EmbeddingStatus::QcRejected,
                    None,
                ) => {
                    values.resize(values.len() + dimension_usize, 0.0);
                    accumulator.push(&cell_id, status, None)?;
                }
                _ => return Err(EmbeddingError::StatusVectorMismatch),
            }
        }
        let qc_summary = accumulator.finish()?;
        Ok(Self {
            cells: clone_cells(expected.cells())?,
            statuses: statuses.into_boxed_slice(),
            values,
            dimension,
            qc_summary,
            expected_cells_artifact_id,
            provenance_artifact_id,
            row_link_digest,
        })
    }

    /// Validate one row-major contiguous matrix whose every expected row is present.
    ///
    /// Values are consumed without constructing per-row vectors. Every component must
    /// be finite; signed zero is canonicalized to positive zero.
    pub fn from_present_values(
        dimension: u32,
        expected: &ExpectedCellSet,
        expected_cells_artifact_id: ArtifactId,
        provenance_artifact_id: ArtifactId,
        row_link_digest: ContentDigest,
        values: Vec<f32>,
        maximum_retained_bytes: usize,
    ) -> Result<Self, EmbeddingError> {
        Self::from_physical_values(
            dimension,
            expected,
            expected_cells_artifact_id,
            provenance_artifact_id,
            row_link_digest,
            None,
            values,
            maximum_retained_bytes,
        )
    }

    // Columnar readers supply the stored statuses. An all-present matrix can defer
    // allocating its status vector until every component has passed validation.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_physical_values(
        dimension: u32,
        expected: &ExpectedCellSet,
        expected_cells_artifact_id: ArtifactId,
        provenance_artifact_id: ArtifactId,
        row_link_digest: ContentDigest,
        statuses: Option<Vec<EmbeddingStatus>>,
        mut values: Vec<f32>,
        maximum_retained_bytes: usize,
    ) -> Result<Self, EmbeddingError> {
        if dimension == 0 {
            return Err(EmbeddingError::ZeroDimension);
        }
        let cells = expected.cells();
        if statuses
            .as_ref()
            .is_some_and(|rows| rows.len() != cells.len())
        {
            return Err(EmbeddingError::RowSetMismatch);
        }
        let dimension_usize =
            usize::try_from(dimension).map_err(|_| EmbeddingError::SizeOverflow)?;
        let component_count = cells
            .len()
            .checked_mul(dimension_usize)
            .ok_or(EmbeddingError::SizeOverflow)?;
        if values.len() != component_count {
            return Err(EmbeddingError::DimensionMismatch {
                expected: component_count,
                observed: values.len(),
            });
        }
        check_table_budget(cells, component_count, maximum_retained_bytes)?;

        let mut accumulator = EmbeddingQcAccumulator::new(
            expected_cells_artifact_id,
            provenance_artifact_id,
            row_link_digest,
            dimension,
            cells.len(),
        )?;
        for (row, (cell_id, vector)) in cells
            .iter()
            .zip(values.chunks_exact_mut(dimension_usize))
            .enumerate()
        {
            let status = statuses
                .as_ref()
                .map_or(EmbeddingStatus::Present, |rows| rows[row]);
            for (column, value) in vector.iter_mut().enumerate() {
                if !value.is_finite() {
                    return Err(EmbeddingError::NonFiniteComponent { row, column });
                }
                if status == EmbeddingStatus::Present {
                    *value = canonical_positive_zero(*value);
                } else if value.to_bits() != 0 {
                    return Err(EmbeddingError::StatusVectorMismatch);
                }
            }
            accumulator.push(
                cell_id,
                status,
                (status == EmbeddingStatus::Present).then_some(&*vector),
            )?;
        }
        let statuses = match statuses {
            Some(statuses) => statuses,
            None => {
                let mut statuses = reserve_statuses(cells.len())?;
                statuses.resize(cells.len(), EmbeddingStatus::Present);
                statuses
            }
        };
        let qc_summary = accumulator.finish()?;
        Ok(Self {
            cells: clone_cells(cells)?,
            statuses: statuses.into_boxed_slice(),
            values,
            dimension,
            qc_summary,
            expected_cells_artifact_id,
            provenance_artifact_id,
            row_link_digest,
        })
    }

    pub fn row_count(&self) -> usize {
        self.cells.len()
    }

    pub fn cell_ids(&self) -> &[CellId] {
        &self.cells
    }

    pub fn dimension(&self) -> u32 {
        self.dimension
    }

    /// Status-aware row view that hides every non-present filler.
    pub fn row(&self, index: usize) -> Result<CellEmbeddingView<'_>, EmbeddingError> {
        let cell_id = self
            .cells
            .get(index)
            .ok_or(EmbeddingError::RowOutOfBounds {
                index,
                row_count: self.cells.len(),
            })?;
        let status = self.statuses[index];
        let vector = if status == EmbeddingStatus::Present {
            let dimension = self.dimension as usize;
            let start = index * dimension;
            Some(&self.values[start..start + dimension])
        } else {
            None
        };
        Ok(CellEmbeddingView {
            cell_id,
            status,
            vector,
        })
    }

    pub fn qc_summary(&self) -> EmbeddingQcSummary {
        self.qc_summary
    }

    #[cfg(feature = "parquet")]
    pub(crate) fn matches_physical_bindings(
        &self,
        expected_cells_artifact_id: ArtifactId,
        provenance_artifact_id: ArtifactId,
        row_link_digest: ContentDigest,
    ) -> bool {
        self.expected_cells_artifact_id == expected_cells_artifact_id
            && self.provenance_artifact_id == provenance_artifact_id
            && self.row_link_digest == row_link_digest
    }
}

fn check_table_budget(
    cells: &[CellId],
    component_count: usize,
    maximum_retained_bytes: usize,
) -> Result<usize, EmbeddingError> {
    let value_bytes = component_count
        .checked_mul(size_of::<f32>())
        .ok_or(EmbeddingError::SizeOverflow)?;
    let row_overhead = cells
        .len()
        .checked_mul(size_of::<CellId>() + size_of::<EmbeddingStatus>())
        .ok_or(EmbeddingError::SizeOverflow)?;
    let identifier_bytes = cells.iter().try_fold(0_usize, |total, cell| {
        total
            .checked_add(cell.as_str().len())
            .ok_or(EmbeddingError::SizeOverflow)
    })?;
    let required = value_bytes
        .checked_add(row_overhead)
        .and_then(|value| value.checked_add(identifier_bytes))
        .ok_or(EmbeddingError::SizeOverflow)?;
    if required > maximum_retained_bytes {
        return Err(EmbeddingError::RetainedByteBudgetExceeded {
            required,
            maximum: maximum_retained_bytes,
        });
    }
    Ok(value_bytes)
}

fn reserve_statuses(rows: usize) -> Result<Vec<EmbeddingStatus>, EmbeddingError> {
    let mut statuses = Vec::new();
    statuses
        .try_reserve_exact(rows)
        .map_err(|_| EmbeddingError::AllocationFailed {
            requested: rows.saturating_mul(size_of::<EmbeddingStatus>()),
        })?;
    Ok(statuses)
}

fn clone_cells(cells: &[CellId]) -> Result<Box<[CellId]>, EmbeddingError> {
    let requested = cells
        .len()
        .checked_mul(size_of::<CellId>())
        .ok_or(EmbeddingError::SizeOverflow)?;
    let mut cloned = Vec::new();
    cloned
        .try_reserve_exact(cells.len())
        .map_err(|_| EmbeddingError::AllocationFailed { requested })?;
    cloned.extend(cells.iter().cloned());
    Ok(cloned.into_boxed_slice())
}

use marklab_embeddings::{CellEmbeddingArtifact, CellEmbeddingTable, EmbeddingQcSummary};
use marklab_project::{ArtifactId, ContentDigest, MarklabProject};
use thiserror::Error;

use crate::{
    cell_embedding_cross_covariance::{bound_scalar_energy, ScalarEmbeddingLimits},
    scalar_mark::{
        validate_nucleus_area_um2_provenance, BinaryMarkDeclaration, DeclaredScalarIdentity,
        DeclaredScalarInputError, DeclaredScalarPatternInput, NucleusAreaUm2MarkDeclaration,
        ProbabilityMarkDeclaration,
    },
};

const NUCLEUS_AREA_VALUES_DIGEST_DOMAIN: &[u8] =
    b"marklab-declared-nucleus-area-um2-cell-embedding-values-v1";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DeclaredNucleusAreaCellEmbeddingCrossCovarianceStatus {
    Available,
    InsufficientPresentRows,
    NoNucleusAreaVariation,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DeclaredNucleusAreaCellEmbeddingCrossCovarianceEnergy {
    status: DeclaredNucleusAreaCellEmbeddingCrossCovarianceStatus,
    present_row_count: u64,
    present_nucleus_area_mean_um2: Option<f64>,
    dimension: u32,
    cross_covariance_energy: Option<f64>,
    scalar_identity: DeclaredScalarIdentity,
    binary_mark: BinaryMarkDeclaration,
    probability_mark: Option<ProbabilityMarkDeclaration>,
    nucleus_area_mark: NucleusAreaUm2MarkDeclaration,
    nucleus_area_values_logical_digest: ContentDigest,
    embedding_artifact_id: ArtifactId,
    row_link_artifact_id: ArtifactId,
    embedding_provenance_artifact_id: ArtifactId,
    embedding_qc_summary: EmbeddingQcSummary,
    table_logical_digest: ContentDigest,
}

impl DeclaredNucleusAreaCellEmbeddingCrossCovarianceEnergy {
    pub fn status(&self) -> DeclaredNucleusAreaCellEmbeddingCrossCovarianceStatus {
        self.status
    }

    pub fn present_row_count(&self) -> u64 {
        self.present_row_count
    }

    pub fn present_nucleus_area_mean_um2(&self) -> Option<f64> {
        self.present_nucleus_area_mean_um2
    }

    pub fn dimension(&self) -> u32 {
        self.dimension
    }

    /// Mean squared component population cross-covariance, when available.
    pub fn cross_covariance_energy(&self) -> Option<f64> {
        self.cross_covariance_energy
    }

    pub fn scalar_identity(&self) -> &DeclaredScalarIdentity {
        &self.scalar_identity
    }

    /// Required binary declaration retained as context but unused by the estimand.
    pub fn binary_mark(&self) -> &BinaryMarkDeclaration {
        &self.binary_mark
    }

    /// Optional probability declaration retained as context but unused by the estimand.
    pub fn probability_mark(&self) -> Option<&ProbabilityMarkDeclaration> {
        self.probability_mark.as_ref()
    }

    pub fn nucleus_area_mark(&self) -> &NucleusAreaUm2MarkDeclaration {
        &self.nucleus_area_mark
    }

    pub fn nucleus_area_values_logical_digest(&self) -> ContentDigest {
        self.nucleus_area_values_logical_digest
    }

    pub fn embedding_artifact_id(&self) -> ArtifactId {
        self.embedding_artifact_id
    }

    pub fn row_link_artifact_id(&self) -> ArtifactId {
        self.row_link_artifact_id
    }

    pub fn embedding_provenance_artifact_id(&self) -> ArtifactId {
        self.embedding_provenance_artifact_id
    }

    pub fn embedding_qc_summary(&self) -> EmbeddingQcSummary {
        self.embedding_qc_summary
    }

    /// Format-independent identity of the exact materialized embedding table.
    pub fn table_logical_digest(&self) -> ContentDigest {
        self.table_logical_digest
    }
}

#[derive(Debug, Error)]
pub enum DeclaredNucleusAreaCellEmbeddingCrossCovarianceError {
    #[error(transparent)]
    ScalarInput(#[from] DeclaredScalarInputError),
    #[error("declared nucleus-area covariance requires Pattern::nucleus_area_um2")]
    NucleusAreaColumnRequired,
    #[error("nucleus-area column has {observed} rows; expected {expected}")]
    NucleusAreaLengthMismatch { expected: usize, observed: usize },
    #[error("nucleus area at row {row} must be finite and strictly positive")]
    InvalidNucleusAreaValue { row: usize },
    #[error("declared nucleus-area cell-embedding table and verified artifact disagree")]
    EmbeddingArtifactBindingMismatch,
    #[error("declared vector mark and supplied verified embedding artifact disagree")]
    VectorArtifactReferenceMismatch,
    #[error("declared nucleus-area and cell-embedding identities disagree at row {row}")]
    CellIdBindingMismatch { row: usize },
    #[error(
        "declared nucleus-area cell-embedding rows {required} exceed caller maximum {maximum}"
    )]
    RowCountBudgetExceeded { required: usize, maximum: usize },
    #[error(
        "declared nucleus-area cell-embedding component operations {required} exceed caller maximum {maximum}"
    )]
    ComponentOperationBudgetExceeded { required: u64, maximum: u64 },
    #[error(
        "declared nucleus-area cell-embedding working bytes {required} exceed caller maximum {maximum}"
    )]
    WorkingByteBudgetExceeded { required: usize, maximum: usize },
    #[error("declared nucleus-area cell-embedding size computation overflowed")]
    SizeOverflow,
    #[error(
        "declared nucleus-area cell-embedding accumulator allocation failed for {requested} bytes"
    )]
    AllocationFailed { requested: usize },
}

/// Measure population cross-covariance energy for declared nucleus area and cell embeddings.
///
/// The target project and exact fixed nucleus-area provenance are revalidated before the dense
/// positive square-micrometre column is bound to every ordered CellId and to the verified
/// embedding artifact. Present rows alone enter a fixed-order two-pass `f64` population covariance;
/// binary and optional probability rows are retained only as declared context. Runtime is
/// `O(N*D)` when available with exactly two `D`-component `f64` accumulators. The result is
/// descriptive only and proves no correlation, normalization, segmentation accuracy, spatial
/// association, classification, calibration, embedding quality, patient effect, inference,
/// real-source result, or biological meaning.
#[allow(clippy::too_many_arguments)]
pub fn declared_nucleus_area_cell_embedding_cross_covariance_energy(
    project: &MarklabProject,
    input: &DeclaredScalarPatternInput<'_>,
    nucleus_area_mark: NucleusAreaUm2MarkDeclaration,
    table: &CellEmbeddingTable,
    artifact: CellEmbeddingArtifact,
    maximum_rows: usize,
    maximum_component_operations: u64,
    maximum_working_bytes: usize,
) -> Result<
    DeclaredNucleusAreaCellEmbeddingCrossCovarianceEnergy,
    DeclaredNucleusAreaCellEmbeddingCrossCovarianceError,
> {
    input.revalidate_project(project)?;
    validate_nucleus_area_um2_provenance(project, &nucleus_area_mark)?;
    let nucleus_areas =
        input.pattern().nucleus_area_um2.as_deref().ok_or(
            DeclaredNucleusAreaCellEmbeddingCrossCovarianceError::NucleusAreaColumnRequired,
        )?;
    let pattern_rows = input.pattern().len();
    if nucleus_areas.len() != pattern_rows {
        return Err(
            DeclaredNucleusAreaCellEmbeddingCrossCovarianceError::NucleusAreaLengthMismatch {
                expected: pattern_rows,
                observed: nucleus_areas.len(),
            },
        );
    }

    let identity = input.scalar_identity();
    let covariance = bound_scalar_energy(
        input,
        nucleus_areas,
        table,
        artifact,
        &[
            NUCLEUS_AREA_VALUES_DIGEST_DOMAIN,
            identity.cell_ids_logical_digest().as_bytes(),
            identity.declared_input_logical_digest().as_bytes(),
            nucleus_area_mark
                .provenance_artifact_id()
                .digest()
                .as_bytes(),
        ],
        ScalarEmbeddingLimits {
            maximum_rows,
            maximum_component_operations,
            maximum_working_bytes,
        },
        |row, area| {
            if area.is_finite() && area > 0.0 {
                Ok(())
            } else {
                Err(
                    DeclaredNucleusAreaCellEmbeddingCrossCovarianceError::InvalidNucleusAreaValue {
                        row,
                    },
                )
            }
        },
    )?;
    let status = if covariance.present_rows < 2 {
        DeclaredNucleusAreaCellEmbeddingCrossCovarianceStatus::InsufficientPresentRows
    } else if covariance.energy.is_none() {
        DeclaredNucleusAreaCellEmbeddingCrossCovarianceStatus::NoNucleusAreaVariation
    } else {
        DeclaredNucleusAreaCellEmbeddingCrossCovarianceStatus::Available
    };
    let embedding_qc_summary = table.qc_summary();

    Ok(DeclaredNucleusAreaCellEmbeddingCrossCovarianceEnergy {
        status,
        present_row_count: covariance.present_rows,
        present_nucleus_area_mean_um2: covariance.present_mean,
        dimension: embedding_qc_summary.dimension(),
        cross_covariance_energy: covariance.energy,
        scalar_identity: input.scalar_identity().clone(),
        binary_mark: input.binary_mark().clone(),
        probability_mark: input.probability_mark().cloned(),
        nucleus_area_mark,
        nucleus_area_values_logical_digest: covariance.values_digest,
        embedding_artifact_id: artifact.embedding_artifact_id(),
        row_link_artifact_id: artifact.row_link_artifact_id(),
        embedding_provenance_artifact_id: artifact.provenance_artifact_id(),
        embedding_qc_summary,
        table_logical_digest: artifact.logical_digest(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cell_embedding_cross_covariance::{
        requirements as scalar_embedding_cross_covariance_requirements,
        ScalarEmbeddingCrossCovarianceError,
    };

    #[test]
    fn checked_resource_helpers_expose_overflow_and_allocation_failures() {
        assert!(matches!(
            scalar_embedding_cross_covariance_requirements(u64::MAX, u32::MAX)
                .map_err(DeclaredNucleusAreaCellEmbeddingCrossCovarianceError::from),
            Err(DeclaredNucleusAreaCellEmbeddingCrossCovarianceError::SizeOverflow),
        ));
        assert!(matches!(
            DeclaredNucleusAreaCellEmbeddingCrossCovarianceError::from(
                ScalarEmbeddingCrossCovarianceError::AllocationFailed {
                    requested: usize::MAX,
                }
            ),
            DeclaredNucleusAreaCellEmbeddingCrossCovarianceError::AllocationFailed {
                requested: usize::MAX
            }
        ));
    }
}

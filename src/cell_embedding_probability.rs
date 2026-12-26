use marklab_embeddings::{CellEmbeddingArtifact, CellEmbeddingTable, EmbeddingQcSummary};
use marklab_project::{ArtifactId, ContentDigest};
use thiserror::Error;

use crate::{
    cell_embedding_cross_covariance::{bound_scalar_energy, ScalarEmbeddingLimits},
    marks::{
        BinaryMarkDeclaration, DeclaredScalarIdentity, DeclaredScalarPatternInput,
        ProbabilityMarkDeclaration,
    },
};

const PROBABILITY_VALUES_DIGEST_DOMAIN: &[u8] =
    b"marklab-declared-probability-cell-embedding-values-v1";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DeclaredProbabilityCellEmbeddingCrossCovarianceStatus {
    Available,
    InsufficientPresentRows,
    NoProbabilityVariation,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DeclaredProbabilityCellEmbeddingCrossCovarianceEnergy {
    status: DeclaredProbabilityCellEmbeddingCrossCovarianceStatus,
    present_row_count: u64,
    present_probability_mean: Option<f64>,
    dimension: u32,
    cross_covariance_energy: Option<f64>,
    scalar_identity: DeclaredScalarIdentity,
    binary_mark: BinaryMarkDeclaration,
    probability_mark: ProbabilityMarkDeclaration,
    probability_values_logical_digest: ContentDigest,
    embedding_artifact_id: ArtifactId,
    row_link_artifact_id: ArtifactId,
    embedding_provenance_artifact_id: ArtifactId,
    embedding_qc_summary: EmbeddingQcSummary,
    table_logical_digest: ContentDigest,
}

impl DeclaredProbabilityCellEmbeddingCrossCovarianceEnergy {
    pub fn status(&self) -> DeclaredProbabilityCellEmbeddingCrossCovarianceStatus {
        self.status
    }

    pub fn present_row_count(&self) -> u64 {
        self.present_row_count
    }

    pub fn present_probability_mean(&self) -> Option<f64> {
        self.present_probability_mean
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

    pub fn probability_mark(&self) -> &ProbabilityMarkDeclaration {
        &self.probability_mark
    }

    pub fn probability_values_logical_digest(&self) -> ContentDigest {
        self.probability_values_logical_digest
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

#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
pub enum DeclaredProbabilityCellEmbeddingCrossCovarianceError {
    #[error("declared probability–cell-embedding covariance requires a probability mark")]
    ProbabilityMarkRequired,
    #[error("declared probability cell-embedding table and verified artifact disagree")]
    EmbeddingArtifactBindingMismatch,
    #[error("declared vector mark and supplied verified embedding artifact disagree")]
    VectorArtifactReferenceMismatch,
    #[error("declared probability and cell-embedding identities disagree at row {row}")]
    CellIdBindingMismatch { row: usize },
    #[error("declared probability cell-embedding rows {required} exceed caller maximum {maximum}")]
    RowCountBudgetExceeded { required: usize, maximum: usize },
    #[error(
        "declared probability cell-embedding component operations {required} exceed caller maximum {maximum}"
    )]
    ComponentOperationBudgetExceeded { required: u64, maximum: u64 },
    #[error(
        "declared probability cell-embedding working bytes {required} exceed caller maximum {maximum}"
    )]
    WorkingByteBudgetExceeded { required: usize, maximum: usize },
    #[error("declared probability cell-embedding size computation overflowed")]
    SizeOverflow,
    #[error(
        "declared probability cell-embedding accumulator allocation failed for {requested} bytes"
    )]
    AllocationFailed { requested: usize },
}

/// Measure population cross-covariance energy for a declared probability and cell embeddings.
///
/// The probability modality is required, the materialized table is bound to its verified
/// artifact, and every ordered CellId is bound before explicit row/component/working limits admit
/// arithmetic. Present rows alone enter a fixed-order two-pass `f64` population covariance; binary
/// rows are retained only as declared context. Runtime is `O(N*D)` when available with exactly two
/// `D`-component `f64` accumulators. The result is descriptive only and proves no correlation,
/// spatial association, classification, calibration, embedding quality, patient effect, inference,
/// real-source result, or biological meaning.
pub fn declared_probability_cell_embedding_cross_covariance_energy(
    input: &DeclaredScalarPatternInput<'_>,
    table: &CellEmbeddingTable,
    artifact: CellEmbeddingArtifact,
    maximum_rows: usize,
    maximum_component_operations: u64,
    maximum_working_bytes: usize,
) -> Result<
    DeclaredProbabilityCellEmbeddingCrossCovarianceEnergy,
    DeclaredProbabilityCellEmbeddingCrossCovarianceError,
> {
    let probability_mark = input
        .probability_mark()
        .ok_or(DeclaredProbabilityCellEmbeddingCrossCovarianceError::ProbabilityMarkRequired)?;
    let probabilities = input
        .pattern()
        .mark_prob
        .as_deref()
        .ok_or(DeclaredProbabilityCellEmbeddingCrossCovarianceError::ProbabilityMarkRequired)?;

    let identity = input.scalar_identity();
    let covariance = bound_scalar_energy::<DeclaredProbabilityCellEmbeddingCrossCovarianceError>(
        input,
        probabilities,
        table,
        artifact,
        &[
            PROBABILITY_VALUES_DIGEST_DOMAIN,
            identity.cell_ids_logical_digest().as_bytes(),
            identity.declared_input_logical_digest().as_bytes(),
        ],
        ScalarEmbeddingLimits {
            maximum_rows,
            maximum_component_operations,
            maximum_working_bytes,
        },
        |_, _| Ok(()),
    )?;
    let status = if covariance.present_rows < 2 {
        DeclaredProbabilityCellEmbeddingCrossCovarianceStatus::InsufficientPresentRows
    } else if covariance.energy.is_none() {
        DeclaredProbabilityCellEmbeddingCrossCovarianceStatus::NoProbabilityVariation
    } else {
        DeclaredProbabilityCellEmbeddingCrossCovarianceStatus::Available
    };
    let embedding_qc_summary = table.qc_summary();

    Ok(DeclaredProbabilityCellEmbeddingCrossCovarianceEnergy {
        status,
        present_row_count: covariance.present_rows,
        present_probability_mean: covariance.present_mean,
        dimension: embedding_qc_summary.dimension(),
        cross_covariance_energy: covariance.energy,
        scalar_identity: input.scalar_identity().clone(),
        binary_mark: input.binary_mark().clone(),
        probability_mark: probability_mark.clone(),
        probability_values_logical_digest: covariance.values_digest,
        embedding_artifact_id: artifact.embedding_artifact_id(),
        row_link_artifact_id: artifact.row_link_artifact_id(),
        embedding_provenance_artifact_id: artifact.provenance_artifact_id(),
        embedding_qc_summary,
        table_logical_digest: artifact.logical_digest(),
    })
}

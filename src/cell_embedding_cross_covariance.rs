use std::{io::Write, mem::size_of};

use marklab_embeddings::{CellEmbeddingArtifact, CellEmbeddingTable, EmbeddingStatus};
use marklab_project::ContentDigest;

use crate::{
    cell_embedding_nucleus_area::DeclaredNucleusAreaCellEmbeddingCrossCovarianceError,
    cell_embedding_probability::DeclaredProbabilityCellEmbeddingCrossCovarianceError,
    common::{finite::canonical_zero, write_framed},
    scalar_mark::DeclaredScalarPatternInput,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ScalarEmbeddingCrossCovarianceError {
    EmbeddingArtifactBindingMismatch,
    VectorArtifactReferenceMismatch,
    RowUnavailable { row: usize },
    RowCountBudgetExceeded { required: usize, maximum: usize },
    ComponentOperationBudgetExceeded { required: u64, maximum: u64 },
    WorkingByteBudgetExceeded { required: usize, maximum: usize },
    SizeOverflow,
    AllocationFailed { requested: usize },
}

macro_rules! scalar_embedding_errors {
    ($($error:ident),+) => {$(
        impl From<ScalarEmbeddingCrossCovarianceError> for $error {
            fn from(error: ScalarEmbeddingCrossCovarianceError) -> Self {
                use ScalarEmbeddingCrossCovarianceError as Shared;
                match error {
                    Shared::EmbeddingArtifactBindingMismatch =>
                        Self::EmbeddingArtifactBindingMismatch,
                    Shared::VectorArtifactReferenceMismatch =>
                        Self::VectorArtifactReferenceMismatch,
                    Shared::RowUnavailable { row } => Self::CellIdBindingMismatch { row },
                    Shared::RowCountBudgetExceeded { required, maximum } =>
                        Self::RowCountBudgetExceeded { required, maximum },
                    Shared::ComponentOperationBudgetExceeded { required, maximum } =>
                        Self::ComponentOperationBudgetExceeded { required, maximum },
                    Shared::WorkingByteBudgetExceeded { required, maximum } =>
                        Self::WorkingByteBudgetExceeded { required, maximum },
                    Shared::SizeOverflow => Self::SizeOverflow,
                    Shared::AllocationFailed { requested } => Self::AllocationFailed { requested },
                }
            }
        }
    )+};
}

scalar_embedding_errors!(
    DeclaredNucleusAreaCellEmbeddingCrossCovarianceError,
    DeclaredProbabilityCellEmbeddingCrossCovarianceError
);

pub(crate) struct ScalarEmbeddingLimits {
    pub(crate) maximum_rows: usize,
    pub(crate) maximum_component_operations: u64,
    pub(crate) maximum_working_bytes: usize,
}

pub(crate) struct ScalarEmbeddingCrossCovariance {
    pub(crate) present_rows: u64,
    pub(crate) present_mean: Option<f64>,
    /// Absent below two present rows or without scalar variation.
    pub(crate) energy: Option<f64>,
    pub(crate) values_digest: ContentDigest,
}

/// `check_value` runs after the CellId check of the same row. `digest_domain` holds the framed
/// parts hashed before the row count and values, in order.
pub(crate) fn bound_scalar_energy<E: From<ScalarEmbeddingCrossCovarianceError>>(
    input: &DeclaredScalarPatternInput<'_>,
    scalar_values: &[f32],
    table: &CellEmbeddingTable,
    artifact: CellEmbeddingArtifact,
    digest_domain: &[&[u8]],
    limits: ScalarEmbeddingLimits,
    check_value: impl Fn(usize, f32) -> Result<(), E>,
) -> Result<ScalarEmbeddingCrossCovariance, E> {
    use ScalarEmbeddingCrossCovarianceError as Error;

    let qc_summary = table.qc_summary();
    if qc_summary != artifact.qc_summary() {
        return Err(Error::EmbeddingArtifactBindingMismatch.into());
    }
    if input
        .vector_artifact_ref()
        .is_some_and(|declared_artifact| declared_artifact != artifact)
    {
        return Err(Error::VectorArtifactReferenceMismatch.into());
    }
    let row_count = table.row_count();
    if row_count > limits.maximum_rows {
        return Err(Error::RowCountBudgetExceeded {
            required: row_count,
            maximum: limits.maximum_rows,
        }
        .into());
    }
    let cell_ids = input.cell_ids();
    if cell_ids.len() != row_count || scalar_values.len() != row_count {
        return Err(Error::RowUnavailable {
            row: cell_ids.len().min(scalar_values.len()).min(row_count),
        }
        .into());
    }

    let row_count_u64 = u64::try_from(row_count).map_err(|_| Error::SizeOverflow)?;
    let mut digest = ContentDigest::builder();
    for part in digest_domain {
        write_framed(&mut digest, part).map_err(|_| Error::SizeOverflow)?;
    }
    write_framed(&mut digest, &row_count_u64.to_be_bytes()).map_err(|_| Error::SizeOverflow)?;

    let mut present_rows = 0_u64;
    let mut present_sum = 0.0_f64;
    let mut first_present = None;
    let mut varies = false;
    for (row, (cell_id, &value)) in cell_ids.iter().zip(scalar_values).enumerate() {
        let embedding_row = table.row(row).map_err(|_| Error::RowUnavailable { row })?;
        if embedding_row.cell_id() != cell_id {
            return Err(Error::RowUnavailable { row }.into());
        }
        check_value(row, value)?;
        digest
            .write_all(&value.to_bits().to_be_bytes())
            .map_err(|_| Error::SizeOverflow)?;
        if embedding_row.status() == EmbeddingStatus::Present {
            present_rows = present_rows.checked_add(1).ok_or(Error::SizeOverflow)?;
            present_sum += f64::from(value);
            varies |= value != *first_present.get_or_insert(value);
        }
    }
    if present_rows != qc_summary.present_count() {
        return Err(Error::EmbeddingArtifactBindingMismatch.into());
    }
    let (values_digest, _) = digest.finish();

    let requirements = requirements(present_rows, qc_summary.dimension())?;
    if requirements.component_operations > limits.maximum_component_operations {
        return Err(Error::ComponentOperationBudgetExceeded {
            required: requirements.component_operations,
            maximum: limits.maximum_component_operations,
        }
        .into());
    }
    if requirements.working_bytes > limits.maximum_working_bytes {
        return Err(Error::WorkingByteBudgetExceeded {
            required: requirements.working_bytes,
            maximum: limits.maximum_working_bytes,
        }
        .into());
    }

    let present_mean =
        (present_rows > 0).then(|| canonical_zero(present_sum / present_rows as f64));
    let energy = match present_mean {
        Some(mean) if present_rows >= 2 && varies => Some(energy(
            table,
            scalar_values,
            present_rows,
            mean,
            requirements,
        )?),
        _ => None,
    };
    Ok(ScalarEmbeddingCrossCovariance {
        present_rows,
        present_mean,
        energy,
        values_digest,
    })
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ScalarEmbeddingCrossCovarianceRequirements {
    pub(crate) component_operations: u64,
    pub(crate) working_bytes: usize,
    pub(crate) dimension: usize,
}

pub(crate) fn requirements(
    present_rows: u64,
    dimension: u32,
) -> Result<ScalarEmbeddingCrossCovarianceRequirements, ScalarEmbeddingCrossCovarianceError> {
    let dimension_u64 = u64::from(dimension);
    let component_operations = present_rows
        .checked_mul(dimension_u64)
        .and_then(|value| value.checked_mul(2))
        .and_then(|value| {
            dimension_u64
                .checked_mul(2)
                .and_then(|tail| value.checked_add(tail))
        })
        .ok_or(ScalarEmbeddingCrossCovarianceError::SizeOverflow)?;
    let dimension = usize::try_from(dimension)
        .map_err(|_| ScalarEmbeddingCrossCovarianceError::SizeOverflow)?;
    let working_bytes = dimension
        .checked_mul(size_of::<f64>())
        .and_then(|value| value.checked_mul(2))
        .ok_or(ScalarEmbeddingCrossCovarianceError::SizeOverflow)?;
    Ok(ScalarEmbeddingCrossCovarianceRequirements {
        component_operations,
        working_bytes,
        dimension,
    })
}

fn energy(
    table: &CellEmbeddingTable,
    scalar_values: &[f32],
    present_rows: u64,
    scalar_mean: f64,
    requirements: ScalarEmbeddingCrossCovarianceRequirements,
) -> Result<f64, ScalarEmbeddingCrossCovarianceError> {
    let denominator = present_rows as f64;
    let mut embedding_means =
        zeroed_accumulator(requirements.dimension, requirements.working_bytes)?;
    let mut covariance_sums =
        zeroed_accumulator(requirements.dimension, requirements.working_bytes)?;
    for row_index in 0..table.row_count() {
        let embedding_row = table
            .row(row_index)
            .map_err(|_| ScalarEmbeddingCrossCovarianceError::RowUnavailable { row: row_index })?;
        let Some(vector) = embedding_row.vector() else {
            continue;
        };
        for (sum, &component) in embedding_means.iter_mut().zip(vector) {
            *sum += f64::from(component);
        }
    }
    for mean in &mut embedding_means {
        *mean /= denominator;
    }
    for row_index in 0..table.row_count() {
        let scalar = *scalar_values
            .get(row_index)
            .ok_or(ScalarEmbeddingCrossCovarianceError::RowUnavailable { row: row_index })?;
        let embedding_row = table
            .row(row_index)
            .map_err(|_| ScalarEmbeddingCrossCovarianceError::RowUnavailable { row: row_index })?;
        let Some(vector) = embedding_row.vector() else {
            continue;
        };
        let centered_scalar = f64::from(scalar) - scalar_mean;
        for ((sum, &component), &embedding_mean) in
            covariance_sums.iter_mut().zip(vector).zip(&embedding_means)
        {
            *sum += centered_scalar * (f64::from(component) - embedding_mean);
        }
    }
    let mut result = 0.0_f64;
    for covariance_sum in covariance_sums {
        let covariance = covariance_sum / denominator;
        result += covariance * covariance;
    }
    Ok(canonical_zero(result / requirements.dimension as f64))
}

fn zeroed_accumulator(
    dimension: usize,
    requested: usize,
) -> Result<Vec<f64>, ScalarEmbeddingCrossCovarianceError> {
    crate::common::alloc::try_filled(dimension, 0.0)
        .map_err(|_| ScalarEmbeddingCrossCovarianceError::AllocationFailed { requested })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requirements_preserve_exact_work_and_storage_formulas() {
        assert_eq!(
            requirements(3, 4),
            Ok(ScalarEmbeddingCrossCovarianceRequirements {
                component_operations: 32,
                working_bytes: 64,
                dimension: 4,
            })
        );
        assert_eq!(
            requirements(u64::MAX, u32::MAX),
            Err(ScalarEmbeddingCrossCovarianceError::SizeOverflow)
        );
        assert_eq!(
            zeroed_accumulator(usize::MAX, usize::MAX),
            Err(ScalarEmbeddingCrossCovarianceError::AllocationFailed {
                requested: usize::MAX
            })
        );
    }
}

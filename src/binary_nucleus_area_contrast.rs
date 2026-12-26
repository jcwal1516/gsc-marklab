use std::io::Write;

use marklab_project::{ContentDigest, MarklabProject};
use thiserror::Error;

use crate::common::{finite::canonical_zero, write_framed};
use crate::scalar_mark::{
    validate_nucleus_area_um2_provenance, BinaryMarkDeclaration, DeclaredScalarIdentity,
    DeclaredScalarInputError, DeclaredScalarPatternInput, NucleusAreaUm2MarkDeclaration,
    ProbabilityMarkDeclaration,
};

const PAIRED_VALUES_DIGEST_DOMAIN: &[u8] =
    b"marklab-declared-binary-group-nucleus-area-um2-values-v1";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DeclaredBinaryGroupNucleusAreaContrastStatus {
    Available,
    InsufficientGroups,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DeclaredBinaryGroupNucleusAreaContrast {
    status: DeclaredBinaryGroupNucleusAreaContrastStatus,
    row_count: usize,
    marked_count: usize,
    unmarked_count: usize,
    marked_mean_nucleus_area_um2: Option<f64>,
    unmarked_mean_nucleus_area_um2: Option<f64>,
    marked_minus_unmarked_mean_nucleus_area_um2: Option<f64>,
    scalar_identity: DeclaredScalarIdentity,
    binary_mark: BinaryMarkDeclaration,
    probability_mark: Option<ProbabilityMarkDeclaration>,
    nucleus_area_mark: NucleusAreaUm2MarkDeclaration,
    paired_values_logical_digest: ContentDigest,
}

impl DeclaredBinaryGroupNucleusAreaContrast {
    pub fn status(&self) -> DeclaredBinaryGroupNucleusAreaContrastStatus {
        self.status
    }

    pub fn row_count(&self) -> usize {
        self.row_count
    }

    pub fn marked_count(&self) -> usize {
        self.marked_count
    }

    pub fn unmarked_count(&self) -> usize {
        self.unmarked_count
    }

    pub fn marked_mean_nucleus_area_um2(&self) -> Option<f64> {
        self.marked_mean_nucleus_area_um2
    }

    pub fn unmarked_mean_nucleus_area_um2(&self) -> Option<f64> {
        self.unmarked_mean_nucleus_area_um2
    }

    pub fn marked_minus_unmarked_mean_nucleus_area_um2(&self) -> Option<f64> {
        self.marked_minus_unmarked_mean_nucleus_area_um2
    }

    pub fn scalar_identity(&self) -> &DeclaredScalarIdentity {
        &self.scalar_identity
    }

    pub fn binary_mark(&self) -> &BinaryMarkDeclaration {
        &self.binary_mark
    }

    /// Optional probability declaration retained as unused context.
    pub fn probability_mark(&self) -> Option<&ProbabilityMarkDeclaration> {
        self.probability_mark.as_ref()
    }

    pub fn nucleus_area_mark(&self) -> &NucleusAreaUm2MarkDeclaration {
        &self.nucleus_area_mark
    }

    pub fn paired_values_logical_digest(&self) -> ContentDigest {
        self.paired_values_logical_digest
    }
}

#[derive(Debug, Error)]
pub enum DeclaredBinaryGroupNucleusAreaContrastError {
    #[error(transparent)]
    ScalarInput(#[from] DeclaredScalarInputError),
    #[error("declared binary nucleus-area contrast requires Pattern::nucleus_area_um2")]
    NucleusAreaColumnRequired,
    #[error("nucleus-area column has {observed} rows; expected {expected}")]
    NucleusAreaLengthMismatch { expected: usize, observed: usize },
    #[error("nucleus area at row {row} must be finite and strictly positive")]
    InvalidNucleusAreaValue { row: usize },
    #[error("declared binary nucleus-area rows {required} exceed caller maximum {maximum}")]
    RowCountBudgetExceeded { required: usize, maximum: usize },
    #[error("declared binary nucleus-area size computation overflowed")]
    SizeOverflow,
}

/// Compare declared nucleus-area means across exact binary-marked and unmarked rows.
///
/// The target project and fixed nucleus-area provenance are revalidated before a bounded stored-
/// order pass over dense positive square-micrometre values. Optional probabilities are retained as
/// context but never select groups. Runtime is `O(N)` with fixed incremental storage. The result is
/// descriptive only and proves no patient/specimen effect, segmentation accuracy, classification,
/// spatial association, inference, real-source result, or biological meaning.
pub fn declared_binary_group_nucleus_area_contrast(
    project: &MarklabProject,
    input: &DeclaredScalarPatternInput<'_>,
    nucleus_area_mark: NucleusAreaUm2MarkDeclaration,
    maximum_rows: usize,
) -> Result<DeclaredBinaryGroupNucleusAreaContrast, DeclaredBinaryGroupNucleusAreaContrastError> {
    input.revalidate_project(project)?;
    validate_nucleus_area_um2_provenance(project, &nucleus_area_mark)?;
    let nucleus_areas = input
        .pattern()
        .nucleus_area_um2
        .as_deref()
        .ok_or(DeclaredBinaryGroupNucleusAreaContrastError::NucleusAreaColumnRequired)?;
    let row_count = input.pattern().len();
    if nucleus_areas.len() != row_count {
        return Err(
            DeclaredBinaryGroupNucleusAreaContrastError::NucleusAreaLengthMismatch {
                expected: row_count,
                observed: nucleus_areas.len(),
            },
        );
    }
    if row_count > maximum_rows {
        return Err(
            DeclaredBinaryGroupNucleusAreaContrastError::RowCountBudgetExceeded {
                required: row_count,
                maximum: maximum_rows,
            },
        );
    }

    let row_count_u64 = u64::try_from(row_count)
        .map_err(|_| DeclaredBinaryGroupNucleusAreaContrastError::SizeOverflow)?;
    let mut paired_digest = ContentDigest::builder();
    let identity = input.scalar_identity();
    for part in [
        PAIRED_VALUES_DIGEST_DOMAIN,
        identity.cell_ids_logical_digest().as_bytes(),
        identity.declared_input_logical_digest().as_bytes(),
        nucleus_area_mark
            .provenance_artifact_id()
            .digest()
            .as_bytes(),
        &row_count_u64.to_be_bytes(),
    ] {
        write_framed(&mut paired_digest, part)
            .map_err(|_| DeclaredBinaryGroupNucleusAreaContrastError::SizeOverflow)?;
    }

    let mut marked_count = 0_usize;
    let mut unmarked_count = 0_usize;
    let mut marked_sum = 0.0_f64;
    let mut unmarked_sum = 0.0_f64;
    for (row, (&binary, &area)) in input.pattern().mark.iter().zip(nucleus_areas).enumerate() {
        if !area.is_finite() || area <= 0.0 {
            return Err(
                DeclaredBinaryGroupNucleusAreaContrastError::InvalidNucleusAreaValue { row },
            );
        }
        paired_digest
            .write_all(&[binary])
            .and_then(|()| paired_digest.write_all(&area.to_bits().to_be_bytes()))
            .map_err(|_| DeclaredBinaryGroupNucleusAreaContrastError::SizeOverflow)?;
        if binary == 1 {
            marked_count = marked_count
                .checked_add(1)
                .ok_or(DeclaredBinaryGroupNucleusAreaContrastError::SizeOverflow)?;
            marked_sum += f64::from(area);
        } else {
            unmarked_count = unmarked_count
                .checked_add(1)
                .ok_or(DeclaredBinaryGroupNucleusAreaContrastError::SizeOverflow)?;
            unmarked_sum += f64::from(area);
        }
    }
    let (paired_values_logical_digest, _) = paired_digest.finish();
    let marked_mean_nucleus_area_um2 = group_mean(marked_sum, marked_count);
    let unmarked_mean_nucleus_area_um2 = group_mean(unmarked_sum, unmarked_count);
    let status = if marked_count > 0 && unmarked_count > 0 {
        DeclaredBinaryGroupNucleusAreaContrastStatus::Available
    } else {
        DeclaredBinaryGroupNucleusAreaContrastStatus::InsufficientGroups
    };
    let marked_minus_unmarked_mean_nucleus_area_um2 =
        match (marked_mean_nucleus_area_um2, unmarked_mean_nucleus_area_um2) {
            (Some(marked), Some(unmarked)) => Some(canonical_zero(marked - unmarked)),
            _ => None,
        };

    Ok(DeclaredBinaryGroupNucleusAreaContrast {
        status,
        row_count,
        marked_count,
        unmarked_count,
        marked_mean_nucleus_area_um2,
        unmarked_mean_nucleus_area_um2,
        marked_minus_unmarked_mean_nucleus_area_um2,
        scalar_identity: input.scalar_identity().clone(),
        binary_mark: input.binary_mark().clone(),
        probability_mark: input.probability_mark().cloned(),
        nucleus_area_mark,
        paired_values_logical_digest,
    })
}

fn group_mean(sum: f64, count: usize) -> Option<f64> {
    (count > 0).then(|| canonical_zero(sum / count as f64))
}

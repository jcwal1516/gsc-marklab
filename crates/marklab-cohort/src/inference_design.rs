use std::collections::BTreeMap;

use thiserror::Error;

use super::{
    derive_seed_in_namespace, numeric::TailCounts, require_identifier, splitmix64,
    CohortInferenceError, PermutationAlternative, MAXIMUM_PATIENT_PERMUTATION_EVALUATIONS,
    MAXIMUM_PERMUTATIONS, PATIENT_PERMUTATION_NAMESPACE,
};

const RANDOM_LABELING_NAMESPACE: u64 = 0x7261_6e64_6c61_6265;
const STRATIFIED_RANDOM_LABELING_NAMESPACE: u64 = 0x7374_7261_746c_6162;

pub(crate) fn validate_two_group_labels(
    group_a: &str,
    group_b: &str,
) -> Result<(), CohortInferenceError> {
    validate_label_pair("group label", group_a, group_b, "must be distinct")
}

pub(crate) fn validate_label_pair(
    subject: &str,
    first: &str,
    second: &str,
    rule: &str,
) -> Result<(), CohortInferenceError> {
    require_identifier(subject, first)?;
    require_identifier(subject, second)?;
    if first == second {
        return Err(CohortInferenceError::InvalidInput(format!(
            "{subject}s {rule}"
        )));
    }
    Ok(())
}

/// Whether a patient belongs to group A. Any label outside the declared pair is an error.
pub(crate) fn is_group_a(
    patient_id: &str,
    group: &str,
    group_a: &str,
    group_b: &str,
) -> Result<bool, CohortInferenceError> {
    if group == group_a {
        Ok(true)
    } else if group == group_b {
        Ok(false)
    } else {
        Err(CohortInferenceError::InvalidInput(format!(
            "patient {patient_id} has undeclared group {group:?}"
        )))
    }
}

pub(crate) fn validate_permutation_count(permutations: usize) -> Result<(), CohortInferenceError> {
    validate_replicate_count("permutations", permutations)
}

pub(crate) fn validate_replicate_count(
    subject: &str,
    replicates: usize,
) -> Result<(), CohortInferenceError> {
    if replicates == 0 || replicates > MAXIMUM_PERMUTATIONS {
        return Err(CohortInferenceError::InvalidInput(format!(
            "{subject} must be between 1 and {MAXIMUM_PERMUTATIONS}"
        )));
    }
    Ok(())
}

pub(crate) fn validate_permutation_work(
    units: usize,
    permutations: usize,
    subject: &str,
) -> Result<(), CohortInferenceError> {
    let evaluations = units.checked_mul(permutations).ok_or_else(|| {
        CohortInferenceError::InvalidInput(format!("{subject} exceeds the supported limit"))
    })?;
    if evaluations > MAXIMUM_PATIENT_PERMUTATION_EVALUATIONS {
        return Err(CohortInferenceError::InvalidInput(format!(
            "{subject} exceeds the {MAXIMUM_PATIENT_PERMUTATION_EVALUATIONS}-evaluation limit"
        )));
    }
    Ok(())
}

pub(crate) fn design_error(error: InferenceDesignError) -> CohortInferenceError {
    CohortInferenceError::InvalidInput(error.to_string())
}

/// A blocked permutation result and the design that produced it.
#[derive(Clone, Debug, PartialEq)]
pub struct BlockedResult<T> {
    pub result: T,
    pub design: InferenceDesign,
}

mod declarations;
mod patient_blocks;
mod schedule;

pub use declarations::{
    InferenceAlternative, InferenceAnalysisLevel, InferenceDesign, InferenceDesignError,
    InferenceMultiplicity, InferenceNullFamily, InferencePermutationUnit,
    PatientExchangeabilityBlock,
};
pub(crate) use patient_blocks::{
    align_patient_blocks, compile_patient_labels, compile_population_independence,
};

#[cfg(test)]
mod tests;

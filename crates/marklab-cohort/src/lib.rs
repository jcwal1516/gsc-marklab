#![forbid(unsafe_code)]

use std::collections::HashSet;

use thiserror::Error;

pub(crate) use marklab_core::{derive_seed_in_namespace, splitmix64};
pub(crate) use marklab_numerics::summation::neumaier_sum;

mod cluster;
mod cluster_covariate;
mod covariate;
mod covariate_matrix;
mod energy;
mod equivalence;
mod fingerprint;
mod freedman_lane;
mod functional;
mod functional_equivalence;
mod hierarchical_bootstrap;
mod inference_design;
mod max_t;
mod max_t_calibration;
mod mmd;
mod multisite;
mod multisite_covariate;
mod nested_fields;
mod noninferiority;
mod numeric;
mod ols;
mod paired;
mod paired_max_t;
mod pairwise;
mod repeated;

use inference_design::{
    compile_patient_labels, is_group_a, validate_permutation_count, validate_permutation_work,
    validate_two_group_labels,
};
use numeric::{largest_magnitude, welch_contrast};

pub use inference_design::{
    BlockedResult, InferenceAlternative, InferenceAnalysisLevel, InferenceDesign,
    InferenceDesignError, InferenceMultiplicity, InferenceNullFamily, InferencePermutationUnit,
    PatientExchangeabilityBlock,
};

pub use cluster::{
    cluster_level_permutation_test, ClusterPatientEndpoint, ClusterPermutationResult,
    ClusterPermutationSpec,
};
pub use cluster_covariate::{
    cluster_covariate_matrix_freedman_lane, ClusterCovariatePatientRecord,
    ClusterCovariatePermutationResult,
};
pub use covariate::{
    patient_blocked_covariate_freedman_lane, patient_covariate_freedman_lane,
    CovariatePatientRecord, CovariatePermutationResult, CovariatePermutationSpec,
};
pub use covariate_matrix::{
    patient_blocked_covariate_matrix_freedman_lane, patient_covariate_matrix_freedman_lane,
    CovariateMatrixPatientRecord, CovariateMatrixPermutationResult,
};
pub use energy::{
    patient_level_blocked_energy_distance, patient_level_energy_distance, EnergyDistanceResult,
    EnergyDistanceSpec, EnergyMetric,
};
pub use equivalence::{
    tost_equivalence, EquivalenceInterval, PatientEffect, TostEquivalenceResult,
    TostEquivalenceSpec,
};
pub use fingerprint::{
    build_spatial_fingerprint, fingerprint_distance, region_compatibility,
    FingerprintComponentDistance, FingerprintDistanceResult, RegionCompatibilityComponent,
    RegionCompatibilityResult, SpatialFingerprint, SpatialFingerprintComponent,
    SpatialFingerprintInput,
};
pub use functional::{
    functional_two_sample_blocked_permutation, functional_two_sample_permutation, FunctionalCurve,
    FunctionalPermutationResult, FunctionalPermutationSpec, FunctionalTestStatistic,
};
pub use functional_equivalence::{
    functional_equivalence_band, FunctionalDifferenceCurve, FunctionalEquivalencePoint,
    FunctionalEquivalenceResult, FunctionalEquivalenceSpec,
};
pub use hierarchical_bootstrap::{
    bootstrap_equivalence, hierarchical_bootstrap, BootstrapEquivalenceResult,
    BootstrapEquivalenceSpec, HierarchicalBootstrapInterval, HierarchicalBootstrapResult,
    HierarchicalBootstrapSpec, HierarchicalScalarRecord,
};
pub use max_t::{
    hierarchical_gatekeeping_max_t, max_t_multiple_endpoint_blocked_permutation,
    max_t_multiple_endpoint_blocked_step_down_permutation, max_t_multiple_endpoint_permutation,
    max_t_multiple_endpoint_step_down_permutation, HierarchicalMaxTEndpointResult,
    HierarchicalMaxTFamilyResult, HierarchicalMaxTResult, MaxTCorrection, MaxTEndpointResult,
    MaxTPermutationResult, MaxTPermutationSpec, OrderedEndpointFamily, PatientEndpointVector,
};
pub use max_t_calibration::{
    exact_max_t_calibration, MaxTCalibrationMethodResult, MaxTCalibrationRecord,
    MaxTCalibrationResult, MaxTCalibrationSpec, MaxTCalibrationWork,
};
pub use mmd::{
    patient_level_blocked_mmd, patient_level_mmd, Fingerprint, MmdEstimator, MmdKernel,
    MmdPermutationResult, MmdPermutationSpec,
};
pub use multisite::{
    multisite_patient_contrast, multisite_spatial_inference, MultisiteEffectModel,
    MultisiteInferenceResult, MultisiteInferenceSpec, MultisitePatientContrastResult,
    MultisitePatientEndpoint, SiteEffect, SitePatientContrast, SiteSensitivityResult,
};
pub use multisite_covariate::{
    multisite_covariate_patient_contrast, AdjustedSitePatientContrast,
    MultisiteCovariateContrastResult, MultisiteCovariatePatientRecord,
};
pub use nested_fields::{
    execute_patient_nested_fields, patient_nested_field_inference, prepare_patient_nested_fields,
    NestedFieldHeldoutPrediction, NestedFieldHeldoutResult, NestedFieldPatient, NestedFieldRecord,
    NestedFieldResult, NestedFieldSpec, NestedSpecimenStability, PreparedNestedFields,
};
pub use noninferiority::{
    noninferiority_test, NoninferiorityDirection, NoninferiorityResult, NoninferioritySpec,
};
pub use paired::{
    paired_patient_permutation_test, PairedConditionSummary, PairedPatientEndpoint,
    PairedPatientPermutationResult, PairedPatientPermutationSpec,
};
pub use paired_max_t::{
    paired_max_t_permutation, PairedMaxTEndpointResult, PairedMaxTPermutationResult,
    PairedMaxTPermutationSpec, PairedPatientEndpointVector,
};
pub use repeated::{
    repeated_measures_freedman_lane, RepeatedFreedmanLaneResult, RepeatedFreedmanLaneSpec,
    RepeatedMeasureRecord,
};

const MAXIMUM_PATIENTS: usize = 1_000_000;
const MAXIMUM_PERMUTATIONS: usize = 1_000_000;
const MAXIMUM_PATIENT_PERMUTATION_EVALUATIONS: usize = 100_000_000;
const PATIENT_PERMUTATION_NAMESPACE: u64 = 0x7061_7469_656e_745f;

pub(crate) fn require_identifier(subject: &str, value: &str) -> Result<(), CohortInferenceError> {
    if marklab_core::is_valid_identifier(value) {
        Ok(())
    } else {
        Err(CohortInferenceError::InvalidInput(format!(
            "{subject} {}",
            marklab_core::IDENTIFIER_RULE
        )))
    }
}

/// Direction relative to the declared contrast (group A − B or paired condition B − A).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PermutationAlternative {
    Less,
    Greater,
    /// Either tail is extreme, using the inclusive equal-tail definition.
    TwoSided,
}

#[derive(Clone, Debug)]
pub struct PatientEndpoint {
    pub patient_id: String,
    pub group: String,
    pub endpoint: f64,
    /// Declare exchangeability blocks for every patient or none. All `None` gives one block.
    pub block: Option<String>,
}

#[derive(Clone, Debug)]
pub struct PatientPermutationSpec {
    pub group_a: String,
    pub group_b: String,
    pub permutations: usize,
    pub seed: u64,
    pub alternative: PermutationAlternative,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PatientGroupSummary {
    pub label: String,
    pub patient_count: usize,
    pub mean: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PatientPermutationResult {
    pub blocked: bool,
    pub block_count: usize,
    pub patient_count: usize,
    pub group_a: PatientGroupSummary,
    pub group_b: PatientGroupSummary,
    pub effect_group_a_minus_group_b: f64,
    pub studentized_statistic: f64,
    pub p_value: f64,
    pub permutations_requested: usize,
    pub seed: u64,
    pub alternative: PermutationAlternative,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum CohortInferenceError {
    #[error("{0}")]
    InvalidInput(String),
    #[error("{0}")]
    NumericalFailure(String),
}

/// Every requested replicate must complete; an undefined observed or null studentized
/// contrast returns an error rather than being removed.
pub fn patient_level_permutation_test(
    records: &[PatientEndpoint],
    spec: &PatientPermutationSpec,
) -> Result<PatientPermutationResult, CohortInferenceError> {
    validate_spec(spec)?;
    let ValidatedRecords {
        labels,
        endpoints,
        blocks,
    } = validate_records(records, spec)?;
    validate_permutation_work(
        labels.len(),
        spec.permutations,
        "patient-by-permutation work",
    )?;
    let design = compile_patient_labels(
        &blocks,
        &labels,
        spec.permutations,
        spec.seed,
        spec.alternative,
    )?;
    let observed = welch_contrast(&endpoints, &labels)?;
    let magnitude = largest_magnitude(endpoints.iter().copied());
    let studentized = observed.studentized(magnitude);
    let p_value = design.label_p_value(&labels, studentized.bounds, |labels| {
        Ok(welch_contrast(&endpoints, labels)?
            .studentized(magnitude)
            .bounds)
    })?;

    Ok(PatientPermutationResult {
        blocked: blocks.iter().any(Option::is_some),
        block_count: design.block_count(),
        patient_count: labels.len(),
        group_a: PatientGroupSummary {
            label: spec.group_a.clone(),
            patient_count: observed.group_a_count,
            mean: observed.group_a_mean,
        },
        group_b: PatientGroupSummary {
            label: spec.group_b.clone(),
            patient_count: observed.group_b_count,
            mean: observed.group_b_mean,
        },
        effect_group_a_minus_group_b: observed.effect,
        studentized_statistic: studentized.value,
        p_value,
        permutations_requested: design.permutations(),
        seed: design.seed(),
        alternative: design.alternative(),
    })
}

fn validate_spec(spec: &PatientPermutationSpec) -> Result<(), CohortInferenceError> {
    validate_two_group_labels(&spec.group_a, &spec.group_b)?;
    validate_permutation_count(spec.permutations)
}

struct ValidatedRecords {
    labels: Vec<bool>,
    endpoints: Vec<f64>,
    blocks: Vec<Option<String>>,
}

fn validate_records(
    records: &[PatientEndpoint],
    spec: &PatientPermutationSpec,
) -> Result<ValidatedRecords, CohortInferenceError> {
    if records.is_empty() {
        return Err(CohortInferenceError::InvalidInput(
            "input must contain at least one patient".into(),
        ));
    }
    if records.len() > MAXIMUM_PATIENTS {
        return Err(CohortInferenceError::InvalidInput(format!(
            "input exceeds the {MAXIMUM_PATIENTS}-patient limit"
        )));
    }

    let mut patient_ids = HashSet::with_capacity(records.len());
    let mut validated = ValidatedRecords {
        labels: Vec::with_capacity(records.len()),
        endpoints: Vec::with_capacity(records.len()),
        blocks: Vec::with_capacity(records.len()),
    };
    for record in records {
        require_identifier("patient_id", &record.patient_id)?;
        let patient_id = record.patient_id.as_str();
        if !patient_ids.insert(patient_id) {
            return Err(CohortInferenceError::InvalidInput(format!(
                "duplicate patient_id: {patient_id}"
            )));
        }
        let label = is_group_a(patient_id, &record.group, &spec.group_a, &spec.group_b)?;
        if !record.endpoint.is_finite() {
            return Err(CohortInferenceError::InvalidInput(format!(
                "patient {patient_id} has a non-finite endpoint"
            )));
        }
        if record
            .block
            .as_deref()
            .is_some_and(|block| !marklab_core::is_valid_identifier(block))
        {
            return Err(CohortInferenceError::InvalidInput(format!(
                "patient {patient_id} block {}",
                marklab_core::IDENTIFIER_RULE
            )));
        }
        validated.labels.push(label);
        validated.endpoints.push(record.endpoint);
        validated.blocks.push(record.block.clone());
    }
    Ok(validated)
}

#[cfg(test)]
fn shuffled_labels(labels: &[bool], seed: u64) -> Vec<bool> {
    let mut shuffled = labels.to_vec();
    let mut state = seed;
    for index in (1..shuffled.len()).rev() {
        state = splitmix64(state ^ index as u64);
        let other = (state % (index as u64 + 1)) as usize;
        shuffled.swap(index, other);
    }
    shuffled
}

#[cfg(test)]
mod tests {
    use super::*;

    fn endpoints() -> Vec<PatientEndpoint> {
        vec![
            PatientEndpoint {
                patient_id: "a-1".into(),
                group: "A".into(),
                endpoint: 8.0,
                block: None,
            },
            PatientEndpoint {
                patient_id: "a-2".into(),
                group: "A".into(),
                endpoint: 9.0,
                block: None,
            },
            PatientEndpoint {
                patient_id: "b-1".into(),
                group: "B".into(),
                endpoint: 1.0,
                block: None,
            },
            PatientEndpoint {
                patient_id: "b-2".into(),
                group: "B".into(),
                endpoint: 2.0,
                block: None,
            },
        ]
    }

    fn spec() -> PatientPermutationSpec {
        PatientPermutationSpec {
            group_a: "A".into(),
            group_b: "B".into(),
            permutations: 99,
            seed: 17,
            alternative: PermutationAlternative::Less,
        }
    }

    #[test]
    fn patient_level_result_matches_hand_oracle() {
        let result = patient_level_permutation_test(&endpoints(), &spec()).expect("result");
        assert_eq!(result.group_a.mean, 8.5);
        assert_eq!(result.group_b.mean, 1.5);
        assert_eq!(result.effect_group_a_minus_group_b, 7.0);
        assert!((result.studentized_statistic - 9.899_494_936_611_665).abs() < 1e-12);
        assert_eq!(result.p_value, 1.0);
        assert_eq!(result.permutations_requested, 99);
    }

    #[test]
    fn blocked_shuffles_preserve_each_blocks_group_counts() {
        let mut endpoints = endpoints();
        endpoints[0].block = Some("north".into());
        endpoints[2].block = Some("north".into());
        endpoints[1].block = Some("south".into());
        endpoints[3].block = Some("south".into());
        let validated = validate_records(&endpoints, &spec()).expect("records");
        let spec = spec();
        let design = compile_patient_labels(
            &validated.blocks,
            &validated.labels,
            spec.permutations,
            spec.seed,
            spec.alternative,
        )
        .expect("design");
        assert_eq!(design.block_count(), 2);
        let mut labels = vec![false; validated.labels.len()];
        for replicate in 0..50 {
            design
                .permute_labels_into(&validated.labels, replicate, &mut labels)
                .expect("replicate lies inside the compiled design");
            for block in design.blocks() {
                let before = block
                    .iter()
                    .filter(|index| validated.labels[**index])
                    .count();
                let after = block.iter().filter(|index| labels[**index]).count();
                assert_eq!(after, before);
            }
        }
    }

    #[test]
    fn duplicate_patient_and_confounded_blocks_are_rejected() {
        let mut duplicate = endpoints();
        duplicate[1].patient_id = duplicate[0].patient_id.clone();
        assert!(
            matches!(patient_level_permutation_test(&duplicate, &spec()), Err(CohortInferenceError::InvalidInput(message)) if message.contains("duplicate patient_id"))
        );
        let mut confounded = endpoints();
        for row in &mut confounded {
            row.block = Some(row.group.clone());
        }
        assert!(
            matches!(patient_level_permutation_test(&confounded, &spec()), Err(CohortInferenceError::InvalidInput(message)) if message.contains("fully confounded"))
        );
    }
}

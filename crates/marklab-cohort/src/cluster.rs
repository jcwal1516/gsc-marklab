use std::collections::{BTreeMap, HashSet};

use super::{
    inference_design::{
        design_error, is_group_a, validate_label_pair, validate_permutation_count,
        validate_permutation_work,
    },
    numeric::{largest_magnitude, stable_mean, welch_contrast},
    CohortInferenceError, InferenceDesign, PermutationAlternative, MAXIMUM_PATIENTS,
};

const CLUSTER_PERMUTATION_NAMESPACE: u64 = 0x636c_7573_7465_725f;

#[derive(Clone, Debug)]
pub struct ClusterPatientEndpoint {
    pub patient_id: String,
    pub cluster_id: String,
    pub group: String,
    pub endpoint: f64,
}

#[derive(Clone, Debug)]
pub struct ClusterPermutationSpec {
    pub group_a: String,
    pub group_b: String,
    pub permutations: usize,
    pub seed: u64,
    pub alternative: PermutationAlternative,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ClusterPermutationResult {
    pub inference_design: InferenceDesign,
    pub patient_count: usize,
    pub cluster_count: usize,
    pub group_a_cluster_count: usize,
    pub group_b_cluster_count: usize,
    pub group_a_mean: f64,
    pub group_b_mean: f64,
    pub effect_group_a_minus_group_b: f64,
    pub studentized_statistic: f64,
    pub p_value: f64,
    pub permutations_requested: usize,
    pub seed: u64,
    pub alternative: PermutationAlternative,
}

pub fn cluster_level_permutation_test(
    records: &[ClusterPatientEndpoint],
    spec: &ClusterPermutationSpec,
) -> Result<ClusterPermutationResult, CohortInferenceError> {
    validate_spec(spec)?;
    if records.is_empty() || records.len() > MAXIMUM_PATIENTS {
        return Err(CohortInferenceError::InvalidInput(format!(
            "cluster inference requires 1 to {MAXIMUM_PATIENTS} patient rows"
        )));
    }
    let mut patients = HashSet::with_capacity(records.len());
    let mut clusters = BTreeMap::<&str, (bool, Vec<f64>)>::new();
    for record in records {
        crate::require_identifier("cluster patient_id", &record.patient_id)?;
        crate::require_identifier("cluster_id", &record.cluster_id)?;
        if !record.endpoint.is_finite() {
            return Err(CohortInferenceError::InvalidInput(
                "cluster rows require exact non-empty IDs and finite endpoints".into(),
            ));
        }
        if !patients.insert(record.patient_id.as_str()) {
            return Err(CohortInferenceError::InvalidInput(format!(
                "duplicate cluster patient_id: {}",
                record.patient_id
            )));
        }
        let in_group_a = is_group_a(
            &record.patient_id,
            &record.group,
            &spec.group_a,
            &spec.group_b,
        )?;
        let (cluster_in_group_a, endpoints) = clusters
            .entry(record.cluster_id.as_str())
            .or_insert((in_group_a, Vec::new()));
        if *cluster_in_group_a != in_group_a {
            return Err(CohortInferenceError::InvalidInput(format!(
                "cluster {} contains conflicting group labels",
                record.cluster_id
            )));
        }
        endpoints.push(record.endpoint);
    }
    let cluster_count = clusters.len();
    validate_permutation_work(
        cluster_count,
        spec.permutations,
        "cluster-by-permutation work",
    )?;
    let mut values = Vec::with_capacity(cluster_count);
    let mut labels = Vec::with_capacity(cluster_count);
    for (in_group_a, endpoints) in clusters.into_values() {
        values.push(stable_mean(&endpoints)?);
        labels.push(in_group_a);
    }
    let observed = welch_contrast(&values, &labels)?;
    let design = InferenceDesign::cluster_label_permutation(
        cluster_count,
        spec.permutations,
        spec.seed,
        CLUSTER_PERMUTATION_NAMESPACE,
        spec.alternative,
    )
    .map_err(design_error)?;
    let magnitude = largest_magnitude(records.iter().map(|record| record.endpoint));
    let studentized = observed.studentized(magnitude);
    let p_value = design.label_p_value(&labels, studentized.bounds, |labels| {
        Ok(welch_contrast(&values, labels)?
            .studentized(magnitude)
            .bounds)
    })?;
    Ok(ClusterPermutationResult {
        inference_design: design,
        patient_count: records.len(),
        cluster_count,
        group_a_cluster_count: observed.group_a_count,
        group_b_cluster_count: observed.group_b_count,
        group_a_mean: observed.group_a_mean,
        group_b_mean: observed.group_b_mean,
        effect_group_a_minus_group_b: observed.effect,
        studentized_statistic: studentized.value,
        p_value,
        permutations_requested: spec.permutations,
        seed: spec.seed,
        alternative: spec.alternative,
    })
}

fn validate_spec(spec: &ClusterPermutationSpec) -> Result<(), CohortInferenceError> {
    validate_label_pair(
        "cluster group",
        &spec.group_a,
        &spec.group_b,
        "must be distinct exact non-empty labels",
    )?;
    validate_permutation_count(spec.permutations)
}

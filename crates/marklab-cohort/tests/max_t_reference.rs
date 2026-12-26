use marklab_cohort::{
    max_t_multiple_endpoint_blocked_permutation,
    max_t_multiple_endpoint_blocked_step_down_permutation, max_t_multiple_endpoint_permutation,
    max_t_multiple_endpoint_step_down_permutation, InferenceAlternative, InferenceMultiplicity,
    InferenceNullFamily, MaxTCorrection, MaxTPermutationSpec, PatientEndpointVector,
};

mod support;

use support::{
    endpoint_welch, max_t_adjustment, north_south_assignments, north_south_blocks, one_block,
    Shuffles,
};

const NAMESPACE: u64 = 0x6d61_785f_745f_7065;

#[test]
fn max_t_adjustment_and_critical_value_match_a_slow_reference() {
    let patients = [
        ("a-1", "A", [8.0, 4.0, 2.0]),
        ("a-2", "A", [9.0, 7.0, 5.0]),
        ("b-1", "B", [1.0, 2.0, 3.0]),
        ("b-2", "B", [2.0, 3.0, 4.0]),
    ]
    .into_iter()
    .map(|(patient, group, values)| PatientEndpointVector {
        patient_id: patient.into(),
        group: group.into(),
        endpoints: vec!["e1".into(), "e2".into(), "e3".into()],
        values: values.into(),
    })
    .collect::<Vec<_>>();
    let spec = MaxTPermutationSpec {
        group_a: "A".into(),
        group_b: "B".into(),
        permutations: 199,
        seed: 41,
        alpha: 0.05,
    };
    let result = max_t_multiple_endpoint_permutation(&patients, &spec).expect("Max-T result");
    let (adjusted, critical) = slow_reference(
        &patients,
        &spec,
        &one_block(patients.len()),
        MaxTCorrection::SingleStep,
    );
    assert_eq!(
        result
            .endpoints
            .iter()
            .map(|endpoint| endpoint.adjusted_p_value)
            .collect::<Vec<_>>(),
        adjusted
    );
    assert_eq!(result.critical_value, critical);
}

#[test]
fn blocked_max_t_matches_a_patient_id_keyed_slow_reference() {
    let patients = [
        ("a-1", "A", [8.0, 4.0]),
        ("a-2", "A", [9.0, 7.0]),
        ("b-1", "B", [1.0, 2.0]),
        ("b-2", "B", [2.0, 3.0]),
        ("a-3", "A", [7.0, 5.0]),
        ("a-4", "A", [10.0, 8.0]),
        ("b-3", "B", [2.0, 1.0]),
        ("b-4", "B", [3.0, 4.0]),
    ]
    .into_iter()
    .map(|(patient, group, values)| PatientEndpointVector {
        patient_id: patient.into(),
        group: group.into(),
        endpoints: vec!["e1".into(), "e2".into()],
        values: values.into(),
    })
    .collect::<Vec<_>>();
    let assignments = north_south_assignments();
    let spec = MaxTPermutationSpec {
        group_a: "A".into(),
        group_b: "B".into(),
        permutations: 199,
        seed: 41,
        alpha: 0.05,
    };
    let result = max_t_multiple_endpoint_blocked_permutation(&patients, &assignments, &spec)
        .expect("blocked Max-T");
    let (adjusted, critical) = slow_reference(
        &patients,
        &spec,
        &north_south_blocks(),
        MaxTCorrection::SingleStep,
    );
    assert_eq!(
        result
            .endpoints
            .iter()
            .map(|endpoint| endpoint.adjusted_p_value)
            .collect::<Vec<_>>(),
        adjusted
    );
    assert_eq!(result.critical_value, critical);
    assert_eq!(result.inference_design.block_count(), 2);
    assert_eq!(
        result.inference_design.null_family(),
        InferenceNullFamily::PopulationIndependence
    );
    assert_eq!(
        result.inference_design.alternative(),
        InferenceAlternative::TwoSided
    );
    assert_eq!(
        result.inference_design.multiplicity(),
        InferenceMultiplicity::CompleteEndpointFamilyMaxT
    );
}

#[test]
fn step_down_max_t_matches_slow_unblocked_and_blocked_references() {
    let patients = [
        ("a-1", "A", [8.0, 4.0, 2.0]),
        ("a-2", "A", [9.0, 7.0, 5.0]),
        ("b-1", "B", [1.0, 2.0, 3.0]),
        ("b-2", "B", [2.0, 3.0, 4.0]),
        ("a-3", "A", [7.0, 5.0, 2.5]),
        ("a-4", "A", [10.0, 8.0, 4.5]),
        ("b-3", "B", [2.0, 1.0, 3.5]),
        ("b-4", "B", [3.0, 4.0, 4.0]),
    ]
    .into_iter()
    .map(|(patient, group, values)| PatientEndpointVector {
        patient_id: patient.into(),
        group: group.into(),
        endpoints: vec!["strong".into(), "middle".into(), "weak".into()],
        values: values.into(),
    })
    .collect::<Vec<_>>();
    let assignments = north_south_assignments();
    let spec = MaxTPermutationSpec {
        group_a: "A".into(),
        group_b: "B".into(),
        permutations: 199,
        seed: 41,
        alpha: 0.05,
    };

    let unblocked = max_t_multiple_endpoint_step_down_permutation(&patients, &spec)
        .expect("unblocked step-down Max-T");
    let blocked =
        max_t_multiple_endpoint_blocked_step_down_permutation(&patients, &assignments, &spec)
            .expect("blocked step-down Max-T");
    assert_eq!(
        endpoint_p_values(&unblocked.endpoints),
        slow_reference(
            &patients,
            &spec,
            &one_block(patients.len()),
            MaxTCorrection::StepDown
        )
        .0
    );
    assert_eq!(
        endpoint_p_values(&blocked.endpoints),
        slow_reference(
            &patients,
            &spec,
            &north_south_blocks(),
            MaxTCorrection::StepDown
        )
        .0
    );
    assert_eq!(blocked.inference_design.block_count(), 2);
}

fn endpoint_p_values(endpoints: &[marklab_cohort::MaxTEndpointResult]) -> Vec<f64> {
    endpoints
        .iter()
        .map(|endpoint| endpoint.adjusted_p_value)
        .collect()
}

fn slow_reference(
    patients: &[PatientEndpointVector],
    spec: &MaxTPermutationSpec,
    blocks: &[Vec<usize>],
    correction: MaxTCorrection,
) -> (Vec<f64>, f64) {
    let observed_labels = patients
        .iter()
        .map(|patient| patient.group == spec.group_a)
        .collect::<Vec<_>>();
    let shuffles = Shuffles {
        namespace: NAMESPACE,
        seed: spec.seed,
        permutations: spec.permutations,
        blocks,
    };
    let null_rows = shuffles
        .labels(&observed_labels)
        .map(|labels| endpoint_welch(patients, &labels))
        .collect::<Vec<_>>();
    max_t_adjustment(
        &endpoint_welch(patients, &observed_labels),
        &null_rows,
        correction,
        spec.alpha,
    )
}

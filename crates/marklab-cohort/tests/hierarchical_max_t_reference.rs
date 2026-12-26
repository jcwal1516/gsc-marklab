use marklab_cohort::{
    hierarchical_gatekeeping_max_t, InferenceMultiplicity, MaxTCorrection, MaxTPermutationSpec,
    OrderedEndpointFamily, PatientEndpointVector,
};

mod support;

use support::{endpoint_welch, max_t_adjustment, one_block, Shuffles};

const NAMESPACE: u64 = 0x6869_6572_6d61_7874;

#[test]
fn hierarchical_gatekeeping_matches_independent_local_max_t_oracles() {
    let patients = patients();
    let families = families();
    let spec = spec();
    for correction in [MaxTCorrection::SingleStep, MaxTCorrection::StepDown] {
        let result = hierarchical_gatekeeping_max_t(&patients, &families, &spec, correction)
            .expect("hierarchical result");
        let reference = slow_reference(&patients, &families, &spec, correction);
        assert_eq!(
            result.inference_design.multiplicity(),
            InferenceMultiplicity::OrderedFamilyGatekeepingMaxT
        );
        assert_eq!(result.opened_family_count, reference.opened_family_count);
        for (actual, expected) in result.families.iter().zip(reference.families) {
            assert_eq!(actual.opened, expected.opened);
            assert_eq!(actual.all_endpoints_rejected, expected.all_rejected);
            assert_eq!(actual.critical_value, expected.critical_value);
            assert_eq!(
                actual
                    .endpoints
                    .iter()
                    .map(|endpoint| endpoint.local_adjusted_p_value)
                    .collect::<Vec<_>>(),
                expected.adjusted_p_values
            );
            assert_eq!(
                actual
                    .endpoints
                    .iter()
                    .map(|endpoint| endpoint.rejected)
                    .collect::<Vec<_>>(),
                expected.rejected
            );
        }
    }
}

#[test]
fn primary_failure_closes_descendants_and_invalid_partitions_fail() {
    let mut closed_patients = patients();
    for (index, patient) in closed_patients.iter_mut().enumerate() {
        patient.values[1] = (index % 4) as f64;
    }
    let result = hierarchical_gatekeeping_max_t(
        &closed_patients,
        &families(),
        &spec(),
        MaxTCorrection::StepDown,
    )
    .expect("closed hierarchy");
    assert!(result.families[0].opened);
    assert!(!result.families[0].all_endpoints_rejected);
    assert!(!result.families[1].opened);
    assert!(result.families[1]
        .endpoints
        .iter()
        .all(|endpoint| !endpoint.rejected));

    let mut overlap = families();
    overlap[1].endpoints[0] = "response".into();
    assert!(hierarchical_gatekeeping_max_t(
        &patients(),
        &overlap,
        &spec(),
        MaxTCorrection::SingleStep
    )
    .is_err());
    assert!(hierarchical_gatekeeping_max_t(
        &patients(),
        &families()[..1],
        &spec(),
        MaxTCorrection::SingleStep
    )
    .is_err());
}

fn patients() -> Vec<PatientEndpointVector> {
    [
        ("a1", "A", [8.0, 7.0, 5.0]),
        ("a2", "A", [9.0, 8.0, 6.0]),
        ("a3", "A", [10.0, 9.0, 7.0]),
        ("a4", "A", [11.0, 10.0, 8.0]),
        ("b1", "B", [1.0, 1.5, 4.0]),
        ("b2", "B", [2.0, 2.5, 4.5]),
        ("b3", "B", [3.0, 3.5, 5.0]),
        ("b4", "B", [4.0, 4.5, 5.5]),
    ]
    .into_iter()
    .map(|(patient_id, group, values)| PatientEndpointVector {
        patient_id: patient_id.into(),
        group: group.into(),
        endpoints: vec!["response".into(), "stability".into(), "mechanism".into()],
        values: values.into(),
    })
    .collect()
}

fn families() -> Vec<OrderedEndpointFamily> {
    vec![
        OrderedEndpointFamily {
            family: "primary".into(),
            endpoints: vec!["response".into(), "stability".into()],
        },
        OrderedEndpointFamily {
            family: "secondary".into(),
            endpoints: vec!["mechanism".into()],
        },
    ]
}

fn spec() -> MaxTPermutationSpec {
    MaxTPermutationSpec {
        group_a: "A".into(),
        group_b: "B".into(),
        permutations: 199,
        seed: 43,
        alpha: 0.2,
    }
}

struct Reference {
    families: Vec<FamilyReference>,
    opened_family_count: usize,
}

struct FamilyReference {
    opened: bool,
    all_rejected: bool,
    critical_value: f64,
    adjusted_p_values: Vec<f64>,
    rejected: Vec<bool>,
}

fn slow_reference(
    patients: &[PatientEndpointVector],
    families: &[OrderedEndpointFamily],
    spec: &MaxTPermutationSpec,
    correction: MaxTCorrection,
) -> Reference {
    let observed_labels = patients
        .iter()
        .map(|patient| patient.group == spec.group_a)
        .collect::<Vec<_>>();
    let shuffles = Shuffles {
        namespace: NAMESPACE,
        seed: spec.seed,
        permutations: spec.permutations,
        blocks: &one_block(patients.len()),
    };
    let observed = endpoint_welch(patients, &observed_labels);
    let null_rows = shuffles
        .labels(&observed_labels)
        .map(|labels| endpoint_welch(patients, &labels))
        .collect::<Vec<_>>();
    let mut offset = 0usize;
    let mut opened = true;
    let mut family_results = Vec::new();
    for family in families {
        let endpoints = offset..(offset + family.endpoints.len());
        let family_null = null_rows
            .iter()
            .map(|row| row[endpoints.clone()].to_vec())
            .collect::<Vec<_>>();
        let (adjusted, critical_value) =
            max_t_adjustment(&observed[endpoints], &family_null, correction, spec.alpha);
        let rejected = adjusted
            .iter()
            .map(|p_value| opened && *p_value <= spec.alpha)
            .collect::<Vec<_>>();
        let all_rejected = opened && rejected.iter().all(|value| *value);
        family_results.push(FamilyReference {
            opened,
            all_rejected,
            critical_value,
            adjusted_p_values: adjusted,
            rejected,
        });
        opened = all_rejected;
        offset += family.endpoints.len();
    }
    let opened_family_count = family_results.iter().filter(|family| family.opened).count();
    Reference {
        families: family_results,
        opened_family_count,
    }
}

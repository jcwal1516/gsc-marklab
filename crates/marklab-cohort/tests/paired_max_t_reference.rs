use marklab_cohort::{
    paired_max_t_permutation, CohortInferenceError, InferenceAlternative, InferenceMultiplicity,
    InferenceNullFamily, InferencePermutationUnit, MaxTCorrection, PairedMaxTPermutationSpec,
    PairedPatientEndpointVector,
};

mod support;

use support::{max_t_adjustment, random_signs, signed, studentized};

const NAMESPACE: u64 = 0x7061_6972_6d61_7874;

#[test]
fn paired_single_step_and_step_down_max_t_match_a_slow_vector_sign_oracle() {
    let records = records();
    let mut shuffled = records.clone();
    shuffled.sort_by(|a, b| (&b.condition, &b.patient_id).cmp(&(&a.condition, &a.patient_id)));
    for correction in [MaxTCorrection::SingleStep, MaxTCorrection::StepDown] {
        let spec = spec(correction);
        let result = paired_max_t_permutation(&shuffled, &spec).expect("paired Max-T");
        let (adjusted, critical) = slow_reference(&records, &spec);
        assert_eq!(
            result
                .endpoints
                .iter()
                .map(|endpoint| endpoint.adjusted_p_value)
                .collect::<Vec<_>>(),
            adjusted
        );
        assert_eq!(result.critical_value, critical);
        assert_eq!(
            result.inference_design.alternative(),
            InferenceAlternative::TwoSided
        );
        assert_eq!(
            result.inference_design.null_family(),
            InferenceNullFamily::PairedSignFlip
        );
        assert_eq!(
            result.inference_design.multiplicity(),
            InferenceMultiplicity::CompleteEndpointFamilyMaxT
        );
        assert_eq!(
            result.inference_design.permutation_unit(),
            InferencePermutationUnit::CompletePatientPairDifferenceVector
        );
    }
}

#[test]
fn zero_spread_sign_flip_replicates_exceed_every_observed_statistic() {
    // Flipping equal magnitudes to one sign gives an infinite statistic.
    let flat = [2.0, -2.0, 2.0, 2.0, -2.0, 2.0, 2.0, -2.0];
    let shift = [1.0, 2.0, 4.0, 3.0, 1.0, 4.0, 2.0, 3.0];
    let records = difference_records(&[("flat", &flat), ("shift", &shift)]);
    for correction in [MaxTCorrection::SingleStep, MaxTCorrection::StepDown] {
        let spec = PairedMaxTPermutationSpec {
            permutations: 999,
            ..spec(correction)
        };
        let result = paired_max_t_permutation(&records, &spec)
            .expect("a zero-spread replicate is scored, not an error");
        let (adjusted, critical) = slow_reference(&records, &spec);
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

    // With two pairs half of all sign flips have no spread, so the critical value is infinite.
    let two_pairs = difference_records(&[("flat", &[2.0, -2.0])]);
    assert!(matches!(
        paired_max_t_permutation(&two_pairs, &spec(MaxTCorrection::SingleStep)),
        Err(CohortInferenceError::NumericalFailure(message))
            if message.contains("critical value")
    ));
}

fn difference_records(endpoints: &[(&str, &[f64])]) -> Vec<PairedPatientEndpointVector> {
    let names = endpoints
        .iter()
        .map(|(name, _)| (*name).to_owned())
        .collect::<Vec<_>>();
    (0..endpoints[0].1.len())
        .flat_map(|pair| {
            let base = pair as f64 + 1.0;
            let condition_a = PairedPatientEndpointVector {
                patient_id: format!("p-{}", pair + 1),
                condition: "A".into(),
                endpoints: names.clone(),
                values: vec![base; endpoints.len()],
            };
            let condition_b = PairedPatientEndpointVector {
                condition: "B".into(),
                values: endpoints
                    .iter()
                    .map(|(_, differences)| base + differences[pair])
                    .collect(),
                ..condition_a.clone()
            };
            [condition_a, condition_b]
        })
        .collect()
}

#[test]
fn paired_max_t_rejects_an_incomplete_endpoint_family() {
    let mut incomplete = records();
    incomplete[1].endpoints.pop();
    incomplete[1].values.pop();
    assert!(matches!(
        paired_max_t_permutation(&incomplete, &spec(MaxTCorrection::SingleStep)),
        Err(CohortInferenceError::InvalidInput(message))
            if message.contains("exact complete paired endpoint family")
    ));
}

fn records() -> Vec<PairedPatientEndpointVector> {
    [
        ("p-1", [1.0, 4.0, 2.0], [3.0, 5.0, 2.5]),
        ("p-2", [2.0, 3.0, 5.0], [5.0, 5.0, 5.5]),
        ("p-3", [3.0, 2.0, 3.0], [7.0, 5.0, 4.0]),
        ("p-4", [4.0, 1.0, 4.0], [9.0, 5.0, 4.5]),
    ]
    .into_iter()
    .flat_map(|(patient, a, b)| {
        [
            PairedPatientEndpointVector {
                patient_id: patient.into(),
                condition: "A".into(),
                endpoints: vec!["middle".into(), "strong".into(), "weak".into()],
                values: vec![a[1], a[0], a[2]],
            },
            PairedPatientEndpointVector {
                patient_id: patient.into(),
                condition: "B".into(),
                endpoints: vec!["middle".into(), "strong".into(), "weak".into()],
                values: vec![b[1], b[0], b[2]],
            },
        ]
    })
    .collect()
}

fn spec(correction: MaxTCorrection) -> PairedMaxTPermutationSpec {
    PairedMaxTPermutationSpec {
        condition_a: "A".into(),
        condition_b: "B".into(),
        permutations: 199,
        seed: 23,
        alpha: 0.05,
        correction,
    }
}

fn slow_reference(
    records: &[PairedPatientEndpointVector],
    spec: &PairedMaxTPermutationSpec,
) -> (Vec<f64>, f64) {
    let pair_count = records.len() / 2;
    let endpoint_count = records[0].values.len();
    let differences = (0..endpoint_count)
        .map(|endpoint| {
            (0..pair_count)
                .map(|pair| {
                    records[2 * pair + 1].values[endpoint] - records[2 * pair].values[endpoint]
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let observed = differences
        .iter()
        .map(|values| studentized(values))
        .collect::<Vec<_>>();
    let null_rows = (0..spec.permutations)
        .map(|replicate| {
            let signs = random_signs(spec.seed, NAMESPACE, replicate, pair_count);
            differences
                .iter()
                .map(|values| studentized(&signed(values, &signs)))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    max_t_adjustment(&observed, &null_rows, spec.correction, spec.alpha)
}

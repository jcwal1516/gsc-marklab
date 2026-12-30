use marklab_cohort::{
    paired_patient_permutation_test, InferenceNullFamily, InferencePermutationUnit,
    PairedPatientEndpoint, PairedPatientPermutationSpec, PermutationAlternative,
};

mod support;

use support::{random_signs, signed, studentized, Tails};

const NAMESPACE: u64 = 0x7061_6972_5f73_6967;

fn paired_records(differences: &[f64]) -> Vec<PairedPatientEndpoint> {
    differences
        .iter()
        .enumerate()
        .flat_map(|(index, difference)| {
            let patient_id = format!("p-{}", index + 1);
            [
                PairedPatientEndpoint {
                    patient_id: patient_id.clone(),
                    condition: "A".into(),
                    endpoint: index as f64 + 1.0,
                },
                PairedPatientEndpoint {
                    patient_id,
                    condition: "B".into(),
                    endpoint: index as f64 + 1.0 + difference,
                },
            ]
        })
        .collect()
}

#[test]
fn zero_spread_sign_flip_replicates_count_as_infinitely_extreme() {
    // Flipping equal magnitudes to one sign yields zero spread and a signed infinite
    // studentized mean.
    for differences in [&[2.0, -2.0][..], &[2.0, 2.0, 2.0, -2.0]] {
        let records = paired_records(differences);
        for alternative in [
            PermutationAlternative::Less,
            PermutationAlternative::Greater,
            PermutationAlternative::TwoSided,
        ] {
            let spec = PairedPatientPermutationSpec {
                condition_a: "A".into(),
                condition_b: "B".into(),
                permutations: 199,
                seed: 23,
                alternative,
            };
            let result = paired_patient_permutation_test(&records, &spec)
                .expect("a zero-spread replicate is scored, not an error");
            assert_eq!(result.p_value, slow_reference_p_value(differences, &spec));
        }
    }
}

#[test]
fn sign_flips_that_tie_in_exact_arithmetic_count_in_both_tails() {
    // Every flip keeps the sum of squares, so the statistic orders flips by their signed sum.
    let tenths = [1, 2, 3, 4, -5, 6];
    let baselines = [7.3, 1.1, 40.7, 2.9, 3.3, 0.6];
    let records = tenths
        .iter()
        .zip(baselines)
        .enumerate()
        .flat_map(|(index, (difference, baseline))| {
            let patient_id = format!("p-{index}");
            [
                PairedPatientEndpoint {
                    patient_id: patient_id.clone(),
                    condition: "A".into(),
                    endpoint: baseline,
                },
                PairedPatientEndpoint {
                    patient_id,
                    condition: "B".into(),
                    endpoint: baseline + *difference as f64 / 10.0,
                },
            ]
        })
        .collect::<Vec<_>>();
    for alternative in [
        PermutationAlternative::Less,
        PermutationAlternative::Greater,
        PermutationAlternative::TwoSided,
    ] {
        let spec = PairedPatientPermutationSpec {
            condition_a: "A".into(),
            condition_b: "B".into(),
            permutations: 999,
            seed: 23,
            alternative,
        };
        let null = (0..spec.permutations).map(|replicate| {
            let signs = random_signs(spec.seed, NAMESPACE, replicate, tenths.len());
            let sum = tenths
                .iter()
                .zip(signs)
                .map(|(difference, sign)| difference * sign as i128)
                .sum();
            (sum, 1)
        });
        assert_eq!(
            paired_patient_permutation_test(&records, &spec)
                .expect("paired result")
                .p_value,
            Tails::count_exact((tenths.iter().sum(), 1), null).p_value(alternative),
            "{alternative:?}"
        );
    }
}

#[test]
fn paired_sign_flip_matches_a_slow_reference() {
    let differences = [2.0, 3.0, 4.0, 5.0];
    let records = paired_records(&differences);
    let spec = PairedPatientPermutationSpec {
        condition_a: "A".into(),
        condition_b: "B".into(),
        permutations: 199,
        seed: 23,
        alternative: PermutationAlternative::Greater,
    };

    let result = paired_patient_permutation_test(&records, &spec).expect("paired result");
    assert_eq!(result.p_value, slow_reference_p_value(&differences, &spec));
    assert_eq!(
        result.inference_design.null_family(),
        InferenceNullFamily::PairedSignFlip
    );
    assert_eq!(
        result.inference_design.permutation_unit(),
        InferencePermutationUnit::CompletePatientPairDifference
    );
    assert_eq!(result.inference_design.alternative(), spec.alternative);
}

fn slow_reference_p_value(differences: &[f64], spec: &PairedPatientPermutationSpec) -> f64 {
    let null = (0..spec.permutations).map(|replicate| {
        let signs = random_signs(spec.seed, NAMESPACE, replicate, differences.len());
        studentized(&signed(differences, &signs))
    });
    Tails::count(studentized(differences), null).p_value(spec.alternative)
}

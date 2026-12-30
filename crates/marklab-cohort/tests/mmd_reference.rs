use marklab_cohort::{
    patient_level_blocked_mmd, patient_level_mmd, Fingerprint, InferenceAnalysisLevel,
    InferenceNullFamily, InferencePermutationUnit, MmdEstimator, MmdKernel, MmdPermutationSpec,
    PatientExchangeabilityBlock, PermutationAlternative,
};

mod support;

use support::{north_south_assignments, north_south_blocks, one_block, Shuffles, Tails};

const NAMESPACE: u64 = 0x6d6d_645f_7065_726d;

#[test]
fn linear_and_rbf_mmd_match_a_slow_reference() {
    let fingerprints = [
        ("a-1", "A", [3.0, 1.0]),
        ("a-2", "A", [5.0, 2.0]),
        ("b-1", "B", [0.0, 0.0]),
        ("b-2", "B", [1.0, 1.0]),
    ]
    .into_iter()
    .map(|(patient, group, values)| Fingerprint {
        patient_id: patient.into(),
        group: group.into(),
        features: vec!["x".into(), "y".into()],
        values: values.into(),
    })
    .collect::<Vec<_>>();
    for kernel in [MmdKernel::Linear, MmdKernel::Rbf { bandwidth: 2.0 }] {
        let spec = MmdPermutationSpec {
            group_a: "A".into(),
            group_b: "B".into(),
            kernel,
            estimator: MmdEstimator::Unbiased,
            permutations: 199,
            seed: 47,
        };
        let result = patient_level_mmd(&fingerprints, &spec).expect("MMD result");
        let (observed, p_value) =
            slow_reference(&fingerprints, &spec, &one_block(fingerprints.len()));
        assert!((result.mmd_squared - observed).abs() < 1e-14);
        assert_eq!(result.p_value, p_value);
    }
}

#[test]
fn splits_that_tie_in_exact_arithmetic_count_as_extreme() {
    // With a linear kernel and the diagonal, MMD is the squared difference of group means.
    // The offset makes it a small difference of large kernel sums.
    let hundredths = [
        100_010, 100_070, 100_050, 100_030, 100_020, 100_080, 100_060, 100_040,
    ];
    let fingerprints = hundredths
        .iter()
        .enumerate()
        .map(|(index, value)| Fingerprint {
            patient_id: format!("p-{index}"),
            group: if index < 4 { "A" } else { "B" }.into(),
            features: vec!["x".into()],
            values: vec![*value as f64 / 100.0],
        })
        .collect::<Vec<_>>();
    let squared_difference = |labels: &[bool]| {
        let difference = hundredths
            .iter()
            .zip(labels)
            .map(|(value, in_a)| if *in_a { *value } else { -value })
            .sum::<i128>();
        (difference * difference, 1)
    };
    let observed_labels = (0..8).map(|index| index < 4).collect::<Vec<_>>();
    let spec = MmdPermutationSpec {
        group_a: "A".into(),
        group_b: "B".into(),
        kernel: MmdKernel::Linear,
        estimator: MmdEstimator::Biased,
        permutations: 999,
        seed: 47,
    };
    let shuffles = Shuffles {
        namespace: NAMESPACE,
        seed: spec.seed,
        permutations: spec.permutations,
        blocks: &one_block(8),
    };
    let null = shuffles
        .labels(&observed_labels)
        .map(|labels| squared_difference(&labels));
    assert_eq!(
        patient_level_mmd(&fingerprints, &spec)
            .expect("MMD result")
            .p_value,
        Tails::count_exact(squared_difference(&observed_labels), null)
            .p_value(PermutationAlternative::Greater)
    );
}

#[test]
fn rbf_splits_that_tie_in_exact_arithmetic_count_as_extreme() {
    // Each split weights the kernel at every squared distance by an integer. Exponentials of
    // distinct rationals are linearly independent over the rationals, so two splits tie exactly
    // when all their weights agree.
    let tenths = [7_i32, 3, 8, 5, 1, 4, 2, 6];
    let fingerprints = tenths
        .iter()
        .enumerate()
        .map(|(index, value)| Fingerprint {
            patient_id: format!("p-{index}"),
            group: if index < 4 { "A" } else { "B" }.into(),
            features: vec!["x".into()],
            values: vec![f64::from(*value) / 10.0],
        })
        .collect::<Vec<_>>();
    for (estimator, within, between) in [
        (MmdEstimator::Biased, 1, 1),
        // Twelve ordered pairs within each group against sixteen between them.
        (MmdEstimator::Unbiased, 4, 3),
    ] {
        let split = |labels: &[bool]| {
            let mut weights = [0_i32; 8];
            for left in 0..8 {
                for right in 0..8 {
                    let steps = (tenths[left] - tenths[right]).unsigned_abs() as usize;
                    if steps > 0 {
                        weights[steps] += if labels[left] == labels[right] {
                            within
                        } else {
                            -between
                        };
                    }
                }
            }
            let value = weights
                .iter()
                .enumerate()
                .map(|(steps, weight)| {
                    let distance = steps as f64 / 10.0;
                    f64::from(*weight) * (-distance * distance / (2.0 * 0.3 * 0.3)).exp()
                })
                .sum::<f64>();
            (weights, value)
        };
        let observed_labels = (0..8).map(|index| index < 4).collect::<Vec<_>>();
        let observed = split(&observed_labels);
        let spec = MmdPermutationSpec {
            group_a: "A".into(),
            group_b: "B".into(),
            kernel: MmdKernel::Rbf { bandwidth: 0.3 },
            estimator,
            permutations: 999,
            seed: 47,
        };
        let shuffles = Shuffles {
            namespace: NAMESPACE,
            seed: spec.seed,
            permutations: spec.permutations,
            blocks: &one_block(8),
        };
        let extreme = shuffles
            .labels(&observed_labels)
            .map(|labels| split(&labels))
            .filter(|(weights, value)| {
                let tied = *weights == observed.0;
                assert!(tied || (value - observed.1).abs() > 1e-6);
                tied || *value > observed.1
            })
            .count();
        assert_eq!(
            patient_level_mmd(&fingerprints, &spec)
                .expect("MMD result")
                .p_value,
            (extreme as f64 + 1.0) / 1000.0,
            "{estimator:?}"
        );
    }
}

#[test]
fn blocked_mmd_matches_a_patient_id_keyed_slow_reference() {
    let fingerprints = blocked_fingerprints();
    let assignments = north_south_assignments();
    let spec = MmdPermutationSpec {
        group_a: "A".into(),
        group_b: "B".into(),
        kernel: MmdKernel::Linear,
        estimator: MmdEstimator::Unbiased,
        permutations: 199,
        seed: 47,
    };
    let blocked =
        patient_level_blocked_mmd(&fingerprints, &assignments, &spec).expect("blocked MMD result");
    let (observed, p_value) = slow_reference(&fingerprints, &spec, &north_south_blocks());

    assert!((blocked.result.mmd_squared - observed).abs() < 1e-14);
    assert_eq!(blocked.result.p_value, p_value);
    assert_eq!(
        blocked.design.analysis_level(),
        InferenceAnalysisLevel::Patient
    );
    assert_eq!(
        blocked.design.null_family(),
        InferenceNullFamily::PopulationIndependence
    );
    assert_eq!(
        blocked.design.permutation_unit(),
        InferencePermutationUnit::PatientLabel
    );
    assert_eq!(blocked.design.block_count(), 2);
    assert_eq!(blocked.design.unit_count(), 8);
}

#[test]
fn blocked_mmd_rejects_incomplete_duplicate_foreign_and_confounded_assignments() {
    let fingerprints = blocked_fingerprints();
    let spec = MmdPermutationSpec {
        group_a: "A".into(),
        group_b: "B".into(),
        kernel: MmdKernel::Linear,
        estimator: MmdEstimator::Unbiased,
        permutations: 19,
        seed: 47,
    };
    let incomplete = &north_south_assignments()[1..];
    assert!(patient_level_blocked_mmd(&fingerprints, incomplete, &spec).is_err());

    let mut duplicate = north_south_assignments();
    duplicate[0] = duplicate[1].clone();
    assert!(patient_level_blocked_mmd(&fingerprints, &duplicate, &spec).is_err());

    let mut foreign = north_south_assignments();
    foreign[0] = PatientExchangeabilityBlock::new("foreign", "north").expect("assignment");
    assert!(patient_level_blocked_mmd(&fingerprints, &foreign, &spec).is_err());

    let confounded = fingerprints
        .iter()
        .map(|fingerprint| {
            PatientExchangeabilityBlock::new(&fingerprint.patient_id, &fingerprint.group)
                .expect("assignment")
        })
        .collect::<Vec<_>>();
    assert!(patient_level_blocked_mmd(&fingerprints, &confounded, &spec).is_err());
}

fn blocked_fingerprints() -> Vec<Fingerprint> {
    [
        ("a-1", "A", 3.0),
        ("a-2", "A", 5.0),
        ("b-1", "B", 0.0),
        ("b-2", "B", 1.0),
        ("a-3", "A", 4.0),
        ("a-4", "A", 6.0),
        ("b-3", "B", 1.0),
        ("b-4", "B", 2.0),
    ]
    .into_iter()
    .map(|(patient_id, group, value)| Fingerprint {
        patient_id: patient_id.into(),
        group: group.into(),
        features: vec!["x".into()],
        values: vec![value],
    })
    .collect()
}

fn slow_reference(
    fingerprints: &[Fingerprint],
    spec: &MmdPermutationSpec,
    blocks: &[Vec<usize>],
) -> (f64, f64) {
    let n = fingerprints.len();
    let kernel = (0..n)
        .flat_map(|left| {
            (0..n).map(move |right| match spec.kernel {
                MmdKernel::Linear => fingerprints[left]
                    .values
                    .iter()
                    .zip(&fingerprints[right].values)
                    .map(|(a, b)| a * b)
                    .sum(),
                MmdKernel::Rbf { bandwidth } => {
                    let squared_distance = fingerprints[left]
                        .values
                        .iter()
                        .zip(&fingerprints[right].values)
                        .map(|(a, b)| (a - b).powi(2))
                        .sum::<f64>();
                    (-squared_distance / (2.0 * bandwidth.powi(2))).exp()
                }
            })
        })
        .collect::<Vec<_>>();
    let observed_labels = fingerprints
        .iter()
        .map(|fingerprint| fingerprint.group == spec.group_a)
        .collect::<Vec<_>>();
    let observed = mmd(&kernel, n, &observed_labels);
    let shuffles = Shuffles {
        namespace: NAMESPACE,
        seed: spec.seed,
        permutations: spec.permutations,
        blocks,
    };
    let null = shuffles
        .labels(&observed_labels)
        .map(|labels| mmd(&kernel, n, &labels));
    let p_value = Tails::count(observed, null).p_value(PermutationAlternative::Greater);
    (observed, p_value)
}

fn mmd(kernel: &[f64], n: usize, labels: &[bool]) -> f64 {
    let a = labels
        .iter()
        .enumerate()
        .filter_map(|(index, label)| label.then_some(index))
        .collect::<Vec<_>>();
    let b = labels
        .iter()
        .enumerate()
        .filter_map(|(index, label)| (!label).then_some(index))
        .collect::<Vec<_>>();
    let within = |indices: &[usize]| {
        indices
            .iter()
            .flat_map(|left| {
                indices
                    .iter()
                    .filter_map(move |right| (left != right).then_some(kernel[left * n + right]))
            })
            .sum::<f64>()
            / (indices.len() * (indices.len() - 1)) as f64
    };
    let cross = a
        .iter()
        .flat_map(|left| b.iter().map(move |right| kernel[left * n + right]))
        .sum::<f64>()
        / (a.len() * b.len()) as f64;
    within(&a) + within(&b) - 2.0 * cross
}

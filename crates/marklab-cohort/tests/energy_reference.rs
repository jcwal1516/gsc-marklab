use marklab_cohort::{
    patient_level_blocked_energy_distance, patient_level_energy_distance, EnergyDistanceSpec,
    EnergyMetric, Fingerprint, InferenceNullFamily, PermutationAlternative,
};

mod support;

use support::{north_south_assignments, north_south_blocks, one_block, Shuffles, Tails};

const NAMESPACE: u64 = 0x656e_6572_6779_5f70;

#[test]
fn euclidean_energy_matches_a_slow_reference() {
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
    let spec = EnergyDistanceSpec {
        group_a: "A".into(),
        group_b: "B".into(),
        metric: EnergyMetric::Euclidean,
        permutations: 199,
        seed: 53,
    };
    let result = patient_level_energy_distance(&fingerprints, &spec).expect("energy result");
    let (observed, p_value) = slow_reference(&fingerprints, &spec, &one_block(fingerprints.len()));
    assert!((result.energy_distance - observed).abs() < 1e-14);
    assert_eq!(result.p_value, p_value);
}

#[test]
fn blocked_energy_matches_a_patient_id_keyed_slow_reference() {
    let fingerprints = [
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
    .collect::<Vec<_>>();
    let assignments = north_south_assignments();
    let spec = EnergyDistanceSpec {
        group_a: "A".into(),
        group_b: "B".into(),
        metric: EnergyMetric::Euclidean,
        permutations: 199,
        seed: 53,
    };
    let blocked = patient_level_blocked_energy_distance(&fingerprints, &assignments, &spec)
        .expect("blocked energy result");
    let (observed, p_value) = slow_reference(&fingerprints, &spec, &north_south_blocks());

    assert!((blocked.result.energy_distance - observed).abs() < 1e-14);
    assert_eq!(blocked.result.p_value, p_value);
    assert_eq!(
        blocked.design.null_family(),
        InferenceNullFamily::PopulationIndependence
    );
    assert_eq!(blocked.design.block_count(), 2);
    assert_eq!(blocked.design.unit_count(), 8);
}

#[test]
fn splits_that_tie_in_exact_arithmetic_count_as_extreme() {
    for (hundredths, tied_or_larger) in [
        ([10, 23, 37, 113, 129, 141], 2),
        ([30, 70, 90, 210, 230, 270], 2),
        ([11, 52, 98, 77, 131, 164], 4),
        ([540, 540, 800, 160, 200, 230], 2),
    ] {
        let fingerprints = hundredths
            .iter()
            .enumerate()
            .map(|(index, value)| Fingerprint {
                patient_id: format!("p-{index}"),
                group: if index < 3 { "A" } else { "B" }.into(),
                features: vec!["x".into()],
                values: vec![*value as f64 / 100.0],
            })
            .collect::<Vec<_>>();
        let observed_labels = [true, true, true, false, false, false];
        let observed = energy_ninths(&hundredths, &observed_labels);
        let splits = (0_u32..64)
            .filter(|split| split.count_ones() == 3)
            .map(|split| (0..6).map(|bit| split >> bit & 1 == 1).collect::<Vec<_>>());
        assert_eq!(
            splits
                .filter(|labels| energy_ninths(&hundredths, labels) >= observed)
                .count(),
            tied_or_larger
        );
        for seed in 1..=4 {
            let spec = EnergyDistanceSpec {
                group_a: "A".into(),
                group_b: "B".into(),
                metric: EnergyMetric::Euclidean,
                permutations: 999,
                seed,
            };
            let shuffles = Shuffles {
                namespace: NAMESPACE,
                seed,
                permutations: spec.permutations,
                blocks: &one_block(6),
            };
            let null = shuffles
                .labels(&observed_labels)
                .map(|labels| (energy_ninths(&hundredths, &labels), 1));
            assert_eq!(
                patient_level_energy_distance(&fingerprints, &spec)
                    .expect("energy result")
                    .p_value,
                Tails::count_exact((observed, 1), null).p_value(PermutationAlternative::Greater),
                "{hundredths:?}, seed {seed}"
            );
        }
    }
}

/// Nine times the energy distance of a 3 vs 3 split, in the integer units of `values`.
fn energy_ninths(values: &[i128; 6], labels: &[bool]) -> i128 {
    let mut total = 0;
    for (left, in_a) in values.iter().zip(labels) {
        for (right, right_in_a) in values.iter().zip(labels) {
            let distance = (left - right).abs();
            total += if in_a == right_in_a {
                -distance
            } else {
                distance
            };
        }
    }
    total
}

fn slow_reference(
    fingerprints: &[Fingerprint],
    spec: &EnergyDistanceSpec,
    blocks: &[Vec<usize>],
) -> (f64, f64) {
    let n = fingerprints.len();
    let distances = (0..n)
        .flat_map(|left| {
            (0..n).map(move |right| {
                fingerprints[left]
                    .values
                    .iter()
                    .zip(&fingerprints[right].values)
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f64>()
                    .sqrt()
            })
        })
        .collect::<Vec<_>>();
    let observed_labels = fingerprints
        .iter()
        .map(|fingerprint| fingerprint.group == spec.group_a)
        .collect::<Vec<_>>();
    let observed = energy(&distances, n, &observed_labels);
    let shuffles = Shuffles {
        namespace: NAMESPACE,
        seed: spec.seed,
        permutations: spec.permutations,
        blocks,
    };
    let null = shuffles
        .labels(&observed_labels)
        .map(|labels| energy(&distances, n, &labels));
    let p_value = Tails::count(observed, null).p_value(PermutationAlternative::Greater);
    (observed, p_value)
}

fn energy(distances: &[f64], n: usize, labels: &[bool]) -> f64 {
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
    let mean = |left: &[usize], right: &[usize]| {
        left.iter()
            .flat_map(|left| right.iter().map(move |right| distances[left * n + right]))
            .sum::<f64>()
            / (left.len() * right.len()) as f64
    };
    2.0 * mean(&a, &b) - mean(&a, &a) - mean(&b, &b)
}

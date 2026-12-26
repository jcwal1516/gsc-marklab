use marklab_cohort::{
    functional_two_sample_blocked_permutation, functional_two_sample_permutation, FunctionalCurve,
    FunctionalPermutationSpec, FunctionalTestStatistic, InferenceNullFamily,
    PermutationAlternative,
};

mod support;

use support::{north_south_assignments, north_south_blocks, one_block, Shuffles, Tails};

const NAMESPACE: u64 = 0x6675_6e63_5f70_6572;

#[test]
fn functional_l2_matches_a_slow_reference() {
    let curves = [
        ("a-1", "A", [2.0, 3.0, 5.0]),
        ("a-2", "A", [4.0, 5.0, 7.0]),
        ("b-1", "B", [0.0, 1.0, 1.0]),
        ("b-2", "B", [1.0, 2.0, 2.0]),
    ]
    .into_iter()
    .map(|(patient, group, values)| FunctionalCurve {
        patient_id: patient.into(),
        group: group.into(),
        axis: vec![0.0, 1.0, 3.0],
        values: values.into(),
    })
    .collect::<Vec<_>>();
    let spec = FunctionalPermutationSpec {
        group_a: "A".into(),
        group_b: "B".into(),
        statistic: FunctionalTestStatistic::L2,
        permutations: 199,
        seed: 31,
    };
    let result = functional_two_sample_permutation(&curves, &spec).expect("functional result");
    assert_eq!(
        result.p_value,
        slow_reference_p_value(&curves, &spec, &one_block(curves.len()))
    );
}

#[test]
fn blocked_functional_l2_matches_a_patient_id_keyed_slow_reference() {
    let curves = [
        ("a-1", "A", [2.0, 3.0, 5.0]),
        ("a-2", "A", [4.0, 5.0, 7.0]),
        ("b-1", "B", [0.0, 1.0, 1.0]),
        ("b-2", "B", [1.0, 2.0, 2.0]),
        ("a-3", "A", [3.0, 4.0, 6.0]),
        ("a-4", "A", [5.0, 6.0, 8.0]),
        ("b-3", "B", [1.0, 2.0, 2.0]),
        ("b-4", "B", [2.0, 3.0, 3.0]),
    ]
    .into_iter()
    .map(|(patient, group, values)| FunctionalCurve {
        patient_id: patient.into(),
        group: group.into(),
        axis: vec![0.0, 1.0, 3.0],
        values: values.into(),
    })
    .collect::<Vec<_>>();
    let assignments = north_south_assignments();
    let spec = FunctionalPermutationSpec {
        group_a: "A".into(),
        group_b: "B".into(),
        statistic: FunctionalTestStatistic::L2,
        permutations: 199,
        seed: 31,
    };
    let blocked = functional_two_sample_blocked_permutation(&curves, &assignments, &spec)
        .expect("blocked functional result");

    assert_eq!(
        blocked.result.p_value,
        slow_reference_p_value(&curves, &spec, &north_south_blocks())
    );
    assert_eq!(
        blocked.design.null_family(),
        InferenceNullFamily::PopulationIndependence
    );
    assert_eq!(blocked.design.block_count(), 2);
    assert_eq!(blocked.design.unit_count(), 8);
}

fn slow_reference_p_value(
    curves: &[FunctionalCurve],
    spec: &FunctionalPermutationSpec,
    blocks: &[Vec<usize>],
) -> f64 {
    let observed_labels = curves
        .iter()
        .map(|curve| curve.group == spec.group_a)
        .collect::<Vec<_>>();
    let shuffles = Shuffles {
        namespace: NAMESPACE,
        seed: spec.seed,
        permutations: spec.permutations,
        blocks,
    };
    let null = shuffles
        .labels(&observed_labels)
        .map(|labels| slow_l2(curves, &labels));
    Tails::count(slow_l2(curves, &observed_labels), null).p_value(PermutationAlternative::Greater)
}

fn slow_l2(curves: &[FunctionalCurve], labels: &[bool]) -> f64 {
    let count_a = labels.iter().filter(|label| **label).count();
    let count_b = labels.len() - count_a;
    let difference = (0..curves[0].axis.len())
        .map(|axis_index| {
            let sum_a = curves
                .iter()
                .zip(labels)
                .filter_map(|(curve, label)| label.then_some(curve.values[axis_index]))
                .sum::<f64>();
            let sum_b = curves
                .iter()
                .zip(labels)
                .filter_map(|(curve, label)| (!label).then_some(curve.values[axis_index]))
                .sum::<f64>();
            sum_a / count_a as f64 - sum_b / count_b as f64
        })
        .collect::<Vec<_>>();
    curves[0]
        .axis
        .windows(2)
        .zip(difference.windows(2))
        .map(|(axis, values)| (axis[1] - axis[0]) * (values[0].powi(2) + values[1].powi(2)) / 2.0)
        .sum()
}

use marklab_cohort::{
    cluster_level_permutation_test, ClusterPatientEndpoint, ClusterPermutationSpec,
    InferenceAnalysisLevel, InferenceNullFamily, InferencePermutationUnit, PermutationAlternative,
};

mod support;

use support::{exact_welch, one_block, welch, Shuffles, Tails};

const NAMESPACE: u64 = 0x636c_7573_7465_725f;

#[test]
fn whole_cluster_permutation_matches_a_slow_reference_and_rejects_broken_hierarchies() {
    let records = records();
    let spec = ClusterPermutationSpec {
        group_a: "A".into(),
        group_b: "B".into(),
        permutations: 199,
        seed: 71,
        alternative: PermutationAlternative::TwoSided,
    };
    let result = cluster_level_permutation_test(&records, &spec).expect("cluster result");
    let values = [2.0, 4.0, 7.0, 1.0, 2.0, 3.0];
    let labels = [true, true, true, false, false, false];
    assert_eq!(result.p_value, slow_p_value(&values, &labels, &spec));
    assert!((result.effect_group_a_minus_group_b - 7.0 / 3.0).abs() < 1e-14);
    assert_eq!(
        result.inference_design.analysis_level(),
        InferenceAnalysisLevel::Cluster
    );
    assert_eq!(
        result.inference_design.null_family(),
        InferenceNullFamily::ClusterLabelPermutation
    );
    assert_eq!(
        result.inference_design.permutation_unit(),
        InferencePermutationUnit::CompleteClusterEndpoint
    );

    let mut duplicate = records.clone();
    duplicate[6].patient_id = "a-1".into();
    assert!(cluster_level_permutation_test(&duplicate, &spec).is_err());

    let mut conflicting = records.clone();
    conflicting[6].cluster_id = "cluster-a1".into();
    assert!(cluster_level_permutation_test(&conflicting, &spec).is_err());

    let too_few_a = records
        .into_iter()
        .filter(|record| record.group == "B" || record.cluster_id == "cluster-a1")
        .collect::<Vec<_>>();
    assert!(cluster_level_permutation_test(&too_few_a, &spec).is_err());
}

#[test]
fn cluster_relabelings_that_tie_in_exact_arithmetic_count_in_both_tails() {
    // Cluster means are the tenths. Their patients straddle them, so each mean carries the
    // rounding error of much larger endpoints.
    let tenths = [7, 3, 8, 5, 1, 4, 2, 6];
    let records = tenths
        .iter()
        .enumerate()
        .flat_map(|(cluster, mean)| {
            [-250.7, 250.7]
                .into_iter()
                .enumerate()
                .map(move |(patient, shift)| ClusterPatientEndpoint {
                    patient_id: format!("p-{cluster}-{patient}"),
                    cluster_id: format!("c-{cluster}"),
                    group: if cluster < 4 { "A" } else { "B" }.into(),
                    endpoint: *mean as f64 / 10.0 + shift,
                })
        })
        .collect::<Vec<_>>();
    let observed_labels = (0..8).map(|cluster| cluster < 4).collect::<Vec<_>>();
    for alternative in [
        PermutationAlternative::Less,
        PermutationAlternative::Greater,
        PermutationAlternative::TwoSided,
    ] {
        let spec = ClusterPermutationSpec {
            group_a: "A".into(),
            group_b: "B".into(),
            permutations: 999,
            seed: 71,
            alternative,
        };
        let shuffles = Shuffles {
            namespace: NAMESPACE,
            seed: spec.seed,
            permutations: spec.permutations,
            blocks: &one_block(8),
        };
        let null = shuffles
            .labels(&observed_labels)
            .map(|labels| exact_welch(&tenths, &labels));
        assert_eq!(
            cluster_level_permutation_test(&records, &spec)
                .expect("cluster result")
                .p_value,
            Tails::count_exact(exact_welch(&tenths, &observed_labels), null).p_value(alternative),
            "{alternative:?}"
        );
    }
}

fn records() -> Vec<ClusterPatientEndpoint> {
    [
        ("a-1", "cluster-a1", "A", 1.0),
        ("a-2", "cluster-a1", "A", 3.0),
        ("a-3", "cluster-a2", "A", 4.0),
        ("a-4", "cluster-a3", "A", 5.0),
        ("a-5", "cluster-a3", "A", 7.0),
        ("a-6", "cluster-a3", "A", 9.0),
        ("b-1", "cluster-b1", "B", 0.0),
        ("b-2", "cluster-b1", "B", 2.0),
        ("b-3", "cluster-b2", "B", 2.0),
        ("b-4", "cluster-b3", "B", 1.0),
        ("b-5", "cluster-b3", "B", 3.0),
        ("b-6", "cluster-b3", "B", 5.0),
    ]
    .into_iter()
    .map(
        |(patient_id, cluster_id, group, endpoint)| ClusterPatientEndpoint {
            patient_id: patient_id.into(),
            cluster_id: cluster_id.into(),
            group: group.into(),
            endpoint,
        },
    )
    .collect()
}

fn slow_p_value(values: &[f64], labels: &[bool], spec: &ClusterPermutationSpec) -> f64 {
    let shuffles = Shuffles {
        namespace: NAMESPACE,
        seed: spec.seed,
        permutations: spec.permutations,
        blocks: &one_block(labels.len()),
    };
    let null = shuffles
        .labels(labels)
        .map(|permuted| welch(values, &permuted));
    Tails::count(welch(values, labels), null).p_value(spec.alternative)
}

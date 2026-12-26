use marklab_cohort::{
    cluster_covariate_matrix_freedman_lane, ClusterCovariatePatientRecord,
    CovariatePermutationSpec, InferenceAnalysisLevel, InferenceNullFamily,
    InferencePermutationUnit, PermutationAlternative,
};

mod support;

use support::{freedman_lane, one_block, Shuffles};

const NAMESPACE: u64 = 0x636c_7573_636f_765f;

#[test]
fn cluster_covariate_result_matches_cluster_qr_fwl_oracle() {
    let records = records();
    let spec = spec();
    let result = cluster_covariate_matrix_freedman_lane(&records, &spec).expect("cluster result");
    let reference = slow_reference(&spec);
    assert!((result.effect_group_a_minus_group_b - reference.0).abs() < 1e-12);
    assert!((result.target_standard_error - reference.1).abs() < 1e-12);
    assert!((result.studentized_statistic - reference.2).abs() < 1e-12);
    assert_eq!(result.p_value, reference.3);
    assert_eq!(result.patient_count, 10);
    assert_eq!(result.cluster_count, 8);
    assert_eq!(result.group_a_cluster_count, 4);
    assert_eq!(result.group_b_cluster_count, 4);
    assert_eq!(
        result.inference_design.analysis_level(),
        InferenceAnalysisLevel::Cluster
    );
    assert_eq!(
        result.inference_design.null_family(),
        InferenceNullFamily::ClusterCovariateResidualPermutation
    );
    assert_eq!(
        result.inference_design.permutation_unit(),
        InferencePermutationUnit::CompleteClusterResidual
    );

    let mut reversed = records.clone();
    reversed.reverse();
    assert_eq!(
        result,
        cluster_covariate_matrix_freedman_lane(&reversed, &spec).expect("reordered result")
    );
    let mut rescaled = records.clone();
    for record in &mut rescaled {
        record.covariates[0] *= 1e100;
        record.covariates[1] *= 1e-100;
    }
    let scaled = cluster_covariate_matrix_freedman_lane(&rescaled, &spec).expect("scaled result");
    assert!(
        (result.effect_group_a_minus_group_b - scaled.effect_group_a_minus_group_b).abs() < 1e-12
    );
    assert_eq!(result.p_value, scaled.p_value);
}

#[test]
fn cluster_covariate_rejects_broken_hierarchy_matrix_and_rank() {
    let mut duplicate = records();
    duplicate[9].patient_id = duplicate[0].patient_id.clone();
    assert!(cluster_covariate_matrix_freedman_lane(&duplicate, &spec()).is_err());

    let mut conflicting = records();
    conflicting[5].cluster_id = "a1".into();
    assert!(matches!(
        cluster_covariate_matrix_freedman_lane(&conflicting, &spec()),
        Err(error) if error.to_string().contains("conflicting group")
    ));

    let mut missing = records();
    missing[0].covariate_names.pop();
    missing[0].covariates.pop();
    assert!(cluster_covariate_matrix_freedman_lane(&missing, &spec()).is_err());

    let mut collinear = records();
    for record in &mut collinear {
        record.covariates[1] = 2.0 * record.covariates[0];
    }
    assert!(matches!(
        cluster_covariate_matrix_freedman_lane(&collinear, &spec()),
        Err(error) if error.to_string().contains("rank deficient")
    ));

    let too_few_a = records()
        .into_iter()
        .filter(|record| record.group == "B" || record.cluster_id == "a1")
        .collect::<Vec<_>>();
    assert!(matches!(
        cluster_covariate_matrix_freedman_lane(&too_few_a, &spec()),
        Err(error) if error.to_string().contains("two independent clusters")
    ));
}

fn records() -> Vec<ClusterCovariatePatientRecord> {
    [
        ("a1-1", "a1", "A", 4.0, -3.0, -1.0),
        ("a1-2", "a1", "A", 6.0, -1.0, 1.0),
        ("a2", "a2", "A", 5.0, -1.0, -1.0),
        ("a3", "a3", "A", 7.0, 1.0, 1.0),
        ("a4", "a4", "A", 7.0, 3.0, -1.0),
        ("b1", "b1", "B", 0.0, -3.0, 1.0),
        ("b2", "b2", "B", 2.0, -1.0, -1.0),
        ("b3", "b3", "B", 2.0, 1.0, 1.0),
        ("b4-1", "b4", "B", 3.0, 2.0, -1.0),
        ("b4-2", "b4", "B", 5.0, 4.0, 1.0),
    ]
    .into_iter()
    .map(
        |(patient_id, cluster_id, group, outcome, age, batch)| ClusterCovariatePatientRecord {
            patient_id: patient_id.into(),
            cluster_id: cluster_id.into(),
            group: group.into(),
            outcome,
            covariate_names: vec!["age".into(), "batch".into()],
            covariates: vec![age, batch],
        },
    )
    .collect()
}

fn spec() -> CovariatePermutationSpec {
    CovariatePermutationSpec {
        group_a: "A".into(),
        group_b: "B".into(),
        permutations: 199,
        seed: 71,
        alternative: PermutationAlternative::TwoSided,
    }
}

fn slow_reference(spec: &CovariatePermutationSpec) -> (f64, f64, f64, f64) {
    let summaries = [
        (5.0, -2.0, 0.0, 1.0),
        (5.0, -1.0, -1.0, 1.0),
        (7.0, 1.0, 1.0, 1.0),
        (7.0, 3.0, -1.0, 1.0),
        (0.0, -3.0, 1.0, 0.0),
        (2.0, -1.0, -1.0, 0.0),
        (2.0, 1.0, 1.0, 0.0),
        (4.0, 3.0, 0.0, 0.0),
    ];
    let nuisance = summaries
        .iter()
        .map(|(_, age, batch, _)| vec![1.0, *age, *batch])
        .collect::<Vec<_>>();
    let outcome = summaries
        .iter()
        .map(|(outcome, _, _, _)| *outcome)
        .collect::<Vec<_>>();
    let group = summaries
        .iter()
        .map(|(_, _, _, group)| *group)
        .collect::<Vec<_>>();
    let shuffles = Shuffles {
        namespace: NAMESPACE,
        seed: spec.seed,
        permutations: spec.permutations,
        blocks: &one_block(summaries.len()),
    };
    freedman_lane(&nuisance, &group, &outcome, &shuffles)
}

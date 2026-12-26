use marklab_cohort::{
    patient_blocked_covariate_freedman_lane, patient_covariate_freedman_lane,
    CovariatePatientRecord, CovariatePermutationSpec, InferenceAlternative, InferenceNullFamily,
    InferencePermutationUnit, PatientExchangeabilityBlock, PermutationAlternative,
};

mod support;

use support::{freedman_lane, Shuffles};

const NAMESPACE: u64 = 0x636f_765f_666c_706d;

#[test]
fn patient_covariate_freedman_lane_matches_an_independent_fwl_reference() {
    let records = records();
    let spec = CovariatePermutationSpec {
        group_a: "A".into(),
        group_b: "B".into(),
        permutations: 199,
        seed: 47,
        alternative: PermutationAlternative::TwoSided,
    };
    let result = patient_covariate_freedman_lane(&records, &spec).expect("result");
    let mut reversed = records.clone();
    reversed.reverse();
    assert_eq!(
        result,
        patient_covariate_freedman_lane(&reversed, &spec).expect("reordered result")
    );
    let mut rescaled = records.clone();
    for record in &mut rescaled {
        record.covariate *= 1e100;
    }
    let rescaled_result =
        patient_covariate_freedman_lane(&rescaled, &spec).expect("rescaled covariate result");
    assert!(
        (result.effect_group_a_minus_group_b - rescaled_result.effect_group_a_minus_group_b).abs()
            < 1e-12
    );
    assert!((result.studentized_statistic - rescaled_result.studentized_statistic).abs() < 1e-12);
    assert_eq!(result.p_value, rescaled_result.p_value);
    let reference = slow_reference(&records, &spec, &[(0..records.len()).collect::<Vec<_>>()]);
    assert!((result.effect_group_a_minus_group_b - reference.0).abs() < 1e-12);
    assert!((result.target_standard_error - reference.1).abs() < 1e-12);
    assert!((result.studentized_statistic - reference.2).abs() < 1e-12);
    assert_eq!(result.p_value, reference.3);
    assert_eq!(
        result.inference_design.null_family(),
        InferenceNullFamily::CovariateConditionalResidualPermutation
    );
    assert_eq!(
        result.inference_design.permutation_unit(),
        InferencePermutationUnit::CompletePatientResidual
    );
    assert_eq!(
        result.inference_design.alternative(),
        InferenceAlternative::TwoSided
    );
}

#[test]
fn blocked_patient_covariate_freedman_lane_matches_restricted_residual_oracle() {
    let records = records();
    let spec = CovariatePermutationSpec {
        group_a: "A".into(),
        group_b: "B".into(),
        permutations: 199,
        seed: 47,
        alternative: PermutationAlternative::TwoSided,
    };
    let mut assignments = records
        .iter()
        .map(|record| {
            let number = record.patient_id[2..].parse::<usize>().expect("number");
            PatientExchangeabilityBlock::new(
                record.patient_id.clone(),
                if number <= 3 { "north" } else { "south" },
            )
            .expect("assignment")
        })
        .collect::<Vec<_>>();
    assignments.reverse();
    let result = patient_blocked_covariate_freedman_lane(&records, &assignments, &spec)
        .expect("blocked result");
    let blocks = [vec![0, 1, 2, 6, 7, 8], vec![3, 4, 5, 9, 10, 11]];
    let reference = slow_reference(&records, &spec, &blocks);
    assert!((result.effect_group_a_minus_group_b - reference.0).abs() < 1e-12);
    assert!((result.target_standard_error - reference.1).abs() < 1e-12);
    assert!((result.studentized_statistic - reference.2).abs() < 1e-12);
    assert_eq!(result.p_value, reference.3);
    assert!(result.blocked);
    assert_eq!(result.block_count, 2);
    assert_eq!(result.reduced_model_columns, 3);
    assert_eq!(result.residual_degrees_of_freedom, 8);
}

#[test]
fn blocked_covariate_effect_is_the_within_block_contrast() {
    let fixture = [
        ("north", "A", 1.0, 11.5),
        ("north", "A", 2.0, 10.0),
        ("north", "A", 3.0, 12.0),
        ("north", "A", 4.0, 11.5),
        ("north", "B", 2.0, 12.0),
        ("north", "B", 3.0, 10.5),
        ("south", "A", 1.0, 1.0),
        ("south", "A", 4.0, 1.5),
        ("south", "B", 1.0, 1.5),
        ("south", "B", 2.0, 0.0),
        ("south", "B", 3.0, 2.0),
        ("south", "B", 4.0, 1.5),
    ];
    let records = fixture
        .iter()
        .enumerate()
        .map(|(index, (_, group, age, outcome))| CovariatePatientRecord {
            patient_id: format!("p-{index:02}"),
            group: (*group).into(),
            outcome: *outcome,
            covariate: *age,
        })
        .collect::<Vec<_>>();
    let assignments = fixture
        .iter()
        .enumerate()
        .map(|(index, (block, ..))| {
            PatientExchangeabilityBlock::new(format!("p-{index:02}"), *block).expect("assignment")
        })
        .collect::<Vec<_>>();
    let spec = CovariatePermutationSpec {
        group_a: "A".into(),
        group_b: "B".into(),
        permutations: 199,
        seed: 47,
        alternative: PermutationAlternative::TwoSided,
    };
    let pooled = patient_covariate_freedman_lane(&records, &spec).expect("unblocked");
    assert!((pooled.effect_group_a_minus_group_b - 10.0 / 3.0).abs() < 1e-9);
    let blocked =
        patient_blocked_covariate_freedman_lane(&records, &assignments, &spec).expect("blocked");
    assert!(blocked.effect_group_a_minus_group_b.abs() < 1e-9);
    assert!(blocked.p_value > 0.5);
    let reference = slow_reference(&records, &spec, &[(0..6).collect(), (6..12).collect()]);
    assert!((blocked.target_standard_error - reference.1).abs() < 1e-12);
    assert_eq!(blocked.p_value, reference.3);

    let by_group = records
        .iter()
        .map(|record| {
            PatientExchangeabilityBlock::new(record.patient_id.clone(), record.group.as_str())
                .expect("assignment")
        })
        .collect::<Vec<_>>();
    assert!(matches!(
        patient_blocked_covariate_freedman_lane(&records, &by_group, &spec),
        Err(error) if error.to_string().contains("no block contains both groups")
    ));
}

#[test]
fn patient_covariate_freedman_lane_rejects_group_covariate_collinearity() {
    let records = (0..6)
        .map(|index| CovariatePatientRecord {
            patient_id: format!("p-{index}"),
            group: if index < 3 { "A" } else { "B" }.into(),
            outcome: index as f64,
            covariate: if index < 3 { 1.0 } else { 0.0 },
        })
        .collect::<Vec<_>>();
    let result = patient_covariate_freedman_lane(
        &records,
        &CovariatePermutationSpec {
            group_a: "A".into(),
            group_b: "B".into(),
            permutations: 19,
            seed: 1,
            alternative: PermutationAlternative::TwoSided,
        },
    );
    assert!(matches!(result, Err(error) if error.to_string().contains("rank deficient")));
}

fn records() -> Vec<CovariatePatientRecord> {
    let noise = [-1.0, 0.5, -1.0, 1.0, -0.5, 1.0];
    ["A", "B"]
        .into_iter()
        .flat_map(|group| {
            noise
                .into_iter()
                .enumerate()
                .map(move |(index, noise)| CovariatePatientRecord {
                    patient_id: format!("{}-{}", group.to_ascii_lowercase(), index + 1),
                    group: group.into(),
                    outcome: 2.0 * index as f64 + noise + if group == "A" { 3.0 } else { 0.0 },
                    covariate: index as f64,
                })
        })
        .collect()
}

fn slow_reference(
    records: &[CovariatePatientRecord],
    spec: &CovariatePermutationSpec,
    blocks: &[Vec<usize>],
) -> (f64, f64, f64, f64) {
    let nuisance = records
        .iter()
        .enumerate()
        .map(|(row, record)| {
            let mut columns = vec![1.0, record.covariate];
            columns.extend(
                blocks[1..]
                    .iter()
                    .map(|block| f64::from(block.contains(&row))),
            );
            columns
        })
        .collect::<Vec<_>>();
    let y = records.iter().map(|row| row.outcome).collect::<Vec<_>>();
    let group = records
        .iter()
        .map(|row| f64::from(row.group == spec.group_a))
        .collect::<Vec<_>>();
    let shuffles = Shuffles {
        namespace: NAMESPACE,
        seed: spec.seed,
        permutations: spec.permutations,
        blocks,
    };
    freedman_lane(&nuisance, &group, &y, &shuffles)
}

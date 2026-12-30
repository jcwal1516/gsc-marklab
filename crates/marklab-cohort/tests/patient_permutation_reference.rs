use std::collections::BTreeMap;

use marklab_cohort::{
    patient_level_permutation_test, CohortInferenceError, PatientEndpoint, PatientPermutationSpec,
    PermutationAlternative,
};

mod support;

use support::{exact_welch, one_block, welch, Shuffles, Tails};

const NAMESPACE: u64 = 0x7061_7469_656e_745f;

#[test]
fn blocked_and_unblocked_results_match_a_slow_reference() {
    let base = vec![
        endpoint("a-1", "A", 8.0, None),
        endpoint("a-2", "A", 9.0, None),
        endpoint("a-3", "A", 12.0, None),
        endpoint("a-4", "A", 13.0, None),
        endpoint("b-1", "B", 1.0, None),
        endpoint("b-2", "B", 2.0, None),
        endpoint("b-3", "B", 4.0, None),
        endpoint("b-4", "B", 5.0, None),
    ];
    let spec = PatientPermutationSpec {
        group_a: "A".into(),
        group_b: "B".into(),
        permutations: 199,
        seed: 91,
        alternative: PermutationAlternative::TwoSided,
    };

    let unblocked = patient_level_permutation_test(&base, &spec).expect("unblocked result");
    assert_eq!(unblocked.p_value, slow_reference_p_value(&base, &spec));

    let mut blocked = base;
    for (index, row) in blocked.iter_mut().enumerate() {
        row.block = Some(
            if index.is_multiple_of(2) {
                "north"
            } else {
                "south"
            }
            .into(),
        );
    }
    let blocked_result = patient_level_permutation_test(&blocked, &spec).expect("blocked result");
    assert!(blocked_result.blocked);
    assert_eq!(blocked_result.block_count, 2);
    assert_eq!(
        blocked_result.p_value,
        slow_reference_p_value(&blocked, &spec)
    );
}

#[test]
fn relabelings_that_tie_in_exact_arithmetic_count_in_both_tails() {
    // Evenly spaced values are symmetric, so reflected splits tie. Tenths are not exact in binary.
    let tenths = [7, 3, 8, 5, 1, 4, 2, 6];
    let records = tenths
        .iter()
        .enumerate()
        .map(|(index, value)| {
            let group = if index < 4 { "A" } else { "B" };
            endpoint(&format!("p-{index}"), group, *value as f64 / 10.0, None)
        })
        .collect::<Vec<_>>();
    let observed_labels = (0..8).map(|index| index < 4).collect::<Vec<_>>();
    for alternative in [
        PermutationAlternative::Less,
        PermutationAlternative::Greater,
        PermutationAlternative::TwoSided,
    ] {
        let spec = PatientPermutationSpec {
            group_a: "A".into(),
            group_b: "B".into(),
            permutations: 999,
            seed: 5,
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
            patient_level_permutation_test(&records, &spec)
                .expect("patient result")
                .p_value,
            Tails::count_exact(exact_welch(&tenths, &observed_labels), null).p_value(alternative),
            "{alternative:?}"
        );
    }
}

#[test]
fn partially_declared_hierarchy_blocks_are_rejected() {
    let mut records = vec![
        endpoint("a-1", "A", 8.0, None),
        endpoint("a-2", "A", 9.0, None),
        endpoint("a-3", "A", 12.0, None),
        endpoint("a-4", "A", 13.0, None),
        endpoint("b-1", "B", 1.0, None),
        endpoint("b-2", "B", 2.0, None),
        endpoint("b-3", "B", 4.0, None),
        endpoint("b-4", "B", 5.0, None),
    ];
    records[0].block = Some("north".into());
    records[4].block = Some("north".into());
    let error = patient_level_permutation_test(
        &records,
        &PatientPermutationSpec {
            group_a: "A".into(),
            group_b: "B".into(),
            permutations: 19,
            seed: 7,
            alternative: PermutationAlternative::TwoSided,
        },
    )
    .expect_err("partial hierarchy blocks must fail");
    assert_eq!(
        error,
        CohortInferenceError::InvalidInput(
            "exchangeability blocks must be declared for every patient or no patients".into()
        )
    );
}

#[test]
fn patient_ids_follow_the_identifier_rule() {
    let spec = PatientPermutationSpec {
        group_a: "A".into(),
        group_b: "B".into(),
        permutations: 19,
        seed: 7,
        alternative: PermutationAlternative::TwoSided,
    };
    let records = |first: &str| {
        vec![
            endpoint(first, "A", 8.0, None),
            endpoint("a-2", "A", 9.0, None),
            endpoint("b-1", "B", 1.0, None),
            endpoint("b-2", "B", 2.0, None),
        ]
    };
    for (patient_id, valid) in [
        ("a".repeat(255), true),
        ("a".repeat(256), false),
        ("a\u{7}1".to_owned(), false),
        (" a-1".to_owned(), false),
        ("a-1\t".to_owned(), false),
    ] {
        let result = patient_level_permutation_test(&records(&patient_id), &spec);
        if valid {
            assert!(result.is_ok(), "{patient_id:?}: {result:?}");
        } else {
            assert_eq!(
                result.unwrap_err(),
                CohortInferenceError::InvalidInput(format!(
                    "patient_id {}",
                    marklab_core::IDENTIFIER_RULE
                )),
                "{patient_id:?}"
            );
        }
    }
}

fn endpoint(patient_id: &str, group: &str, value: f64, block: Option<&str>) -> PatientEndpoint {
    PatientEndpoint {
        patient_id: patient_id.into(),
        group: group.into(),
        endpoint: value,
        block: block.map(str::to_owned),
    }
}

fn slow_reference_p_value(records: &[PatientEndpoint], spec: &PatientPermutationSpec) -> f64 {
    let values = records.iter().map(|row| row.endpoint).collect::<Vec<_>>();
    let observed_labels = records
        .iter()
        .map(|row| row.group == spec.group_a)
        .collect::<Vec<_>>();
    let mut blocks = BTreeMap::<&str, Vec<usize>>::new();
    for (index, row) in records.iter().enumerate() {
        blocks
            .entry(row.block.as_deref().unwrap_or_default())
            .or_default()
            .push(index);
    }
    let shuffles = Shuffles {
        namespace: NAMESPACE,
        seed: spec.seed,
        permutations: spec.permutations,
        blocks: &blocks.into_values().collect::<Vec<_>>(),
    };
    let null = shuffles
        .labels(&observed_labels)
        .map(|labels| welch(&values, &labels));
    Tails::count(welch(&values, &observed_labels), null).p_value(spec.alternative)
}

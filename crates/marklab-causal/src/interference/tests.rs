use super::{estimation::exposure, *};

#[test]
fn independent_cluster_randomization_states_form_cartesian_product() {
    let result = randomized_binary_interference(spec(false)).unwrap();
    assert_eq!(result.assignment_states, 4);
    assert_eq!(result.exposure_probabilities.len(), 4);
    assert_eq!(
        result.exposure_probabilities[0]
            .probabilities
            .treated_neighbor_untreated,
        0.5
    );
}

#[test]
fn post_treatment_baseline_covariate_is_rejected() {
    let error = randomized_binary_interference(spec(true)).unwrap_err();
    assert!(error.to_string().contains("post-treatment"));
}

fn spec(post_treatment_covariate: bool) -> RandomizedInterferenceSpec {
    let mut units = vec![
        unit("a1", "a", true),
        unit("a2", "a", false),
        unit("b1", "b", true),
        unit("b2", "b", false),
    ];
    if post_treatment_covariate {
        units[0].baseline_covariates[0].measurement_time = 0.5;
    }
    RandomizedInterferenceSpec {
        design_provenance: "synthetic".into(),
        graph_provenance: "prespecified".into(),
        units,
        graph_edges: vec![
            InterferenceEdge {
                left_unit: "a1".into(),
                right_unit: "a2".into(),
            },
            InterferenceEdge {
                left_unit: "b1".into(),
                right_unit: "b2".into(),
            },
        ],
        cluster_assignments: vec![
            ClusterAssignment {
                cluster_id: "a".into(),
                treated_units: 1,
            },
            ClusterAssignment {
                cluster_id: "b".into(),
                treated_units: 1,
            },
        ],
        test_exposure_high: exposure(true, false),
        test_exposure_low: exposure(false, true),
        permutations: 10,
        seed: 7,
        maximum_assignment_states: 4,
        maximum_unit_assignment_evaluations: 10_000,
    }
}

fn unit(id: &str, cluster: &str, treatment: bool) -> CausalUnit {
    CausalUnit {
        unit_id: id.into(),
        cluster_id: cluster.into(),
        treatment,
        treatment_time: 0.0,
        outcome: f64::from(treatment),
        outcome_time: 1.0,
        eligible: true,
        baseline_covariates: vec![BaselineCovariate {
            name: "x".into(),
            value: 0.0,
            measurement_time: -1.0,
        }],
    }
}

#[test]
fn assignments_that_tie_in_exact_arithmetic_count_as_extreme() {
    // One treated unit per pair, so the statistic is a third of a signed sum of the within-pair
    // outcome differences. These are tenths, so three times the statistic is a whole tenth.
    let mut spec = spec(false);
    let pair = spec.units.clone();
    spec.units = [("a", 0.2, 0.6), ("b", 0.5, 0.6), ("c", 0.5, 0.1)]
        .into_iter()
        .flat_map(|(cluster, treated, control)| {
            let mut units = pair[..2].to_vec();
            for (unit, (suffix, outcome)) in units.iter_mut().zip([("1", treated), ("2", control)])
            {
                unit.unit_id = format!("{cluster}{suffix}");
                unit.cluster_id = cluster.into();
                unit.outcome = outcome;
            }
            units
        })
        .collect();
    spec.graph_edges.push(InterferenceEdge {
        left_unit: "c1".into(),
        right_unit: "c2".into(),
    });
    spec.cluster_assignments.push(ClusterAssignment {
        cluster_id: "c".into(),
        treated_units: 1,
    });
    spec.permutations = 999;
    spec.maximum_assignment_states = 8;
    spec.maximum_unit_assignment_evaluations = 100_000;
    let test = randomized_binary_interference(spec)
        .unwrap()
        .randomization_test;
    let signed_tenths = |statistic: f64| {
        let tenths = (statistic * 30.0).round();
        assert!((statistic * 30.0 - tenths).abs() < 1e-9);
        tenths as i64
    };
    let observed = signed_tenths(test.observed);
    assert_eq!(observed, -1);
    assert_eq!(
        test.extreme_permutations,
        test.null_values
            .iter()
            .filter(|value| signed_tenths(**value).abs() >= observed.abs())
            .count()
    );
}

#[test]
fn identifiers_follow_the_shared_rule_and_padded_references_are_rejected() {
    let long = "a".repeat(255);
    let mut accepted = spec(false);
    accepted.units[0].unit_id = long.clone();
    accepted.graph_edges[0].left_unit = long;
    randomized_binary_interference(accepted).expect("255-byte unit_id");
    for invalid in ["a".repeat(256), "a\u{7}1".to_owned(), " a1".to_owned()] {
        let mut rejected = spec(false);
        rejected.units[0].unit_id = invalid.clone();
        assert_eq!(
            randomized_binary_interference(rejected)
                .unwrap_err()
                .to_string(),
            format!(
                "invalid causal design: unit unit_id {}",
                marklab_core::IDENTIFIER_RULE
            ),
            "{invalid:?}"
        );
    }
    let mut padded_edge = spec(false);
    padded_edge.graph_edges[0].left_unit = "a1 ".into();
    let error = randomized_binary_interference(padded_edge).unwrap_err();
    assert!(error.to_string().contains("missing unit a1 "), "{error}");
    let mut padded_cluster = spec(false);
    padded_cluster.cluster_assignments[0].cluster_id = " a".into();
    let error = randomized_binary_interference(padded_cluster).unwrap_err();
    assert!(error.to_string().contains("cluster assignment"), "{error}");
}

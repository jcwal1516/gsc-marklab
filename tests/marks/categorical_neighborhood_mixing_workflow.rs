use crate::support::declared_scalar as support;

use super::cell_fixtures::{classify_line, line_window};
use crate::support::{
    durable_node::{assert_reopens, open_and_execute},
    mark_columns::{declared_input, mark_table, mmr_loss_column},
};
use marklab::{
    marks::{
        categorical_neighborhood_mixing, CategoricalNeighborhoodMixingAnalysisNode,
        CategoricalNeighborhoodMixingConfig, CategoricalNeighborhoodMixingError,
        CategoricalNeighborhoodMixingLimits, CategoricalNeighborhoodMixingResult,
        DeclaredScalarPatternInput, MarkTable, ScalarMarkId,
    },
    workflow::{CacheStatus, NodeId},
};
use support::{fixture, Fixture};

const PYTHON_ORACLE: &str =
    include_str!("../fixtures/categorical_neighborhood_mixing/python_oracle.json");

fn table(fixture: &mut Fixture, codes: Vec<u32>) -> MarkTable {
    let columns = vec![
        mmr_loss_column(fixture, b"categorical-mixing-binary"),
        classify_line(fixture, b"categorical-mixing-cellvit", &codes),
    ];
    mark_table(fixture, columns)
}

fn limits(pair_visits: usize, bytes: usize) -> CategoricalNeighborhoodMixingLimits {
    CategoricalNeighborhoodMixingLimits::new(4, 3, pair_visits, bytes).expect("limits")
}

fn config(radius: f64, pair_visits: usize, bytes: usize) -> CategoricalNeighborhoodMixingConfig {
    CategoricalNeighborhoodMixingConfig::new(radius, limits(pair_visits, bytes)).expect("config")
}

fn run_once(
    path: &std::path::Path,
    radius: f64,
) -> (CacheStatus, CategoricalNeighborhoodMixingResult, usize) {
    let mut fixture = fixture();
    let table = table(&mut fixture, vec![0, 1, 1, 2]);
    let window = line_window(&fixture);
    let input = declared_input(&fixture, &fixture.pattern, &table);
    let mark_id = ScalarMarkId::new("histologic_compartment").expect("mark ID");
    let config = config(radius, 64, 1 << 20);
    let node = CategoricalNeighborhoodMixingAnalysisNode::new(
        &mut fixture.project,
        NodeId::new("categorical-neighborhood-mixing").expect("node ID"),
        &input,
        &window,
        &mark_id,
        &config,
    )
    .expect("node");
    open_and_execute(
        path,
        &mut fixture.project,
        &node,
        ("marklab.categorical_neighborhood_mixing", 1),
        Some(&fixture.store),
    )
}

#[test]
fn three_class_cellvit_codes_produce_the_exact_mixing_matrix() {
    let mut fixture = fixture();
    let table = table(&mut fixture, vec![0, 1, 1, 2]);
    let window = line_window(&fixture);
    let input = declared_input(&fixture, &fixture.pattern, &table);
    let mark_id = ScalarMarkId::new("histologic_compartment").expect("mark ID");
    let result =
        categorical_neighborhood_mixing(&input, &window, &mark_id, &config(1.6, 64, 1 << 20))
            .expect("mixing");
    let oracle: serde_json::Value = serde_json::from_str(PYTHON_ORACLE).expect("Python oracle");
    assert_eq!(
        result.class_ids,
        ["neoplastic", "inflammatory", "connective"]
    );
    assert_eq!(result.cell_counts, [1, 2, 1]);
    assert_eq!(result.undirected_edge_count, 3);
    assert_eq!(result.directed_pair_visits, 6);
    assert_eq!(result.directed_pair_counts, [0, 1, 0, 1, 2, 1, 0, 1, 0]);
    assert_eq!(result.cross_class_edge_count, 2);
    assert_eq!(result.cross_class_edge_fraction, 2.0 / 3.0);
    assert_eq!(result.random_label_cross_edge_expectation, 5.0 / 6.0);
    assert!((result.cross_edge_fraction_minus_expectation + 1.0 / 6.0).abs() < 1e-15);
    assert_eq!(result.class_summaries[1].neighbor_incidences, [1, 2, 1]);
    assert_eq!(result.zero_neighbor_cell_count, 0);
    assert_eq!(
        result.directed_pair_counts,
        oracle["directed_pair_counts"]
            .as_array()
            .expect("matrix")
            .iter()
            .map(|value| value.as_u64().expect("count") as usize)
            .collect::<Vec<_>>()
    );
    for (actual, expected) in result.observed_pair_fractions.iter().zip(
        oracle["observed_pair_fractions"]
            .as_array()
            .expect("fractions"),
    ) {
        assert_close(*actual, expected.as_f64().expect("fraction"));
    }
    for (actual, expected) in result.random_label_pair_expectations.iter().zip(
        oracle["random_label_pair_expectations"]
            .as_array()
            .expect("expectations"),
    ) {
        assert_close(*actual, expected.as_f64().expect("expectation"));
    }
    for (actual, expected) in result
        .pair_fraction_excess
        .iter()
        .zip(oracle["pair_fraction_excess"].as_array().expect("excess"))
    {
        assert_close(*actual, expected.as_f64().expect("excess value"));
    }
    assert_close(
        result.class_summaries[1]
            .neighbor_label_entropy_nats
            .expect("entropy"),
        oracle["class_summaries"][1]["neighbor_label_entropy_nats"]
            .as_f64()
            .expect("oracle entropy"),
    );
}

fn assert_close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-15, "{actual} != {expected}");
}

#[test]
fn graph_and_resource_boundaries_fail_explicitly() {
    let mut fixture = fixture();
    let table = table(&mut fixture, vec![0, 1, 1, 2]);
    let window = line_window(&fixture);
    let input = declared_input(&fixture, &fixture.pattern, &table);
    let mark_id = ScalarMarkId::new("histologic_compartment").expect("mark ID");
    assert_eq!(
        categorical_neighborhood_mixing(&input, &window, &mark_id, &config(0.9, 64, 1 << 20)),
        Err(CategoricalNeighborhoodMixingError::NoAdjacencyEdges)
    );
    let baseline =
        categorical_neighborhood_mixing(&input, &window, &mark_id, &config(1.6, 64, 1 << 20))
            .expect("baseline");
    assert!(matches!(
        categorical_neighborhood_mixing(
            &input,
            &window,
            &mark_id,
            &config(1.6, baseline.directed_pair_visits - 1, 1 << 20),
        ),
        Err(CategoricalNeighborhoodMixingError::PairVisitLimitExceeded { .. })
    ));
    assert!(matches!(
        categorical_neighborhood_mixing(
            &input,
            &window,
            &mark_id,
            &config(1.6, 64, baseline.estimated_storage_bytes - 1),
        ),
        Err(CategoricalNeighborhoodMixingError::RetainedByteLimitExceeded {
            required,
            maximum,
        }) if required == maximum + 1
    ));
}

#[test]
fn typed_pattern_codebook_must_match_the_mark_table_declaration() {
    let mut fixture = fixture();
    let table = table(&mut fixture, vec![0, 1, 1, 2]);
    fixture.pattern.categorical_stratum_levels.insert(
        "histologic_compartment".into(),
        vec![
            "inflammatory".into(),
            "neoplastic".into(),
            "connective".into(),
        ]
        .into_boxed_slice(),
    );
    assert!(matches!(
        DeclaredScalarPatternInput::from_mark_table(
            &fixture.project,
            &fixture.pattern,
            &table,
            fixture.slide_id.clone(),
            fixture.frame_id.clone(),
        ),
        Err(marklab::marks::DeclaredScalarInputError::CategoricalDeclarationMismatch)
    ));
}

#[test]
fn categorical_mixing_reopens_as_a_hit_without_a_second_execution() {
    assert_reopens(run_once, 1.6, [1.7]);
}

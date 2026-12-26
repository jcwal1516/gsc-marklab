use crate::support::declared_scalar as support;

use super::cell_fixtures::{classify_line, line_window};
use crate::support::{
    durable_node,
    mark_columns::{declared_input, mark_table, mmr_loss_column, probability_column},
};
use marklab::{
    marks::{
        categorical_support_mixing, CategoricalSupportMixingAnalysisNode,
        CategoricalSupportMixingConfig, CategoricalSupportMixingError,
        CategoricalSupportMixingLimits, MarkTable, ScalarMarkId, ScalarMarkModality,
    },
    workflow::{CacheStatus, NodeId},
    MeasurementStatus,
};
use support::{fixture, Fixture};

fn table(fixture: &mut Fixture) -> MarkTable {
    let codes = vec![0, 1, 1, 2];
    let supports = vec![1.0, 0.5, 0.25, 0.75];
    fixture.pattern.mark_prob = Some(supports.clone().into_boxed_slice());
    let columns = vec![
        mmr_loss_column(fixture, b"support-binary"),
        probability_column(
            fixture,
            b"support-score",
            "winning_type_pixel_support",
            MeasurementStatus::MorphologyPrediction,
            ScalarMarkModality::Histology,
            &supports,
        ),
        classify_line(fixture, b"support-categorical", &codes),
    ];
    mark_table(fixture, columns)
}

#[test]
fn support_weighting_retains_hard_multiclass_geometry_without_posterior_claims() {
    let mut fixture = fixture();
    let table = table(&mut fixture);
    let window = line_window(&fixture);
    let input = declared_input(&fixture, &fixture.pattern, &table);
    let categorical = ScalarMarkId::new("histologic_compartment").expect("categorical ID");
    let support_mark = ScalarMarkId::new("winning_type_pixel_support").expect("support ID");
    let config = CategoricalSupportMixingConfig::new(
        1.6,
        CategoricalSupportMixingLimits::new(4, 3, 6, 1 << 20).expect("limits"),
    )
    .expect("config");
    let result = categorical_support_mixing(&input, &window, &categorical, &support_mark, &config)
        .expect("support mixing");

    assert_eq!(result.directed_pair_visits, 6);
    assert!((result.total_support_weighted_pair_mass - 1.625).abs() < 1e-12);
    assert!((result.total_support_retention_fraction - 1.625 / 6.0).abs() < 1e-12);
    assert_eq!(result.matrix.len(), 9);
    assert_eq!(result.matrix[1].hard_directed_pair_count, 1);
    assert!((result.matrix[1].support_weighted_pair_mass - 0.5).abs() < 1e-12);
    assert_eq!(result.matrix[4].hard_directed_pair_count, 2);
    assert!((result.matrix[4].support_weighted_pair_mass - 0.25).abs() < 1e-12);
    assert_eq!(
        result.support_semantics,
        "winner_type_pixel_support_sensitivity_weighting_conditional_on_fixed_hard_labels_not_class_posterior"
    );
    assert!(matches!(
        categorical_support_mixing(
            &input,
            &window,
            &categorical,
            &support_mark,
            &CategoricalSupportMixingConfig::new(
                1.6,
                CategoricalSupportMixingLimits::new(4, 3, 5, 1 << 20).expect("limits"),
            )
            .expect("one-short config"),
        ),
        Err(CategoricalSupportMixingError::PairVisitLimitExceeded {
            observed: 6,
            maximum: 5,
        })
    ));

    let node = CategoricalSupportMixingAnalysisNode::new(
        &mut fixture.project,
        NodeId::new("categorical-support-mixing").expect("node ID"),
        &input,
        &window,
        &categorical,
        &support_mark,
        &config,
    )
    .expect("node");
    let root = tempfile::tempdir().expect("durable root");
    let mut durable = durable_node::open(root.path());
    let mut run = || {
        durable_node::execute(
            &mut durable,
            &mut fixture.project,
            &node,
            ("marklab.categorical_support_mixing", 1),
            Some(&fixture.store),
        )
    };
    let first = run();
    let second = run();
    assert_eq!(first.cache_status, CacheStatus::Miss);
    assert_eq!(second.cache_status, CacheStatus::Hit);
    assert_eq!(first.output, second.output);
    assert_eq!(durable.execution_count(), 1);
}

use crate::support::declared_scalar as support;

use crate::support::{
    durable_node,
    mark_columns::{declared_input, framed_window, mark_table, mmr_loss_column, simplex_column},
};
use approx::assert_abs_diff_eq;
use marklab::{
    marks::{
        soft_pair_mixing, ScalarMarkId, SoftPairMixingAnalysisNode, SoftPairMixingConfig,
        SoftPairMixingError, SoftPairMixingLimits,
    },
    workflow::{CacheStatus, NodeId},
};
use support::fixture;

#[test]
fn complete_probability_rows_produce_exact_multiclass_pair_mixing_and_replay() {
    let mut fixture = fixture();
    fixture.pattern.x_um = vec![0.0, 1.0, 10.0, 20.0].into_boxed_slice();
    fixture.pattern.y_um = vec![0.0; 4].into_boxed_slice();
    let mark_id = ScalarMarkId::new("cellvit_probabilities").expect("mark ID");
    let columns = vec![
        mmr_loss_column(&mut fixture, b"soft-pair-mixing-binary"),
        simplex_column(
            &mut fixture,
            b"soft-pair-mixing-simplex",
            &mark_id,
            "CellViT probabilities",
            &["a", "b", "c"],
            vec![
                vec![1.0, 0.0, 0.0],
                vec![0.0, 1.0, 0.0],
                vec![0.5, 0.0, 0.5],
                vec![0.0, 0.0, 1.0],
            ],
        ),
    ];
    let table = mark_table(&fixture, columns);
    let input = declared_input(&fixture, &fixture.pattern, &table);
    let window = framed_window(
        &fixture,
        r#"{"type":"MultiPolygon","coordinates":[[[[-1,-1],[21,-1],[21,1],[-1,1],[-1,-1]]]]}"#,
    );
    let config = SoftPairMixingConfig::new(
        1.5,
        SoftPairMixingLimits::new(4, 3, 12, 2, 54, 1 << 20).expect("limits"),
    )
    .expect("config");
    let direct = soft_pair_mixing(&input, &window, &mark_id, &config).expect("mixing");
    assert_eq!(direct.directed_pair_visits, 2);
    assert_eq!(direct.matrix.len(), 9);
    let cell = |source: &str, target: &str| {
        direct
            .matrix
            .iter()
            .find(|cell| cell.source_class_id == source && cell.target_class_id == target)
            .expect("matrix cell")
    };
    assert_abs_diff_eq!(cell("a", "b").pair_probability.expect("observed"), 0.5);
    assert_abs_diff_eq!(cell("b", "a").pair_probability.expect("observed"), 0.5);
    assert_abs_diff_eq!(cell("a", "b").random_label_probability, 0.125);
    assert_abs_diff_eq!(cell("a", "b").enrichment_ratio.expect("ratio"), 4.0);
    assert_abs_diff_eq!(cell("a", "a").random_label_probability, 1.0 / 12.0);
    assert_eq!(cell("b", "b").enrichment_ratio, None);

    assert!(matches!(
        soft_pair_mixing(
            &input,
            &window,
            &mark_id,
            &SoftPairMixingConfig::new(
                1.5,
                SoftPairMixingLimits::new(4, 3, 12, 1, 54, 1 << 20).expect("one-short limits"),
            )
            .expect("one-short config"),
        ),
        Err(SoftPairMixingError::PairVisitLimitExceeded {
            observed: 2,
            maximum: 1
        })
    ));

    let node = SoftPairMixingAnalysisNode::new(
        &mut fixture.project,
        NodeId::new("soft-pair-mixing").expect("node ID"),
        &input,
        &window,
        &mark_id,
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
            ("marklab.soft_pair_mixing", 1),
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

#![cfg(feature = "cli")]

use crate::support::input_files::InputFiles;

#[test]
fn compact_graph_motif_replays_without_repeating_the_permutation_workflow() {
    let inputs = InputFiles::new(&[(
        "--input",
        r#"{"nodes":[{"id":"a","label":"cell","stratum":"all"},{"id":"b","label":"cell","stratum":"all"},{"id":"c","label":"vessel","stratum":"all"}],"edges":[{"source_id":"a","target_id":"b"},{"source_id":"a","target_id":"c"},{"source_id":"b","target_id":"c"}],"motif_id":"cell-cell-vessel-triangle","required_labels":["cell","cell","vessel"],"permutations":39,"seed":77,"maximum_triples":100}"#,
    )]);
    assert_eq!(
        inputs.run_bytes("graph motif-triangle-summary"),
        inputs.replay_bytes("graph-motif-triangle-summary")
    );
}

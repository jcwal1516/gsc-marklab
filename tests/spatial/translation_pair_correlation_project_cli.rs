#![cfg(feature = "cli")]

use crate::support::project_cli::assert_cells_replay;

#[test]
fn translation_g_runs_as_a_fresh_process_miss_then_backend_disabled_hit() {
    let bytes = assert_cells_replay(
        "translation-pair-correlation --radii-um 1 --bandwidth-um 0.5 --simulations 19 \
         --seed 20260829 --alpha 0.05 --memory-budget-mib 16 --max-pair-visits 1000 \
         --max-overlap-evaluations 1000 --max-overlap-candidate-work 100000 \
         --max-overlap-output-vertices 1000 --max-csr-draws 100000",
        "cell_id,x_um,y_um,mark,case_id,timepoint,protein,valid_tumor,valid_ihc,slide_id\n\
slide-1:000000000,0.5,0.5,0,case-1,baseline,unmarked,true,true,slide-1\n\
slide-1:000000001,1.5,0.5,0,case-1,baseline,unmarked,true,true,slide-1\n",
        r#"{"type":"MultiPolygon","coordinates":[[[[0,0],[4,0],[4,1],[1,1],[1,4],[0,4],[0,0]]]]}"#,
    );
    let result: serde_json::Value = serde_json::from_slice(&bytes).expect("result JSON");
    assert_eq!(result["format"], "marklab.translation_pair_correlation");
    assert_eq!(result["analysis"]["correction"], "translation");
    assert_eq!(
        result["analysis"]["curve"][0]["ordered_pairs_in_support"],
        2
    );
}

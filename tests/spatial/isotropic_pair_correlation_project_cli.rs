#![cfg(feature = "cli")]

use crate::support::project_cli::assert_cells_replay;

#[test]
fn isotropic_g_fresh_process_miss_then_backend_disabled_hit() {
    let bytes = assert_cells_replay(
        "isotropic-pair-correlation --radii-um 2 --bandwidth-um 0.5 --simulations 19 \
         --seed 20260829 --alpha 0.05 --memory-budget-mib 16 --max-pair-visits 1000 \
         --max-visible-arc-evaluations 2000 --max-arc-segment-tests 200000 \
         --max-arc-membership-queries 100000 --max-csr-draws 100000",
        "cell_id,x_um,y_um,mark,case_id,timepoint,protein,valid_tumor,valid_ihc,slide_id\n\
s:0,1,5,0,c,baseline,unmarked,true,true,s\n\
s:1,3,5,0,c,baseline,unmarked,true,true,s\n",
        r#"{"type":"MultiPolygon","coordinates":[[[[0,0],[10,0],[10,10],[0,10],[0,0]]]]}"#,
    );
    let value: serde_json::Value = serde_json::from_slice(&bytes).expect("JSON");
    assert_eq!(value["format"], "marklab.isotropic_pair_correlation");
}

#![cfg(feature = "cli")]

use crate::support::project_cli::assert_cells_replay;

#[test]
fn isotropic_categorical_cross_g_replays_without_execution() {
    let bytes = assert_cells_replay(
        "isotropic-categorical-cross-pair-correlation --source-level Tumor \
         --target-level Stroma --radii-um 1 --bandwidth-um 0.5 --permutations 19 \
         --seed 20260829 --alpha 0.05 --memory-budget-mib 16 --max-pair-visits 64 \
         --max-null-pair-evaluations 1280 --max-visible-arc-evaluations 128 \
         --max-arc-segment-tests 512 --max-arc-membership-queries 1024",
        "cell_id,x_um,y_um,mark,case_id,timepoint,protein,valid_tumor,valid_ihc,slide_id,histologic_compartment\n\
s:0,0,0,0,c,baseline,cellvit,true,true,s,Tumor\n\
s:1,1,0,0,c,baseline,cellvit,true,true,s,Tumor\n\
s:2,2,0,0,c,baseline,cellvit,true,true,s,Stroma\n\
s:3,3,0,0,c,baseline,cellvit,true,true,s,Stroma\n",
        r#"{"type":"MultiPolygon","coordinates":[[[[-2,-2],[5,-2],[5,2],[-2,2],[-2,-2]]]]}"#,
    );
    assert_eq!(
        bytes,
        include_bytes!("../fixtures/edge_estimators/isotropic_cross_g.json")
    );
    let value: serde_json::Value = serde_json::from_slice(&bytes).expect("JSON");
    assert_eq!(value["edge_correction"], "isotropic");
}

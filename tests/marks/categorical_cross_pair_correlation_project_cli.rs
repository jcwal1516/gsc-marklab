#![cfg(feature = "cli")]

use crate::support::project_cli::assert_cells_replay;

#[test]
fn categorical_cross_g_csv_runs_durably_across_fresh_cli_processes() {
    let bytes = assert_cells_replay(
        "categorical-cross-pair-correlation --source-level Neoplastic \
         --target-level Inflammatory --radii-um 1.5,4.0 --bandwidth-um 0.5 --permutations 19 \
         --seed 20260829 --alpha 0.05 --memory-budget-mib 16 --max-pair-visits 64 \
         --max-null-pair-evaluations 1280",
        "cell_id,x_um,y_um,mark,case_id,timepoint,protein,valid_tumor,valid_ihc,slide_id,histologic_compartment\n\
slide-1:000000000,0,0,1,case-1,baseline,cellvit,true,true,slide-1,Neoplastic\n\
slide-1:000000001,1,0,0,case-1,baseline,cellvit,true,true,slide-1,Inflammatory\n\
slide-1:000000002,3,0,0,case-1,baseline,cellvit,true,true,slide-1,Connective\n\
slide-1:000000003,10,0,0,case-1,baseline,cellvit,true,true,slide-1,Inflammatory\n",
        r#"{"type":"MultiPolygon","coordinates":[[[[-1,-1],[11,-1],[11,1],[-1,1],[-1,-1]]]]}"#,
    );
    let result: serde_json::Value = serde_json::from_slice(&bytes).expect("result JSON");
    assert_eq!(result["source_level"], "Neoplastic");
    assert_eq!(result["target_level"], "Inflammatory");
    assert_eq!(result["kernel"], "epanechnikov");
    assert_eq!(result["curve"].as_array().expect("curve").len(), 2);
}

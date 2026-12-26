#![cfg(feature = "cli")]

use crate::support::project_cli::assert_cells_replay;

#[test]
fn type_specific_cross_g_reuses_balanced_cell_id_cross_fitting() {
    let bytes = assert_cells_replay(
        "inhomogeneous-categorical-cross-pair-correlation --source-level Neoplastic \
         --target-level Inflammatory --radii-um 8 --intensity-bandwidth-um 3 \
         --cross-fit-folds 2 --pair-bandwidth-um 1 --grid-x 20 --grid-y 20 --simulations 19 \
         --seed 20260831 --alpha 0.05 --minimum-intensity-per-um2 1e-12 --memory-budget-mib 16 \
         --max-probes 400 --max-intensity-evaluations 5000000 --max-pair-visits 100000 \
         --max-null-draws 10000",
        concat!(
            "cell_id,x_um,y_um,mark,case_id,timepoint,protein,valid_tumor,valid_ihc,slide_id,histologic_compartment\n",
            "slide:001,5,5,0,case,baseline,cellvit,true,true,slide,Neoplastic\n",
            "slide:002,6,5,0,case,baseline,cellvit,true,true,slide,Neoplastic\n",
            "slide:003,5,6,0,case,baseline,cellvit,true,true,slide,Neoplastic\n",
            "slide:004,6,6,0,case,baseline,cellvit,true,true,slide,Neoplastic\n",
            "slide:005,12,12,0,case,baseline,cellvit,true,true,slide,Inflammatory\n",
            "slide:006,13,12,0,case,baseline,cellvit,true,true,slide,Inflammatory\n",
            "slide:007,12,13,0,case,baseline,cellvit,true,true,slide,Inflammatory\n",
            "slide:008,13,13,0,case,baseline,cellvit,true,true,slide,Inflammatory\n",
        ),
        r#"{"type":"MultiPolygon","coordinates":[[[[0,0],[20,0],[20,20],[0,20],[0,0]]]]}"#,
    );
    let result: serde_json::Value = serde_json::from_slice(&bytes).expect("result JSON");
    assert_eq!(
        result["source_intensity"]["cross_fit"],
        "balanced_cell_id_rank_2_fold"
    );
    assert_eq!(
        result["target_intensity"]["cross_fit"],
        "balanced_cell_id_rank_2_fold"
    );
}

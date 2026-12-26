#![cfg(feature = "cli")]

use crate::support::project_cli::assert_cells_replay;

#[test]
fn cross_fitted_intensity_replays_with_exact_fold_identity() {
    let bytes = assert_cells_replay(
        "inhomogeneous-spatial --radii-um 1.1 --bandwidth-um 2 --cross-fit-folds 2 --grid-x 10 \
         --grid-y 10 --simulations 19 --seed 20260831 --alpha 0.05 \
         --minimum-intensity-per-um2 1e-12 --memory-budget-mib 16 --max-probes 1000 \
         --max-intensity-evaluations 2000000 --max-pair-visits 1000000 --max-null-draws 1000000",
        concat!(
            "cell_id,x_um,y_um,mark,case_id,timepoint,protein,valid_tumor,valid_ihc,slide_id\n",
            "slide:a,2,2,0,case,baseline,unmarked,true,true,slide\n",
            "slide:b,3,2,0,case,baseline,unmarked,true,true,slide\n",
            "slide:c,7,7,0,case,baseline,unmarked,true,true,slide\n",
            "slide:d,9,7,0,case,baseline,unmarked,true,true,slide\n",
        ),
        r#"{"type":"MultiPolygon","coordinates":[[[[0,0],[10,0],[10,10],[0,10],[0,0]]]]}"#,
    );
    let result: serde_json::Value = serde_json::from_slice(&bytes).expect("result JSON");
    assert_eq!(
        result["intensity"]["cross_fit"],
        "balanced_cell_id_rank_2_fold"
    );
    assert!(result["intensity"]["point_values"]
        .as_array()
        .expect("point values")
        .iter()
        .all(|point| point["training_point_count"] == 2));
}

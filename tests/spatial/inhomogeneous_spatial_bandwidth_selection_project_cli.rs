#![cfg(feature = "cli")]

use crate::support::project_cli::assert_cells_replay;

#[test]
fn selected_gaussian_kl_runs_durably_across_fresh_cli_processes() {
    let bytes = assert_cells_replay(
        "gaussian-bandwidth-selected-spatial --radii-um 1.1 --candidate-bandwidths-um 1,2,3 \
         --grid-x 10 --grid-y 10 --simulations 19 --seed 20260829 --alpha 0.05 \
         --minimum-intensity-per-um2 1e-12 --memory-budget-mib 16 --max-probes 1000 \
         --max-intensity-evaluations 1000000 --max-pair-visits 1000000 --max-null-draws 1000000 \
         --max-bandwidth-candidates 8 --max-selection-intensity-evaluations 1000000",
        "cell_id,x_um,y_um,mark,case_id,timepoint,protein,valid_tumor,valid_ihc,slide_id\n\
slide-1:000000000,2,2,0,case-1,baseline,unmarked,true,true,slide-1\n\
slide-1:000000001,3,2,0,case-1,baseline,unmarked,true,true,slide-1\n\
slide-1:000000002,7,7,0,case-1,baseline,unmarked,true,true,slide-1\n\
slide-1:000000003,9,7,0,case-1,baseline,unmarked,true,true,slide-1\n",
        r#"{"type":"MultiPolygon","coordinates":[[[[0,0],[10,0],[10,10],[0,10],[0,0]]]]}"#,
    );
    let result: marklab::spatial::SelectedInhomogeneousSpatialResult =
        marklab::exact_float_json::decode(&bytes).expect("typed result");
    assert_eq!(result.selection.selected_bandwidth_um, 1.0);
    assert_eq!(result.analysis.intensity.bandwidth_um, 1.0);
    assert!(!result.selection.selection_uses_spatial_curve);
}

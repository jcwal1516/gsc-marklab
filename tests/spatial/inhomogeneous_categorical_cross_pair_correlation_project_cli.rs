#![cfg(feature = "cli")]

use crate::support::project_cli::assert_cells_replay;
use marklab::spatial::InhomogeneousCategoricalCrossPairCorrelationResult;

#[test]
fn inhomogeneous_categorical_cross_g_replays_without_backend_execution() {
    let bytes = assert_cells_replay(
        "inhomogeneous-categorical-cross-pair-correlation --source-level Neoplastic \
         --target-level Inflammatory --radii-um 5 --intensity-bandwidth-um 2 \
         --pair-bandwidth-um 1 --grid-x 20 --grid-y 20 --simulations 19 --seed 20260829 \
         --alpha 0.05 --minimum-intensity-per-um2 1e-12 --memory-budget-mib 16 --max-probes 400 \
         --max-intensity-evaluations 1000000 --max-pair-visits 10000 --max-null-draws 10000",
        "cell_id,x_um,y_um,mark,case_id,timepoint,protein,valid_tumor,valid_ihc,slide_id,histologic_compartment\n\
slide-1:000000000,9,10,1,case-1,baseline,cellvit,true,true,slide-1,Neoplastic\n\
slide-1:000000001,10,10,0,case-1,baseline,cellvit,true,true,slide-1,Neoplastic\n\
slide-1:000000002,14,10,0,case-1,baseline,cellvit,true,true,slide-1,Inflammatory\n\
slide-1:000000003,15,10,0,case-1,baseline,cellvit,true,true,slide-1,Inflammatory\n",
        r#"{"type":"MultiPolygon","coordinates":[[[[0,0],[20,0],[20,20],[0,20],[0,0]]]]}"#,
    );
    let result: serde_json::Value = serde_json::from_slice(&bytes).expect("result JSON");
    assert_eq!(result["source_level"], "Neoplastic");
    assert_eq!(result["target_level"], "Inflammatory");
    assert_eq!(result["source_count"], 2);
    assert_eq!(result["target_count"], 2);
    assert_eq!(
        result["inference"]["null_model"],
        "independent_fixed_gridded_type_specific_inhomogeneous_binomial"
    );
    let result: InhomogeneousCategoricalCrossPairCorrelationResult =
        marklab::exact_float_json::decode(&bytes).expect("typed exact-float result");
    assert_eq!(result.intensity_bandwidth_um, 2.0);
    assert_eq!(result.pair_bandwidth_um, 1.0);
}

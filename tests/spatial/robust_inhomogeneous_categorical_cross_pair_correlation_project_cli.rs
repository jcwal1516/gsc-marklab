#![cfg(feature = "cli")]

use crate::support::project_cli::assert_cells_replay;
use marklab::spatial::InhomogeneousCategoricalCrossPairCorrelationResult;

#[test]
fn robust_inhomogeneous_multitype_corrections_execute_once_and_replay() {
    for (correction, limits) in [
        (
            "translation",
            "--max-overlap-evaluations 100000 --max-overlap-candidate-work 100000000 \
             --max-overlap-output-vertices 10000",
        ),
        (
            "isotropic",
            "--max-visible-arc-evaluations 100000 --max-arc-segment-tests 100000000 \
             --max-arc-membership-queries 100000000",
        ),
    ] {
        let bytes = assert_cells_replay(
            &format!(
                "inhomogeneous-categorical-cross-pair-correlation --source-level Neoplastic \
                 --target-level Inflammatory --radii-um 5 --intensity-bandwidth-um 2 \
                 --edge-correction {correction} --pair-bandwidth-um 1 --grid-x 20 --grid-y 20 \
                 --simulations 19 --seed 20260901 --alpha 0.05 --minimum-intensity-per-um2 1e-12 \
                 --memory-budget-mib 16 --max-probes 400 --max-intensity-evaluations 1000000 \
                 --max-pair-visits 100000 --max-null-draws 10000 {limits}"
            ),
            "cell_id,x_um,y_um,mark,case_id,timepoint,protein,valid_tumor,valid_ihc,slide_id,histologic_compartment\n\
slide-1:000000000,9,10,1,case-1,baseline,cellvit,true,true,slide-1,Neoplastic\n\
slide-1:000000001,10,10,0,case-1,baseline,cellvit,true,true,slide-1,Neoplastic\n\
slide-1:000000002,14,10,0,case-1,baseline,cellvit,true,true,slide-1,Inflammatory\n\
slide-1:000000003,15,10,0,case-1,baseline,cellvit,true,true,slide-1,Inflammatory\n",
            r#"{"type":"MultiPolygon","coordinates":[[[[0,0],[20,0],[20,20],[0,20],[0,0]]]]}"#,
        );
        let result: InhomogeneousCategoricalCrossPairCorrelationResult =
            marklab::exact_float_json::decode(&bytes).expect("typed exact-float result");
        assert_eq!(
            result
                .edge_work
                .as_ref()
                .expect("edge work")
                .correction
                .as_str(),
            correction
        );
        assert!(result.curve[0].edge_measure_sum.expect("edge measure") > 0.0);
    }
}

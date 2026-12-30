#![cfg(feature = "cli")]

use crate::support::project_cli::assert_cells_replay;
use marklab::spatial::InhomogeneousSpatialResult;

#[test]
fn inhomogeneous_kl_csv_runs_durably_across_fresh_cli_processes() {
    let bytes = assert_cells_replay(
        "inhomogeneous-spatial --radii-um 20 --bandwidth-um 15 --grid-x 16 --grid-y 16 \
         --simulations 19 --seed 20260829 --alpha 0.05 --minimum-intensity-per-um2 1e-12 \
         --memory-budget-mib 16 --max-probes 1000 --max-intensity-evaluations 1000000 \
         --max-pair-visits 1000000 --max-null-draws 1000000",
        "cell_id,x_um,y_um,mark,case_id,timepoint,protein,valid_tumor,valid_ihc,slide_id\n\
slide-1:000000000,3400,300,0,case-1,baseline,unmarked,true,true,slide-1\n\
slide-1:000000001,3420,300,0,case-1,baseline,unmarked,true,true,slide-1\n\
slide-1:000000002,3440,300,0,case-1,baseline,unmarked,true,true,slide-1\n\
slide-1:000000003,3460,300,0,case-1,baseline,unmarked,true,true,slide-1\n",
        r#"{"type":"MultiPolygon","coordinates":[[[[3609.4431999999997,488.1952],[3609.4431999999997,232.09279999999998],[3353.3408,232.09279999999998],[3353.3408,488.1952],[3609.4431999999997,488.1952]]]]}"#,
    );
    let result: InhomogeneousSpatialResult =
        marklab::exact_float_json::decode(&bytes).expect("typed exact-float result");
    assert_eq!(result.case_id, "case-1");
    assert_eq!(result.intensity.bandwidth_um, 15.0);
    assert_eq!(result.curve.len(), 1);
    assert_eq!(result.curve[0].radius_um, 20.0);
}

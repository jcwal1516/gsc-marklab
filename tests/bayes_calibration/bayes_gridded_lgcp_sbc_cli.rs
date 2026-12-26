#![cfg(feature = "cli")]

use std::fmt::Write as _;

use crate::{
    sbc_diagnostics::{assert_calibrated, ACCEPTANCE},
    support::{bayes_inputs::gridded_lgcp::TWO_BY_TWO_GRID, input_files::InputFiles},
};

#[test]
fn numpyro_gridded_lgcp_sbc_has_bounded_field_ranks_and_complete_disposition() {
    let mut events_csv = String::from("event_id,x_um,y_um,covariate,offset\n");
    for iy in 0..2 {
        for ix in 0..2 {
            let count = 2 + ix + iy;
            for event in 0..count {
                let x = ix as f64 + (event as f64 + 1.0) / (count as f64 + 1.0);
                let y = iy as f64 + (event as f64 + 1.0) / (count as f64 + 1.0);
                writeln!(
                    events_csv,
                    "r{iy}c{ix}e{event},{x},{y},{},0",
                    ix as f64 - 0.5
                )
                .expect("event row");
            }
        }
    }
    let inputs = InputFiles::new(&[("--events", &events_csv), ("--grid", TWO_BY_TWO_GRID)]);
    let result = inputs.run(&format!(
        "bayes gridded-lgcp-sbc --xmin-um 0 --ymin-um 0 --xmax-um 2 --ymax-um 2 --grid-x 2 \
         --grid-y 2 --intercept-prior-mean 1 --intercept-prior-sd 0.5 \
         --coefficient-prior-mean 0 --coefficient-prior-sd 0.5 --field-amplitude 0.25 \
         --field-length-scale-um 1 --jitter 0.000001 {ACCEPTANCE} --chains 2 --tune 750 \
         --draws 1000 --target-accept 0.95 --seed 20260827 --timeout-seconds 300"
    ));
    assert_eq!(result["format"], "marklab.bayesian_gridded_lgcp_sbc");
    assert_eq!(result["fit_state"], "complete", "{result}");
    assert_eq!(
        result["replicates"].as_array().expect("replicates").len(),
        20
    );
    assert!(result["failures"].as_array().expect("failures").is_empty());
    for parameter in ["intercept", "coefficient", "latent_cell"] {
        assert_calibrated(&result["diagnostics"][parameter], 0.7);
    }
    assert_eq!(result["calibration"]["latent_cell_index"], 0);
    assert_eq!(
        result["claim_status"],
        "experimental_simulation_calibration"
    );
}

#![cfg(feature = "cli")]

use std::fmt::Write as _;

use crate::support::{
    bayes_inputs::exact_window::{ipp_events, IPP, IPP_WINDOW},
    input_files::InputFiles,
};

#[test]
fn exact_window_ipp_compares_three_area_conserving_quadrature_resolutions() {
    let inputs = InputFiles::new(&[
        ("--events", &ipp_events()),
        ("--window", IPP_WINDOW),
        ("--coarse-quadrature", &quadrature(2)),
        ("--baseline-quadrature", &quadrature(4)),
        ("--fine-quadrature", &quadrature(8)),
    ]);
    let result = inputs.run(&format!(
        "bayes arbitrary-window-ipp-quadrature-sensitivity {IPP} --coefficient-prior-sd 2 \
         --tune 500 --draws 1000 --maximum-quadrature-nodes 16 \
         --maximum-total-draw-node-work 56000 --material-standardized-shift 0.75"
    ));
    assert_eq!(
        result["format"],
        "marklab.arbitrary_window_ipp_quadrature_sensitivity"
    );
    assert_eq!(result["resolutions"].as_array().unwrap().len(), 3);
    assert_eq!(result["all_fits_complete"], true);
    assert!(result["resolutions"]
        .as_array()
        .unwrap()
        .iter()
        .all(|resolution| resolution["backend"]["name"] == "pymc"
            && resolution["request_sha256"].as_str().unwrap().len() == 64
            && resolution["input"]["quadrature_digest"]
                .as_str()
                .unwrap()
                .len()
                == 64));
    assert_eq!(result["material_change"], false);
    assert!(result["maximum_standardized_shift"].as_f64().unwrap() < 0.1);
    assert_eq!(
        result["claim_status"],
        "experimental_quadrature_sensitivity"
    );
}

fn quadrature(nodes_per_component: usize) -> String {
    let mut csv = String::from("node_id,x_um,y_um,weight_um2,covariate,offset\n");
    for component in ["left", "right"] {
        let covariate = if component == "left" { -1 } else { 1 };
        let x = if component == "left" { 0.5 } else { 3.5 };
        for index in 0..nodes_per_component {
            writeln!(
                csv,
                "{component}-{index:02},{x},0.5,{},{covariate},0",
                1.0 / nodes_per_component as f64
            )
            .unwrap();
        }
    }
    csv
}

#![cfg(feature = "cli")]

use crate::support::{bayes_inputs::region_ring::region_ring, input_files::InputFiles};

#[test]
fn bym2_fit_uses_unit_typical_icar_scale_and_mixing_fraction() {
    let (regions, edges) = region_ring(12);
    let inputs = InputFiles::new(&[
        ("--regions", &regions),
        ("--edges", &edges),
        (
            "--data",
            "region_id,count,expected,x\n\
r00,93,100,-1\n\
r01,93,100,-0.8181818181818181\n\
r02,96,100,-0.6363636363636364\n\
r03,91,100,-0.4545454545454546\n\
r04,91,100,-0.2727272727272727\n\
r05,87,100,-0.09090909090909083\n\
r06,95,100,0.09090909090909083\n\
r07,102,100,0.2727272727272727\n\
r08,124,100,0.4545454545454546\n\
r09,141,100,0.6363636363636365\n\
r10,169,100,0.8181818181818183\n\
r11,194,100,1\n",
        ),
    ]);
    let result = inputs.run(
        "bayes bym2-fit --intercept-prior-mean 0 --intercept-prior-sd 2 \
         --coefficient-prior-sd 1 --total-sd-prior 1 --phi-alpha 1 --phi-beta 1 --chains 2 \
         --tune 2000 --draws 1000 --target-accept 0.97 --seed 8201 --timeout-seconds 180",
    );
    assert_eq!(result["format"], "marklab.bayesian_bym2_fit");
    assert_eq!(result["fit_state"], "complete");
    assert!(
        (result["icar_scaling"]["scaled_typical_marginal_variance"]
            .as_f64()
            .unwrap()
            - 1.0)
            .abs()
            <= 1e-12
    );
    assert!(result["posterior"]["sigma"]["mean"].as_f64().unwrap() > 0.0);
    assert!((0.0..=1.0).contains(&result["posterior"]["phi"]["mean"].as_f64().unwrap()));
    assert!(
        result["posterior"]["coefficients"][0]["mean"]
            .as_f64()
            .unwrap()
            > 0.0
    );
    assert_eq!(result["rank_deficiency"], 1);
    assert_eq!(result["regions"].as_array().unwrap().len(), 12);
    assert_eq!(result["diagnostics"]["divergences"], 0);
    assert_eq!(result["diagnostics"]["max_tree_depth_hits"], 0);
    assert_eq!(result["claim_status"], "experimental");
}

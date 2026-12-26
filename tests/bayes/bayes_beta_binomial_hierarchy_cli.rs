#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::patient_models::{BETA_BINOMIAL, BETA_BINOMIAL_CSV},
    command::run,
};

#[test]
fn beta_binomial_hierarchy_recovers_population_and_patient_dispersion() {
    let result = run(
        &format!(
            "bayes beta-binomial-hierarchy {BETA_BINOMIAL} --tune 1500 --draws 2000 \
             --target-accept 0.95 --seed 20260827 --timeout-seconds 180"
        ),
        BETA_BINOMIAL_CSV,
    );
    assert_eq!(result["format"], "marklab.bayesian_beta_binomial_hierarchy");
    assert_eq!(result["fit_state"], "complete", "{result}");
    let mean = result["posterior"]["population_probability"]["mean"]
        .as_f64()
        .unwrap();
    assert!((0.2..0.4).contains(&mean));
    assert!(
        result["posterior"]["concentration"]["mean"]
            .as_f64()
            .unwrap()
            > 0.0
    );
    assert!((0.0..1.0).contains(&result["posterior"]["overdispersion_mean"].as_f64().unwrap()));
    assert_eq!(result["patients"].as_array().unwrap().len(), 8);
    assert!(result["patients"]
        .as_array()
        .unwrap()
        .iter()
        .all(|patient| {
            patient["posterior_probability"]["mean"].as_f64().unwrap() > 0.0
                && patient["posterior_probability"]["mean"].as_f64().unwrap() < 1.0
        }));
    assert_eq!(result["diagnostics"]["divergences"], 0);
    assert_eq!(result["diagnostics"]["max_tree_depth_hits"], 0);
    assert_eq!(
        result["claim_status"],
        "experimental_non_gaussian_hierarchy"
    );
}

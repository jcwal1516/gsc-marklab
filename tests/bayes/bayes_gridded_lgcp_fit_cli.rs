#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::gridded_lgcp::{three_by_three, THREE_BY_THREE},
    input_files::InputFiles,
};

#[test]
fn dense_gridded_lgcp_recovers_positive_fixed_covariate_effect() {
    let (events, grid) = three_by_three();
    let inputs = InputFiles::new(&[("--events", &events), ("--grid", &grid)]);
    let result = inputs.run(&format!(
        "bayes fit-gridded-lgcp {THREE_BY_THREE} --seed 16101"
    ));
    assert_eq!(result["format"], "marklab.bayesian_gridded_lgcp_fit");
    assert_eq!(result["fit_state"], "complete");
    assert_eq!(result["observed_event_count"], 57);
    assert!(result["posterior"]["coefficient"]["mean"].as_f64().unwrap() > 0.3);
    let cells = result["cells"].as_array().unwrap();
    assert_eq!(cells.len(), 9);
    assert!(cells
        .iter()
        .all(|cell| cell["intensity"]["mean"].as_f64().unwrap() > 0.0));
    let latent_means = cells
        .iter()
        .map(|cell| cell["latent_effect"]["mean"].as_f64().unwrap())
        .collect::<Vec<_>>();
    assert!(
        latent_means
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
            - latent_means.iter().copied().fold(f64::INFINITY, f64::min)
            > 0.01
    );
    assert!(
        result["posterior_predictive"]["replicated_total_mean"]
            .as_f64()
            .unwrap()
            > 0.0
    );
    assert_eq!(result["diagnostics"]["divergences"], 0);
    assert_eq!(result["diagnostics"]["max_tree_depth_hits"], 0);
    assert_eq!(result["claim_status"], "experimental");
}

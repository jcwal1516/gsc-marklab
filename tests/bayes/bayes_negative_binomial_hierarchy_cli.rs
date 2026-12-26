#![cfg(feature = "cli")]

use crate::support::input_files::InputFiles;

#[test]
fn negative_binomial_patient_slopes_fit_and_replay_with_real_backend() {
    let request = include_str!("../fixtures/negative_binomial_hierarchy.json");
    let mut inputs = InputFiles::new(&[("--input", request)]);
    let direct = inputs.run_bytes("bayes negative-binomial-hierarchy");
    let result: serde_json::Value = serde_json::from_slice(&direct).unwrap();
    assert_eq!(result["format"], "marklab.negative_binomial_hierarchy");
    assert_eq!(result["fit_state"], "complete", "{}", result["diagnostics"]);
    assert_eq!(result["patients"].as_array().unwrap().len(), 16);
    assert_eq!(result["slides"].as_array().unwrap().len(), 32);
    assert_eq!(result["rois"].as_array().unwrap().len(), 128);
    for (parameter, truth) in [("alpha", -1.0), ("beta", 0.7)] {
        let summary = &result["posterior"][parameter];
        let mean = summary["mean"].as_f64().unwrap();
        let sd = summary["sd"].as_f64().unwrap();
        assert!(
            (mean - truth).abs() <= 4.0 * sd + 0.1,
            "{parameter}: {summary}"
        );
    }
    assert!(
        result["posterior"]["beta"]["interval_lower"]
            .as_f64()
            .unwrap()
            > 0.0
    );
    assert_eq!(result["diagnostics"]["divergences"], 0);
    assert_eq!(result["diagnostics"]["max_tree_depth_hits"], 0);
    assert_eq!(
        result["posterior_predictive"]["patients"]
            .as_array()
            .unwrap()
            .len(),
        16
    );

    assert_eq!(
        direct,
        inputs.replay_bytes("negative-binomial-hierarchy"),
        "deterministic backend rerun"
    );

    let mut changed: serde_json::Value = serde_json::from_str(request).unwrap();
    changed["sampling"]["seed"] = serde_json::json!(20260914);
    inputs.write("--input", changed.to_string());
    inputs.assert_needs_backend("negative-binomial-hierarchy");

    changed["maximum_draw_observation_products"] = serde_json::json!(1);
    InputFiles::new(&[("--input", &changed.to_string())])
        .assert_project_rejected("negative-binomial-hierarchy");
}

#![cfg(feature = "cli")]

use std::fmt::Write as _;

use marklab_project::ContentDigest;

use crate::support::{
    bayes_inputs::patient_models::{HIERARCHICAL_NORMAL, HIERARCHICAL_NORMAL_CSV},
    input_files::InputFiles,
};

#[test]
fn hierarchical_normal_runs_once_then_replays_without_starting_pymc() {
    let mut inputs = InputFiles::new(&[("--input", HIERARCHICAL_NORMAL_CSV)]);
    let fit = |seed| {
        format!(
            "hierarchical-normal {HIERARCHICAL_NORMAL} --tune 1000 --draws 2000 \
             --target-accept 0.95 --seed {seed}"
        )
    };
    let result = inputs.assert_replays(&fit(20260825));
    assert_eq!(result["format"], "marklab.bayesian_hierarchical_fit");
    assert_eq!(result["fit_state"], "complete", "{}", result["diagnostics"]);
    assert_eq!(result["backend"]["name"], "pymc");
    assert_eq!(result["backend"]["version"], "6.3.0");
    assert_eq!(
        result["model"]["family"],
        "gaussian_patient_varying_intercept"
    );
    assert_eq!(result["input"]["patients"], 6);
    assert_eq!(result["input"]["observations"], 24);

    inputs.assert_needs_backend(&fit(20260826));
    inputs.write("--input", format!("{HIERARCHICAL_NORMAL_CSV}\n"));
    inputs.assert_needs_backend(&fit(20260825));

    let identity = inputs.assert_execution(
        "pymc-hierarchical-normal",
        "marklab.pymc_hierarchical_worker_result",
    );
    assert_eq!(
        identity["inputs"][0]["digest"],
        ContentDigest::from_bytes(HIERARCHICAL_NORMAL_CSV.as_bytes()).to_string()
    );
}

#[test]
fn hierarchical_normal_stores_a_result_above_one_mebibyte() {
    let mut table = String::from("patient_id,observation\n");
    for patient in 0..3_500 {
        let center = f64::from(patient % 7) - 3.0;
        writeln!(table, "p-{patient},{center}\np-{patient},{}", center + 1.0).unwrap();
    }
    let result = InputFiles::new(&[("--input", &table)]).assert_replays(&format!(
        "hierarchical-normal {HIERARCHICAL_NORMAL} --tune 100 --draws 100 --target-accept 0.9 \
         --seed 1"
    ));
    let rows = &result["partial_pooling"];
    assert_eq!(rows.as_array().unwrap().len(), 3_500);
    assert!(rows.to_string().len() > 1 << 20);
}

#![cfg(feature = "cli")]

use marklab_project::ContentDigest;

use crate::support::{
    bayes_inputs::gridded_lgcp::{three_by_three, THREE_BY_THREE},
    input_files::InputFiles,
};

#[test]
fn gridded_lgcp_runs_once_then_replays_field_fit_without_starting_pymc() {
    let (events, grid) = three_by_three();
    let mut inputs = InputFiles::new(&[("--events", &events), ("--grid", &grid)]);
    let fit = |seed| format!("gridded-lgcp {THREE_BY_THREE} --seed {seed}");
    let result = inputs.assert_replays(&fit(16101));
    assert_eq!(result["format"], "marklab.bayesian_gridded_lgcp_fit");
    assert_eq!(result["fit_state"], "complete", "{}", result["diagnostics"]);
    assert_eq!(result["backend"]["name"], "pymc");
    assert_eq!(
        result["model"]["construction"]["family"],
        "gridded_log_gaussian_cox_process"
    );
    assert_eq!(result["observed_event_count"], 57);
    assert_eq!(result["cells"].as_array().expect("cells").len(), 9);
    assert_eq!(result["diagnostics"]["divergences"], 0);

    inputs.assert_needs_backend(&fit(16102));
    inputs.write("--grid", format!("{grid}\n"));
    inputs.assert_needs_backend(&fit(16101));

    let identity = inputs.assert_execution(
        "pymc-gridded-lgcp",
        "marklab.pymc_gridded_lgcp_worker_result",
    );
    for (index, contents) in [events, grid].iter().enumerate() {
        assert_eq!(
            identity["inputs"][index]["digest"],
            ContentDigest::from_bytes(contents.as_bytes()).to_string()
        );
    }
}

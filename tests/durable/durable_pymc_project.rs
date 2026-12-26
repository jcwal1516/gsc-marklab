#![cfg(feature = "cli")]

use std::{fs, path::Path};

use marklab_project::ContentDigest;

use crate::support::{input_files::InputFiles, worker_sources};

#[test]
fn normal_mean_runs_once_then_replays_exact_typed_pymc_result_across_processes() {
    let observations = "observation\n1\n2\n3\n4\n";
    let mut inputs = InputFiles::new(&[("--input", observations)]);
    let fit = |seed| {
        format!(
            "normal-mean --prior-mean 0 --prior-sd 1 --known-sigma 1 --chains 2 --tune 500 \
             --draws 1000 --target-accept 0.9 --seed {seed} --timeout-seconds 180"
        )
    };
    let result = inputs.assert_replays(&fit(20260824));
    assert_eq!(result["format"], "marklab.bayesian_fit");
    assert_eq!(result["fit_state"], "complete");
    assert_eq!(result["backend"]["name"], "pymc");
    assert_eq!(result["backend"]["version"], "6.3.0");
    assert_eq!(result["backend"]["python_version"], "3.12");
    let posterior_mean = result["posterior"]["mean"].as_f64().expect("mean");
    assert!((posterior_mean - 2.0).abs() <= 0.15, "{posterior_mean}");

    let repository = Path::new(env!("CARGO_MANIFEST_DIR"));
    let lock = fs::read(repository.join("workers/python/uv.lock")).expect("lock");
    let worker = repository.join("workers/python/marklab_pymc_worker.py");
    assert_eq!(
        result["backend"]["environment_lock_sha256"],
        marklab_bayes::sha256_hex(&lock)
    );
    assert_eq!(
        result["backend"]["worker_sha256"],
        worker_sources::worker_source_sha256(&worker)
    );

    inputs.assert_needs_backend(&fit(20260825));
    inputs.write("--input", format!("{observations}\n"));
    inputs.assert_needs_backend(&fit(20260824));

    let identity = inputs.assert_execution("pymc-normal-mean", "marklab.pymc_worker_result");
    assert_eq!(
        identity["inputs"][0]["digest"],
        ContentDigest::from_bytes(observations.as_bytes()).to_string()
    );
}

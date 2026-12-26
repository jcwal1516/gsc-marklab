#![cfg(feature = "cli")]

use std::{fs, path::Path};

use marklab_project::ContentDigest;

use crate::support::{
    bayes_inputs::transport::feature_reversed_pair, input_files::InputFiles, worker_sources,
};

#[test]
fn fgw_runs_once_then_replays_exact_typed_pot_result_across_processes() {
    let request = feature_reversed_pair();
    let mut inputs = InputFiles::new(&[("--input", &request)]);
    let fit = |alpha| {
        format!(
            "fused-gromov-wasserstein --alpha {alpha} --epsilon 0.05 --feature-scale 1 \
             --structure-scale 1 --tolerance 1e-9 --maximum-iterations 100 --timeout-seconds 60"
        )
    };
    let result = inputs.assert_replays(&fit(0.5));
    assert_eq!(result["format"], "marklab.fused_gromov_wasserstein");
    assert_eq!(result["fit_state"], "complete");
    assert_eq!(result["backend"]["name"], "pot");
    assert_eq!(result["backend"]["version"], "0.9.7.post1");
    assert_eq!(result["backend"]["python_version"], "3.12");
    let cross_mass = result["best_plan"]
        .as_array()
        .expect("plan")
        .iter()
        .filter(|row| {
            (row["source_id"] == "s1" && row["target_id"] == "t2")
                || (row["source_id"] == "s2" && row["target_id"] == "t1")
        })
        .map(|row| row["mass"].as_f64().expect("mass"))
        .sum::<f64>();
    assert!(cross_mass > 0.9, "cross mass was {cross_mass}");

    let repository = Path::new(env!("CARGO_MANIFEST_DIR"));
    let lock = fs::read(repository.join("workers/python/uv.lock")).expect("lock");
    let worker = repository.join("workers/python/marklab_pot_fused_gromov_worker.py");
    assert_eq!(
        result["backend"]["environment_lock_sha256"],
        marklab_bayes::sha256_hex(&lock)
    );
    assert_eq!(
        result["backend"]["worker_sha256"],
        worker_sources::worker_source_sha256(&worker)
    );

    inputs.assert_needs_backend(&fit(0.6));
    inputs.write("--input", format!("{request}\n"));
    inputs.assert_needs_backend(&fit(0.5));

    let identity = inputs.assert_execution(
        "pot-fused-gromov-wasserstein",
        "marklab.pot_fused_gromov_wasserstein_worker_result",
    );
    assert_eq!(
        identity["inputs"][0]["digest"],
        ContentDigest::from_bytes(request.as_bytes()).to_string()
    );
}

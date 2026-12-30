#![cfg(feature = "cli")]

use std::fmt::Write as _;

use predicates::str::contains;

use crate::support::{input_files::InputFiles, project_cli::executions};

const NODES: usize = 3000;

#[test]
fn a_native_result_above_one_mebibyte_is_stored_and_replayed() {
    let mut nodes = String::from("node_id,signal_0\n");
    let mut edges = String::from("left_node_id,right_node_id,weight\n");
    for node in 0..NODES {
        writeln!(nodes, "node-{node:04},{}", (node as f64).sin()).unwrap();
        if node > 0 {
            writeln!(edges, "node-{:04},node-{node:04},1", node - 1).unwrap();
        }
    }
    let inputs = InputFiles::new(&[("--nodes", &nodes), ("--edges", &edges)]);
    let roughness = "local-embedding-roughness --epsilon 0.000000000001 \
        --maximum-component-edge-visits 2999";
    let project = inputs.replay_bytes(&format!(
        "{roughness} --maximum-nodes 3000 --maximum-edges 2999 --maximum-dimension 1 \
         --memory-budget-mib 64"
    ));
    assert_eq!(project, inputs.run_bytes(&format!("bayes {roughness}")));
    let stored = &executions(&inputs.project())[0]["output"]["content"];
    assert!(
        stored["byte_len"].as_u64().unwrap() > 1024 * 1024,
        "{stored}"
    );
}

/// The estimated result of 700 patients is just above 1 MiB. Python results may take 128 MiB.
#[test]
fn a_complementarity_cohort_of_700_patients_reaches_its_backend() {
    let mut patients = String::from(
        "patient_id,outer_fold,inner_fold,target,technical_0,clinical_0,compartment_0,\
         acquisition_0,cell_0,patch_0,neighbor_0,measured_0\n",
    );
    for patient in 0..700 {
        let value = |scale: f64| (patient as f64 * scale).sin();
        writeln!(
            patients,
            "p{patient},{},{},{},{},{},{},{},{},{},{},{}",
            patient % 4,
            patient / 4 % 3,
            value(0.11),
            value(0.13),
            value(0.17),
            value(0.19),
            value(0.23),
            value(0.29),
            value(0.31),
            value(0.37),
            value(0.41),
        )
        .unwrap();
    }
    let inputs = InputFiles::new(&[("--input", &patients)]);
    let output = tempfile::tempdir().unwrap();
    inputs
        .project_command(
            "test-cell-patch-complementarity --outer-folds 4 --inner-folds 3 --ridge-alphas 0.1,1 \
             --permutations 99 --seed 1409 --timeout-seconds 120 --memory-budget-mib 64",
            &output.path().join("result.json"),
        )
        .env("MARKLAB_RUNTIME_ROOT", env!("CARGO_MANIFEST_DIR"))
        .env("MARKLAB_DISABLE_EXTERNAL_BACKEND_EXECUTION", "1")
        .assert()
        .failure()
        .stderr(contains("external backend execution is disabled"));
}

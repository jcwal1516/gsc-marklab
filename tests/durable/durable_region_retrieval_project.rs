#![cfg(feature = "cli")]

use std::fmt::Write as _;

use crate::support::input_files::InputFiles;

#[test]
fn region_retrieval_misses_once_then_replays_the_exact_typed_result() {
    let inputs = regions(["0,0", "1,0", "3,4", "5,4"], "0.9,0");
    let result = inputs.assert_replays(&format!("region-retrieval {RETRIEVAL}"));
    assert_eq!(result["format"], "marklab.region_retrieval");
    assert_eq!(result["index"]["search"], "exact");
    assert_eq!(result["leakage_policy"], "exclude_same_patient_and_site");
    assert_eq!(result["matches"][0]["region_id"], "r2");
    assert_eq!(result["matches"][1]["region_id"], "r1");

    inputs.assert_execution("region-retrieval", "marklab.region_retrieval");
}

#[test]
fn region_retrieval_project_matches_the_direct_command_with_an_inactive_feature() {
    let inputs = regions(["0,7", "1,7", "3,7", "5,7"], "0.9,-3");
    let bytes = inputs.replay_bytes(&format!("region-retrieval {RETRIEVAL}"));
    assert_eq!(
        bytes,
        inputs.run_bytes(&format!("bayes retrieve-analogous-regions {RETRIEVAL}"))
    );
    let project_result: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(
        project_result["index"]["inactive_features"],
        serde_json::json!(["embedding_1"])
    );
    assert_eq!(project_result["matches"][0]["region_id"], "r2");
    for matched in project_result["matches"].as_array().unwrap() {
        assert_eq!(matched["component_squared_contributions"][1], 0.0);
    }
}

#[test]
fn region_retrieval_refuses_a_query_whose_columns_differ_from_the_training_columns() {
    let mut inputs = regions(["0,0", "1,0", "3,4", "5,4"], "0.9,0");
    for columns in ["embedding_1,embedding_0", "embedding_0,embedding_2"] {
        inputs.write("--query", query(columns, "0.9,0"));
        inputs.assert_rejected(
            &format!("bayes retrieve-analogous-regions {RETRIEVAL}"),
            "query embedding columns must equal the training columns in order",
        );
        inputs.assert_project_rejected(&format!("region-retrieval {RETRIEVAL}"));
    }
}

const RETRIEVAL: &str = "--k 2 --leakage-policy exclude_same_patient_and_site \
    --maximum-component-candidate-visits 32";

const PROVENANCE: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

fn query(columns: &str, embedding: &str) -> String {
    format!(
        "region_id,patient_id,site_id,domain,provenance_sha256,{columns}\n\
         q,p9,s9,tumor,{PROVENANCE},{embedding}\n"
    )
}

fn regions(training: [&str; 4], embedding: &str) -> InputFiles {
    let mut rows = String::from(
        "region_id,patient_id,site_id,split,domain,provenance_sha256,embedding_0,embedding_1\n",
    );
    for (index, embedding) in (1..).zip(training) {
        writeln!(
            rows,
            "r{index},p{index},s{index},train,tumor,{PROVENANCE},{embedding}"
        )
        .unwrap();
    }
    let query = query("embedding_0,embedding_1", embedding);
    InputFiles::new(&[("--training", &rows), ("--query", &query)])
}

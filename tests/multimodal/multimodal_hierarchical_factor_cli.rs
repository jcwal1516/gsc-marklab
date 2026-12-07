#![cfg(feature = "cli")]

use std::fs;

use assert_cmd::Command;

fn hierarchy() -> serde_json::Value {
    serde_json::json!({
        "model_id":"nested_pathology_factors",
        "latent_dimensions":2,
        "entities":[
            {"entity_id":"p1","level":"patient","parent_id":null},
            {"entity_id":"s1","level":"specimen","parent_id":"p1"},
            {"entity_id":"r1","level":"region","parent_id":"s1"},
            {"entity_id":"c1","level":"cell","parent_id":"r1"},
            {"entity_id":"c2","level":"cell","parent_id":"r1"}
        ],
        "modalities":[
            {"modality_id":"clinical","entity_level":"patient","entity_ids":["p1"],"measurement_status":"measured","likelihood":"gaussian"},
            {"modality_id":"morphology","entity_level":"cell","entity_ids":["c1","c2"],"measurement_status":"measured","likelihood":"gaussian"}
        ]
    })
}

/// Run `hierarchical-factor` on `fixture`, writing the result to `output`.
fn compile(
    directory: &std::path::Path,
    fixture: &serde_json::Value,
    output: &std::path::Path,
) -> assert_cmd::assert::Assert {
    let input = directory.join("hierarchy.json");
    fs::write(&input, serde_json::to_vec_pretty(fixture).unwrap()).expect("fixture");
    Command::cargo_bin("marklab")
        .expect("binary")
        .args([
            "multimodal",
            "hierarchical-factor",
            "--input",
            input.to_str().unwrap(),
            "--out",
            output.to_str().unwrap(),
        ])
        .assert()
}

#[test]
fn hierarchical_factor_rejects_a_patient_whose_parent_is_not_in_the_input() {
    let directory = tempfile::tempdir().expect("tempdir");
    let output = directory.path().join("result.json");
    let mut fixture = hierarchy();
    fixture["entities"][0]["parent_id"] = serde_json::json!("cohort-root");
    compile(directory.path(), &fixture, &output)
        .code(1)
        .stderr(predicates::str::contains(
            "hierarchical factor entity `p1` names parent_id `cohort-root`, which is not an \
             entity in the input",
        ));
    assert!(!output.exists());
}

#[test]
fn hierarchical_factor_graph_preserves_nested_replication_and_attachment_levels() {
    let directory = tempfile::tempdir().expect("tempdir");
    let output = directory.path().join("result.json");
    compile(directory.path(), &hierarchy(), &output).success();

    let result: serde_json::Value =
        serde_json::from_slice(&fs::read(output).unwrap()).expect("JSON");
    assert_eq!(result["format"], "marklab.hierarchical_factor_graph");
    assert_eq!(result["latent_nodes"].as_array().unwrap().len(), 5);
    assert_eq!(result["conditional_edges"].as_array().unwrap().len(), 4);
    assert_eq!(
        result["observation_attachments"].as_array().unwrap().len(),
        3
    );
    assert_eq!(result["replication_unit"], "patient");
    assert_eq!(result["direct_cell_patient_replication"], false);
    assert_eq!(result["claim_status"], "compiled_hierarchical_factor_graph");
}

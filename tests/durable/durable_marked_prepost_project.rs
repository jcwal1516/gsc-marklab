#![cfg(feature = "cli")]

use std::{
    fs,
    path::{Path, PathBuf},
};

use assert_cmd::Command;

use crate::{
    analyze_inputs::{analyze, edit_config, write_config, MASK},
    support::command::{command, MARKLAB},
};

fn project_prepost(project: &Path, pre: &Path, post: &Path, out: &Path) -> Command {
    command(
        MARKLAB,
        "project marked-prepost",
        &[
            ("--project", project),
            ("--pre", pre),
            ("--post", post),
            ("--out", out),
        ],
    )
}

fn mask_and_config(directory: &Path) -> (PathBuf, PathBuf) {
    let mask = directory.join("mask.geojson");
    let config = directory.join("config.toml");
    fs::write(&mask, MASK).expect("mask fixture");
    write_config(&config, 64);
    for output in ["write_geojson_territories", "write_run_manifest"] {
        edit_config(
            &config,
            &format!("{output} = true"),
            &format!("{output} = false"),
        );
    }
    (mask, config)
}

#[test]
fn marked_prepost_replays_three_typed_nodes_without_second_execution() {
    let directory = tempfile::tempdir().expect("temporary directory");
    let pre_cells = directory.path().join("pre.csv");
    let post_cells = directory.path().join("post.csv");
    let (mask, config) = mask_and_config(directory.path());
    let pre = directory.path().join("pre-result");
    let post = directory.path().join("post-result");
    let project = directory.path().join("project");
    let first = directory.path().join("first.json");
    let second = directory.path().join("second.json");
    fs::write(
        &pre_cells,
        "x_um,y_um,mark,case_id,timepoint,protein,valid_tumor,valid_ihc\n\
0,0,1,case_01,pre,MSH6,true,true\n\
1,0,0,case_01,pre,MSH6,true,true\n\
2,0,0,case_01,pre,MSH6,true,true\n\
3,0,0,case_01,pre,MSH6,true,true\n",
    )
    .expect("pre fixture");
    fs::write(
        &post_cells,
        "x_um,y_um,mark,case_id,timepoint,protein,valid_tumor,valid_ihc\n\
0,0,1,case_01,post,MSH6,true,true\n\
1,0,0,case_01,post,MSH6,true,true\n\
2,0,1,case_01,post,MSH6,true,true\n\
3,0,0,case_01,post,MSH6,true,true\n",
    )
    .expect("post fixture");
    for (cells, result) in [(&pre_cells, &pre), (&post_cells, &post)] {
        analyze(cells, &mask, &config, result, "1")
            .assert()
            .success();
    }

    project_prepost(&project, &pre, &post, &first)
        .assert()
        .success()
        .stderr(predicates::str::contains(
            "pre=miss post=miss comparison=miss",
        ));
    project_prepost(&project, &pre, &post, &second)
        .assert()
        .success()
        .stderr(predicates::str::contains("pre=hit post=hit comparison=hit"));

    let first_bytes = fs::read(&first).expect("first comparison");
    assert_eq!(first_bytes, fs::read(&second).expect("replayed comparison"));
    let result: serde_json::Value = serde_json::from_slice(&first_bytes).expect("result JSON");
    assert_eq!(result["format_version"], "0.5");
    assert_eq!(result["analysis"]["kind"], "marked_prepost");

    let ledger = fs::read_to_string(project.join("executions.jsonl")).expect("ledger");
    let records = ledger.lines().collect::<Vec<_>>();
    assert_eq!(records.len(), 3, "replay must not append executions");
    let node_ids = records
        .iter()
        .map(|line| {
            serde_json::from_str::<serde_json::Value>(line).expect("ledger JSON")["identity"]
                ["node"]["id"]
                .as_str()
                .expect("node ID")
                .to_owned()
        })
        .collect::<Vec<_>>();
    assert_eq!(
        node_ids,
        ["marked-pre-import", "marked-post-import", "marked-prepost"]
    );
}

#[test]
fn marked_prepost_caches_a_declared_patient_apart_from_the_undeclared_pair() {
    let directory = tempfile::tempdir().expect("temporary directory");
    let (mask, config) = mask_and_config(directory.path());
    let project = directory.path().join("project");
    let mut results = Vec::new();
    for (case_id, timepoint, marks) in [
        ("biopsy_01", "pre", [1, 0, 0, 0]),
        ("resection_02", "post", [1, 0, 1, 0]),
    ] {
        let cells = directory.path().join(format!("{timepoint}.csv"));
        let rows = marks
            .iter()
            .enumerate()
            .map(|(x, mark)| format!("{x},0,{mark},{case_id},{timepoint},MSH6,true,true\n"))
            .collect::<String>();
        fs::write(
            &cells,
            format!("x_um,y_um,mark,case_id,timepoint,protein,valid_tumor,valid_ihc\n{rows}"),
        )
        .expect("cells fixture");
        let result = directory.path().join(format!("{timepoint}-result"));
        analyze(&cells, &mask, &config, &result, "1")
            .assert()
            .success();
        results.push(result);
    }
    let (pre, post) = (&results[0], &results[1]);
    let out = |name: &str| directory.path().join(name);
    let comparison = |name: &str| {
        let bytes = fs::read(out(name)).expect("comparison");
        serde_json::from_slice::<serde_json::Value>(&bytes).expect("result JSON")["analysis"]
            ["result"]
            .clone()
    };

    project_prepost(&project, pre, post, &out("invalid.json"))
        .args(["--patient-id", "patient\t01"])
        .assert()
        .failure()
        .stderr(predicates::str::contains("--patient-id must be"));
    project_prepost(&project, pre, post, &out("undeclared.json"))
        .assert()
        .success()
        .stderr(predicates::str::contains("comparison=miss"));
    assert_eq!(
        comparison("undeclared.json")["status_flags"],
        serde_json::json!(["PrePostNotAnatomicallyComparable"])
    );
    for (name, cache_status) in [
        ("declared.json", "pre=hit post=hit comparison=miss"),
        ("replayed.json", "pre=hit post=hit comparison=hit"),
    ] {
        project_prepost(&project, pre, post, &out(name))
            .args(["--patient-id", "patient_01"])
            .assert()
            .success()
            .stderr(predicates::str::contains(cache_status));
        let declared = comparison(name);
        assert!(declared.get("status_flags").is_none(), "{declared}");
        assert_eq!(declared["declared_patient_id"], "patient_01");
    }
}

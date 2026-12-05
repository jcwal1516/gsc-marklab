#![cfg(feature = "cli")]

#[path = "support/multiplex_study.rs"]
mod support;

use assert_cmd::Command;
use std::fs;

#[test]
fn the_cli_and_library_share_the_same_study_and_resume_across_processes() {
    let directory = tempfile::tempdir().unwrap();
    let recipe = directory.path().join("recipe.json");
    let bytes = serde_json::to_vec(&support::recipe()).unwrap();
    fs::write(&recipe, &bytes).unwrap();
    let project = directory.path().join("project");
    let first = directory.path().join("first");
    let second = directory.path().join("second");
    let mut partial = Command::cargo_bin("marklab").unwrap();
    partial
        .args(["study", "run", "--recipe"])
        .arg(&recipe)
        .arg("--project")
        .arg(&project)
        .arg("--out")
        .arg(&first)
        .args(["--through-slides", "3"])
        .env("MARKLAB_DISABLE_EXTERNAL_BACKEND_EXECUTION", "1")
        .assert()
        .success()
        .stderr(predicates::str::contains("paused after 3 slides"));
    assert!(!first.exists());
    for (out, expected) in [
        (&first, "executed_slides=9 restored_slides=3"),
        (&second, "executed_slides=0 restored_slides=12"),
    ] {
        Command::cargo_bin("marklab")
            .unwrap()
            .args(["study", "run", "--recipe"])
            .arg(&recipe)
            .arg("--project")
            .arg(&project)
            .arg("--out")
            .arg(out)
            .env("MARKLAB_DISABLE_EXTERNAL_BACKEND_EXECUTION", "1")
            .assert()
            .success()
            .stderr(predicates::str::contains(expected));
    }
    let expected = marklab::pathology::analyze_multiplex_study(&bytes).unwrap();
    let mut expected = serde_json::to_vec_pretty(&expected).unwrap();
    expected.push(b'\n');
    assert_eq!(fs::read(first.join("result.json")).unwrap(), expected);
    assert_eq!(fs::read(second.join("result.json")).unwrap(), expected);
    assert_eq!(
        fs::read(project.join("executions.jsonl"))
            .unwrap()
            .split(|byte| *byte == b'\n')
            .filter(|line| !line.is_empty())
            .count(),
        13
    );
    let help = Command::cargo_bin("marklab")
        .unwrap()
        .args(["study", "--help"])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    assert!(String::from_utf8(help).unwrap().contains("describe"));
}

#[test]
fn study_run_resolves_version_2_paths_against_the_recipe_file() {
    // The recipe sits in its own directory; the command runs from the package root, so a
    // relative path only resolves against the recipe. Slide 1 keeps an absolute path.
    let directory = tempfile::tempdir().unwrap();
    let inputs = directory.path().join("inputs");
    fs::create_dir(&inputs).unwrap();
    let (inline, recipe) = support::native_pair(&inputs, |name| {
        if name.starts_with("slide-0-1.") {
            inputs.join(name).display().to_string()
        } else {
            name.to_owned()
        }
    });
    assert_eq!(recipe["slides"][0]["cells"]["path"], "slide-0-0.csv");
    let path = inputs.join("recipe.json");
    fs::write(&path, serde_json::to_vec(&recipe).unwrap()).unwrap();
    let out = directory.path().join("out");
    Command::cargo_bin("marklab")
        .unwrap()
        .args(["study", "run", "--recipe"])
        .arg(&path)
        .arg("--project")
        .arg(directory.path().join("project"))
        .arg("--out")
        .arg(&out)
        .env("MARKLAB_DISABLE_EXTERNAL_BACKEND_EXECUTION", "1")
        .assert()
        .success();
    let without_source_identities = |mut document: serde_json::Value| {
        document["recipe_sha256"] = serde_json::Value::Null;
        for slide in document["slides"].as_array_mut().unwrap() {
            slide["source_sha256"] = serde_json::Value::Null;
        }
        document
    };
    let inline = serde_json::to_vec(&inline).unwrap();
    let expected = marklab::pathology::analyze_multiplex_study(&inline).unwrap();
    assert_eq!(
        without_source_identities(
            serde_json::from_slice(&fs::read(out.join("result.json")).unwrap()).unwrap()
        ),
        without_source_identities(serde_json::to_value(expected).unwrap())
    );
}

#[test]
fn study_describe_states_both_recipe_versions_and_file_backed_slides() {
    let stdout = Command::cargo_bin("marklab")
        .unwrap()
        .args(["study", "describe"])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let description: serde_json::Value = serde_json::from_slice(&stdout).unwrap();
    assert_eq!(description["profile"], "marklab.multiplex_study_recipe");
    assert_eq!(description["accepted_versions"], serde_json::json!([1, 2]));
    let file_backed = description["slides"]["file_backed"].as_str().unwrap();
    assert!(file_backed.contains("version 2"), "{file_backed}");
    assert!(
        file_backed.contains("relative to the recipe file"),
        "{file_backed}"
    );
}

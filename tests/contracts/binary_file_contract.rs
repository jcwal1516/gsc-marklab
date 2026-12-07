#![cfg(feature = "cli")]
//! The binary's command families read user inputs within their family caps and publish outputs
//! exclusively, like the library commands in `cli_file_contract.rs`.

use std::{fmt::Write as _, fs, path::Path};

use assert_cmd::Command;
use predicates::str::contains;

fn marklab() -> Command {
    Command::cargo_bin("marklab").expect("binary")
}

fn path(path: &Path) -> &str {
    path.to_str().expect("UTF-8 path")
}

fn geyer(input: &Path, out: &Path) -> Command {
    let mut command = marklab();
    command.args([
        "bayes",
        "geyer-saturation-statistic",
        "--input",
        path(input),
        "--interaction-radius-um",
        "5",
        "--saturation",
        "1",
        "--maximum-pair-visits",
        "100",
        "--out",
        path(out),
    ]);
    command
}

#[test]
fn bayes_input_must_be_a_regular_file_within_16_mib() {
    let dir = tempfile::tempdir().expect("temporary directory");
    let out = dir.path().join("geyer.json");

    let directory_input = dir.path().join("points.csv");
    fs::create_dir(&directory_input).expect("directory named like an input");
    geyer(&directory_input, &out)
        .assert()
        .failure()
        .stderr(contains(
            "Geyer point input must be a regular file within 16 MiB",
        ));

    let oversized = dir.path().join("oversized.csv");
    fs::File::create(&oversized)
        .expect("oversized input")
        .set_len(16 * 1024 * 1024 + 1)
        .expect("sparse length");
    geyer(&oversized, &out).assert().failure().stderr(contains(
        "Geyer point input must be a regular file within 16 MiB",
    ));
    assert!(!out.exists());
}

#[test]
fn cohort_rejects_a_directory_as_its_input_table() {
    let dir = tempfile::tempdir().expect("temporary directory");
    let input = dir.path().join("table.csv");
    fs::create_dir(&input).expect("directory named like a table");
    let out = dir.path().join("result.json");

    marklab()
        .args([
            "cohort",
            "max-t",
            "--input",
            path(&input),
            "--group-a",
            "A",
            "--group-b",
            "B",
            "--permutations",
            "9",
            "--seed",
            "41",
            "--alpha",
            "0.05",
            "--out",
            path(&out),
        ])
        .assert()
        .failure()
        .stderr(contains(format!(
            "input must be a regular file: {}",
            input.display()
        )));
    assert!(!out.exists());
}

#[test]
fn piecewise_project_stops_loading_once_the_kept_cells_exceed_the_memory_budget() {
    let dir = tempfile::tempdir().expect("temporary directory");
    // 16 bytes of coordinates per kept cell: 70,000 cells exceed a 1 MiB budget. A malformed row
    // after them shows the load stopped there instead of reading the whole table first.
    let mut table = String::from(
        "cell_id,x_um,y_um,mark,case_id,timepoint,protein,valid_tumor,valid_ihc,slide_id\n",
    );
    for index in 0..70_000 {
        let (x, y) = (
            0.5 + f64::from(index % 300) * 0.03,
            0.5 + f64::from(index / 300) * 0.03,
        );
        writeln!(
            table,
            "slide-1:{index:09},{x},{y},0,case-1,baseline,unmarked,true,true,slide-1"
        )
        .expect("row");
    }
    table.push_str(
        "slide-1:999999999,not-a-number,1,0,case-1,baseline,unmarked,true,true,slide-1\n",
    );
    let cells = dir.path().join("cells.csv");
    fs::write(&cells, table).expect("cells");
    let observation = dir.path().join("observation.geojson");
    let stroma = dir.path().join("stroma.geojson");
    let tumor = dir.path().join("tumor.geojson");
    fs::write(
        &observation,
        r#"{"type":"MultiPolygon","coordinates":[[[[0,0],[5,0],[10,0],[10,10],[5,10],[0,10],[0,0]]]]}"#,
    )
    .expect("observation");
    fs::write(
        &stroma,
        r#"{"type":"MultiPolygon","coordinates":[[[[0,0],[5,0],[5,10],[0,10],[0,0]]]]}"#,
    )
    .expect("stroma");
    fs::write(
        &tumor,
        r#"{"type":"MultiPolygon","coordinates":[[[[5,0],[10,0],[10,10],[5,10],[5,0]]]]}"#,
    )
    .expect("tumor");
    let out = dir.path().join("result.json");

    marklab()
        .args([
            "project",
            "piecewise-compartment-spatial",
            "--project",
            path(&dir.path().join("project")),
            "--cells",
            path(&cells),
            "--observation-mask",
            path(&observation),
            "--negative-mask",
            path(&stroma),
            "--positive-mask",
            path(&tumor),
            "--negative-compartment-id",
            "stroma",
            "--positive-compartment-id",
            "tumor",
            "--out",
            path(&out),
            "--radii-um",
            "1.1,2.1",
            "--simulations",
            "19",
            "--seed",
            "1",
            "--alpha",
            "0.05",
            "--memory-budget-mib",
            "1",
            "--max-boundary-segments",
            "64",
            "--max-compartment-queries",
            "16",
            "--max-pair-visits",
            "1000000",
            "--max-null-draws",
            "1000000",
        ])
        .assert()
        .failure()
        .stderr(contains("inhomogeneous workflow requires"))
        .stderr(contains("retained bytes; maximum is 1048576"));
    assert!(!out.exists());
}

#[test]
fn graph_refuses_to_replace_an_existing_output() {
    let dir = tempfile::tempdir().expect("temporary directory");
    let input = dir.path().join("graph.json");
    fs::write(
        &input,
        r#"{
  "nodes": [
    {"id":"a","coordinates_um":[0.0,0.0],"signal":1.0},
    {"id":"b","coordinates_um":[1.0,0.0],"signal":0.0}
  ],
  "radius_um": 1.1,
  "weight": "binary",
  "laplacian": "combinatorial",
  "bands": [{"id":"all","minimum":0.0,"maximum":3.5}],
  "maximum_pairs": 100
}"#,
    )
    .expect("graph");
    let out = dir.path().join("nested").join("spectral.json");
    let run = || {
        let mut command = marklab();
        command.args([
            "graph",
            "spectral",
            "--input",
            path(&input),
            "--out",
            path(&out),
        ]);
        command
    };

    run().assert().success();
    let first = fs::read(&out).expect("first output");
    assert!(first.ends_with(b"}\n"));

    run().assert().failure().stderr(contains(format!(
        "output already exists: {}",
        out.display()
    )));
    assert_eq!(fs::read(&out).expect("output"), first);
}

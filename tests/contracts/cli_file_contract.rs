use std::{fmt::Write as _, fs, path::Path};

use predicates::str::contains;

use super::analyze_inputs::{analyze, inputs, marklab, write_config, MASK};

fn path(path: &Path) -> &str {
    path.to_str().expect("UTF-8 path")
}

#[test]
fn analyze_rejects_a_directory_as_the_cell_table() {
    let dir = tempfile::tempdir().expect("temporary directory");
    let cells = dir.path().join("cells.csv");
    let mask = dir.path().join("mask.geojson");
    let config = dir.path().join("config.toml");
    fs::create_dir(&cells).expect("directory named like a cell table");
    fs::write(&mask, MASK).expect("mask");
    write_config(&config, 512);

    analyze(&cells, &mask, &config, &dir.path().join("out"), "1")
        .assert()
        .failure()
        .stderr(contains(format!(
            "cell table {} must be a regular file",
            cells.display()
        )));
}

#[test]
fn analyze_stops_loading_once_the_retained_cells_exceed_the_memory_budget() {
    let dir = tempfile::tempdir().expect("temporary directory");
    let cells = dir.path().join("cells.csv");
    let mask = dir.path().join("mask.geojson");
    let config = dir.path().join("config.toml");
    // At 17 bytes per cell, 70,000 cells exceed 1 MiB before the malformed row.
    let mut table =
        String::from("x_um,y_um,mark,case_id,timepoint,protein,valid_tumor,valid_ihc\n");
    for index in 0..70_000 {
        let (x, y) = (index % 300, index / 300);
        writeln!(table, "{x},{y},{},case_001,post,MSH6,true,true", index % 2).expect("row");
    }
    table.push_str("not-a-number,0,0,case_001,post,MSH6,true,true\n");
    fs::write(&cells, table).expect("cells");
    fs::write(
        &mask,
        r#"{"type":"MultiPolygon","coordinates":[[[[-1,-1],[301,-1],[301,301],[-1,301],[-1,-1]]]]}"#,
    )
    .expect("mask");
    write_config(&config, 1);

    analyze(&cells, &mask, &config, &dir.path().join("out"), "1")
        .assert()
        .failure()
        .stderr(contains("exceeds configured budget 1 MiB"));
}

#[test]
fn analyze_refuses_to_replace_an_existing_timings_file() {
    let (dir, cells, mask, config) = inputs();
    let timings = dir.path().join("timings.json");

    analyze(&cells, &mask, &config, &dir.path().join("first"), "1")
        .args(["--timings", path(&timings)])
        .assert()
        .success();
    let first = fs::read(&timings).expect("timings");

    analyze(&cells, &mask, &config, &dir.path().join("second"), "1")
        .args(["--timings", path(&timings)])
        .assert()
        .failure()
        .stderr(contains(format!(
            "output already exists: {}",
            timings.display()
        )));
    assert_eq!(fs::read(&timings).expect("timings"), first);
    assert!(!dir.path().join("second").exists());
}

#[test]
fn simulate_refuses_to_replace_an_existing_cell_table() {
    let dir = tempfile::tempdir().expect("temporary directory");
    let out = dir.path().join("random.csv");
    let simulate = |seed: &str| {
        let mut command = marklab();
        command.args([
            "simulate",
            "random-labeling",
            "--n",
            "10",
            "--p",
            "0.3",
            "--seed",
            seed,
            "--out",
            path(&out),
        ]);
        command
    };

    simulate("7").assert().success();
    let first = fs::read(&out).expect("simulation");

    simulate("8").assert().failure().stderr(contains(format!(
        "output already exists: {}",
        out.display()
    )));
    assert_eq!(fs::read(&out).expect("simulation"), first);
}

#[test]
fn profile_plan_refuses_to_replace_an_existing_plan() {
    let dir = tempfile::tempdir().expect("temporary directory");
    let out = dir.path().join("plan.md");
    let profile_plan = |workload: &str| {
        let mut command = marklab();
        command.args(["profile-plan", "--workload", workload, "--out", path(&out)]);
        command
    };

    profile_plan("first").assert().success();
    let first = fs::read(&out).expect("plan");

    profile_plan("second")
        .assert()
        .failure()
        .stderr(contains(format!(
            "output already exists: {}",
            out.display()
        )));
    assert_eq!(fs::read(&out).expect("plan"), first);
}

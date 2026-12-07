#![cfg(feature = "cli")]

use std::fmt::Write as _;
use std::fs;

use assert_cmd::Command;

#[test]
fn nucleus_area_scalar_variogram_replays_across_fresh_processes() {
    let directory = tempfile::tempdir().expect("tempdir");
    let cells = directory.path().join("cells.csv");
    let window = directory.path().join("window.geojson");
    let project = directory.path().join("project");
    let first = directory.path().join("first.json");
    let second = directory.path().join("second.json");
    fs::write(
        &cells,
        "cell_id,x_um,y_um,mark,case_id,timepoint,protein,valid_tumor,valid_ihc,slide_id,histologic_compartment,nucleus_area_um2\n\
slide-1:000000000,0,0,1,case-1,baseline,cellvit,true,true,slide-1,Neoplastic,1\n\
slide-1:000000001,1,0,0,case-1,baseline,cellvit,true,true,slide-1,Neoplastic,2\n\
slide-1:000000002,2,0,0,case-1,baseline,cellvit,true,true,slide-1,Inflammatory,8\n\
slide-1:000000003,3,0,0,case-1,baseline,cellvit,true,true,slide-1,Inflammatory,9\n",
    )
    .expect("cells");
    fs::write(
        &window,
        r#"{"type":"MultiPolygon","coordinates":[[[[-1,-1],[4,-1],[4,1],[-1,1],[-1,-1]]]]}"#,
    )
    .expect("window");

    let run = |output: &std::path::Path| {
        let mut command = Command::cargo_bin("marklab").expect("binary");
        command.args([
            "project",
            "scalar-variogram",
            "--project",
            project.to_str().unwrap(),
            "--cells",
            cells.to_str().unwrap(),
            "--mask",
            window.to_str().unwrap(),
            "--out",
            output.to_str().unwrap(),
            "--lag-edges-um",
            "0,1.5,2.5,3.5",
            "--condition-by-histologic-compartment",
            "--permutations",
            "31",
            "--seed",
            "20260829",
            "--alpha",
            "0.25",
            "--memory-budget-mib",
            "16",
            "--max-pair-visits",
            "6",
            "--max-permutation-pair-evaluations",
            "186",
        ]);
        command
    };
    run(&first)
        .assert()
        .success()
        .stderr(predicates::str::contains("cache_status=miss"));
    let mut replay = run(&second);
    replay.env("MARKLAB_DISABLE_EXTERNAL_BACKEND_EXECUTION", "1");
    replay
        .assert()
        .success()
        .stderr(predicates::str::contains("cache_status=hit"));
    assert_eq!(fs::read(&first).unwrap(), fs::read(&second).unwrap());
    let result: serde_json::Value =
        serde_json::from_slice(&fs::read(first).unwrap()).expect("result JSON");
    assert_eq!(result["format"], "marklab.scalar-semivariogram-inference/1");
    assert_eq!(result["mark_id"], "nucleus_area_um2");
    assert_eq!(result["conditioning"], "histologic_compartment");
    assert_eq!(result["pair_visits"], 6);
    assert_eq!(result["observed_curve"][0]["pair_count"], 3);
    let semivariance = f64::from_bits(
        result["observed_curve"][0]["semivariance"]["__marklab_f64_bits"]
            .as_u64()
            .expect("semivariance bits"),
    );
    assert!((semivariance - 19.0 / 3.0).abs() < 1e-12);
    assert_eq!(
        fs::read_to_string(project.join("executions.jsonl"))
            .unwrap()
            .lines()
            .count(),
        1
    );
}

#[test]
fn scalar_variogram_stops_loading_once_the_kept_cells_exceed_the_memory_budget() {
    let directory = tempfile::tempdir().expect("tempdir");
    // 16 bytes of coordinates per kept cell: 70,000 cells exceed a 1 MiB budget. A malformed row
    // after them shows the load stopped there instead of reading the whole table first.
    let mut table = String::from(
        "cell_id,x_um,y_um,mark,case_id,timepoint,protein,valid_tumor,valid_ihc,slide_id,histologic_compartment,nucleus_area_um2\n",
    );
    for index in 0..70_000 {
        let (x, y) = (
            0.5 + f64::from(index % 300) * 0.03,
            0.5 + f64::from(index / 300) * 0.03,
        );
        writeln!(
            table,
            "slide-1:{index:09},{x},{y},0,case-1,baseline,cellvit,true,true,slide-1,Neoplastic,1"
        )
        .expect("row");
    }
    table.push_str(
        "slide-1:999999999,not-a-number,1,0,case-1,baseline,cellvit,true,true,slide-1,Neoplastic,1\n",
    );
    let cells = directory.path().join("cells.csv");
    let window = directory.path().join("window.geojson");
    let out = directory.path().join("result.json");
    fs::write(&cells, table).expect("cells");
    fs::write(
        &window,
        r#"{"type":"MultiPolygon","coordinates":[[[[0,0],[10,0],[10,10],[0,10],[0,0]]]]}"#,
    )
    .expect("window");

    Command::cargo_bin("marklab")
        .expect("binary")
        .args([
            "project",
            "scalar-variogram",
            "--project",
            directory.path().join("project").to_str().unwrap(),
            "--cells",
            cells.to_str().unwrap(),
            "--mask",
            window.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
            "--lag-edges-um",
            "0,1.5,2.5,3.5",
            "--condition-by-histologic-compartment",
            "--permutations",
            "31",
            "--seed",
            "1",
            "--alpha",
            "0.25",
            "--memory-budget-mib",
            "1",
            "--max-pair-visits",
            "6",
            "--max-permutation-pair-evaluations",
            "186",
        ])
        .assert()
        .failure()
        .stderr(predicates::str::contains("scalar variogram requires"))
        .stderr(predicates::str::contains(
            "retained bytes; maximum is 1048576",
        ));
    assert!(!out.exists());
}

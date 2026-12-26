#![cfg(feature = "cli")]

use std::fmt::Write as _;
use std::fs;

use crate::support::{
    command::{command, MARKLAB},
    project_cli::assert_cells_replay,
};

#[test]
fn nucleus_area_scalar_variogram_replays_across_fresh_processes() {
    let run = |column: &str, value: &str| -> serde_json::Value {
        let bytes = assert_cells_replay(
            "scalar-variogram --lag-edges-um 0,1.5,2.5,3.5 --condition-by-histologic-compartment \
             --permutations 31 --seed 20260829 --alpha 0.25 --memory-budget-mib 16 \
             --max-pair-visits 6 --max-permutation-pair-evaluations 186",
            &format!(
                "cell_id,x_um,y_um,mark,case_id,timepoint,protein,valid_tumor,valid_ihc,slide_id,histologic_compartment,nucleus_area_um2{column}\n\
slide-1:000000000,0,0,1,case-1,baseline,cellvit,true,true,slide-1,Neoplastic,1{value}\n\
slide-1:000000001,1,0,0,case-1,baseline,cellvit,true,true,slide-1,Neoplastic,2{value}\n\
slide-1:000000002,2,0,0,case-1,baseline,cellvit,true,true,slide-1,Inflammatory,8{value}\n\
slide-1:000000003,3,0,0,case-1,baseline,cellvit,true,true,slide-1,Inflammatory,9{value}\n"
            ),
            r#"{"type":"MultiPolygon","coordinates":[[[[-1,-1],[4,-1],[4,1],[-1,1],[-1,-1]]]]}"#,
        );
        serde_json::from_slice(&bytes).expect("result JSON")
    };
    let result = run("", "");
    let mut with_unused_column = run(",mark_probability", ",0.25");
    // These two bind the source file, which differs.
    for digest in ["declared_input_digest", "pair_plan_digest"] {
        assert_ne!(with_unused_column[digest], result[digest]);
        with_unused_column[digest] = result[digest].clone();
    }
    assert_eq!(with_unused_column, result);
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
}

#[test]
fn scalar_variogram_stops_loading_once_the_kept_cells_exceed_the_memory_budget() {
    let directory = tempfile::tempdir().expect("tempdir");
    // At 16 bytes per cell, 70,000 cells exceed 1 MiB before the malformed row.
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
    fs::write(&cells, table).expect("cells");
    fs::write(
        &window,
        r#"{"type":"MultiPolygon","coordinates":[[[[0,0],[10,0],[10,10],[0,10],[0,0]]]]}"#,
    )
    .expect("window");

    let out = directory.path().join("result.json");
    let project = directory.path().join("project");
    command(
        MARKLAB,
        "project scalar-variogram --lag-edges-um 0,1.5,2.5,3.5 \
         --condition-by-histologic-compartment --permutations 31 --seed 1 --alpha 0.25 \
         --memory-budget-mib 1 --max-pair-visits 6 --max-permutation-pair-evaluations 186",
        &[
            ("--project", &project),
            ("--cells", &cells),
            ("--mask", &window),
            ("--out", &out),
        ],
    )
    .assert()
    .failure()
    .stderr(predicates::str::contains("scalar variogram requires"))
    .stderr(predicates::str::contains(
        "retained bytes; maximum is 1048576",
    ));
    assert!(!out.exists());
}
